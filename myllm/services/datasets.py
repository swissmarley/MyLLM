"""Dataset ingestion: accepts common fine-tuning formats and normalises them to chat JSONL.

Accepted row formats (JSONL, a JSON array, or CSV with matching column names):
  {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
  {"prompt": "...", "completion": "..."}            (also response / output / answer, optional "system")
  {"instruction": "...", "input": "...", "output": "..."}           (Alpaca)
  {"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}  (ShareGPT)

Evaluation sets use the same formats; the final assistant answer (or "expected") is the reference.
They may also carry {"checks": {"contains": [...], "not_contains": [...], "regex": "..."}}.
"""

from __future__ import annotations

import csv
import io
import json
import uuid
from pathlib import Path
from typing import Any, Iterable

from ..db import Database, now
from .registry import Invalid, NotFound

ROLE_MAP = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "model": "assistant",
            "bot": "assistant", "system": "system"}
ANSWER_KEYS = ("completion", "response", "output", "answer", "expected", "chosen")
MAX_ERRORS = 20


def _iter_raw(text: str, filename: str) -> Iterable[tuple[int, Any]]:
    name = filename.lower()
    stripped = text.lstrip()
    if name.endswith(".csv"):
        for i, row in enumerate(csv.DictReader(io.StringIO(text)), start=1):
            yield i, {k.strip(): v for k, v in row.items() if k}
        return
    if stripped.startswith("["):
        data = json.loads(text)
        for i, row in enumerate(data, start=1):
            yield i, row
        return
    for i, line in enumerate(text.splitlines(), start=1):
        if line.strip():
            try:
                yield i, json.loads(line)
            except json.JSONDecodeError as exc:
                yield i, ValueError(f"invalid JSON ({exc.msg})")


def _messages_from(row: dict[str, Any]) -> list[dict[str, str]]:
    if "messages" in row:
        msgs = row["messages"]
        if not isinstance(msgs, list):
            raise ValueError("'messages' must be a list")
        out = []
        for m in msgs:
            role = ROLE_MAP.get(str(m.get("role", "")).lower())
            if role is None:
                raise ValueError(f"unknown role '{m.get('role')}'")
            out.append({"role": role, "content": str(m.get("content") or "")})
        return out
    if "conversations" in row:
        out = []
        for m in row["conversations"]:
            role = ROLE_MAP.get(str(m.get("from", m.get("role", ""))).lower())
            if role is None:
                raise ValueError(f"unknown speaker '{m.get('from')}'")
            out.append({"role": role, "content": str(m.get("value", m.get("content", "")) or "")})
        return out
    out = []
    if row.get("system"):
        out.append({"role": "system", "content": str(row["system"])})
    if "instruction" in row:
        prompt = str(row["instruction"])
        if row.get("input"):
            prompt += "\n\n" + str(row["input"])
    elif "prompt" in row:
        prompt = str(row["prompt"])
    elif "question" in row:
        prompt = str(row["question"])
    else:
        raise ValueError("row needs 'messages', 'conversations', 'prompt' or 'instruction'")
    out.append({"role": "user", "content": prompt})
    answer = next((row[k] for k in ANSWER_KEYS if row.get(k) not in (None, "")), None)
    if answer is not None:
        out.append({"role": "assistant", "content": str(answer)})
    return out


def normalize_row(row: Any, kind: str) -> dict[str, Any]:
    if isinstance(row, Exception):
        raise row
    if not isinstance(row, dict):
        raise ValueError("row must be a JSON object")
    messages = _messages_from(row)
    if not any(m["role"] == "user" for m in messages):
        raise ValueError("needs at least one user message")
    if kind == "train":
        if not messages or messages[-1]["role"] != "assistant" or not messages[-1]["content"].strip():
            raise ValueError("training rows must end with a non-empty assistant message")
        return {"messages": messages}

    # eval
    expected = row.get("expected")
    if messages[-1]["role"] == "assistant":
        expected = messages[-1]["content"] if expected is None else expected
        messages = messages[:-1]
    checks = row.get("checks") or {}
    if not isinstance(checks, dict):
        raise ValueError("'checks' must be an object")
    if expected is None and not checks:
        raise ValueError("eval rows need a reference answer ('expected' / final assistant turn) or 'checks'")
    out: dict[str, Any] = {"messages": messages, "expected": None if expected is None else str(expected)}
    if checks:
        out["checks"] = checks
    return out


def parse(text: str, filename: str, kind: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if kind not in ("train", "eval"):
        raise Invalid("kind must be 'train' or 'eval'")
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    skipped = 0
    try:
        raw_rows = list(_iter_raw(text, filename))
    except (json.JSONDecodeError, csv.Error) as exc:
        raise Invalid(f"Could not parse file: {exc}") from exc
    for line_no, raw in raw_rows:
        try:
            rows.append(normalize_row(raw, kind))
        except (ValueError, TypeError, AttributeError) as exc:
            skipped += 1
            if len(errors) < MAX_ERRORS:
                errors.append(f"row {line_no}: {exc}")
    if not rows:
        detail = "; ".join(errors[:5]) or "file is empty"
        raise Invalid(f"No valid rows found ({detail})")
    return rows, compute_stats(rows, skipped, errors)


def compute_stats(rows: list[dict[str, Any]], skipped: int = 0, errors: list[str] | None = None) -> dict[str, Any]:
    chars = [sum(len(m["content"]) for m in r["messages"]) + len(r.get("expected") or "") for r in rows]
    turns = [len(r["messages"]) for r in rows]
    total = sum(chars)
    return {
        "rows": len(rows),
        "skipped": skipped,
        "errors": errors or [],
        "avg_turns": round(sum(turns) / len(turns), 2),
        "avg_chars": round(total / len(rows), 1),
        "approx_tokens": total // 4,
        "with_system_prompt": sum(1 for r in rows if r["messages"] and r["messages"][0]["role"] == "system"),
    }


def save(db: Database, datasets_dir: Path, name: str, kind: str, rows: list[dict[str, Any]],
         stats: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    if not name.strip():
        raise Invalid("Dataset name is required")
    path = datasets_dir / f"{uuid.uuid4().hex}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    dataset_id = db.insert(
        "datasets",
        {"name": name.strip(), "kind": kind, "path": str(path), "num_rows": len(rows), "stats": stats,
         "source": source, "created_at": now()},
    )
    return get(db, dataset_id)


def get(db: Database, dataset_id: int) -> dict[str, Any]:
    row = db.get("datasets", dataset_id)
    if not row:
        raise NotFound(f"Dataset {dataset_id} not found")
    return row


def read_rows(dataset: dict[str, Any], limit: int | None = None) -> list[dict[str, Any]]:
    if not Path(dataset["path"]).exists():
        raise NotFound(f"The file of dataset '{dataset['name']}' is missing ({dataset['path']}). "
                       "Was the data folder moved or restored only in part?")
    rows = []
    with open(dataset["path"], encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def delete(db: Database, dataset_id: int) -> None:
    dataset = get(db, dataset_id)
    Path(dataset["path"]).unlink(missing_ok=True)
    db.execute("DELETE FROM datasets WHERE id = ?", [dataset_id])


def from_interactions(db: Database, datasets_dir: Path, name: str, model: str | None = None,
                      kind: str = "train", include_unrated: bool = False) -> dict[str, Any]:
    """Turn reviewed chats into a dataset: thumbs-up answers as-is, corrected answers with the correction."""
    sql = "SELECT * FROM interactions WHERE response != ''"
    params: list[Any] = []
    if model:
        sql += " AND model = ?"
        params.append(model)
    if not include_unrated:
        sql += " AND ((rating IS NOT NULL AND rating > 0) OR (correction IS NOT NULL AND correction != ''))"
    else:
        sql += " AND (rating IS NULL OR rating >= 0 OR (correction IS NOT NULL AND correction != ''))"
    sql += " ORDER BY id"
    rows = []
    skipped = 0
    for item in db.all(sql, params):
        answer = item["correction"] or item["response"]
        messages = [{"role": m.get("role"), "content": m.get("content")} for m in item["messages"] if m.get("content")]
        uses_tools = any(m.get("role") == "tool" or m.get("tool_calls") for m in item["messages"])
        if not messages or uses_tools or answer.lstrip().startswith("[tool call]"):
            skipped += 1  # tool-calling conversations are not turned into training rows (yet)
            continue
        try:
            rows.append(normalize_row({"messages": [*messages, {"role": "assistant", "content": answer}]}, kind))
        except ValueError:
            skipped += 1
    if not rows:
        raise Invalid("No usable interactions yet. Rate answers with 👍 or write corrections in the Feedback tab.")
    stats = compute_stats(rows, skipped)
    return save(db, datasets_dir, name, kind, rows, stats, {"type": "interactions", "model": model})
