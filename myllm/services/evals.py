"""Evaluation metrics: reference-based scores, rule checks and an optional LLM judge."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any

_PUNCT = re.compile(f"[{re.escape(string.punctuation)}]")

# Tested with real models: with a bare "reply 1-10" prompt a small judge (gemma4:e2b) gave 1/10 to correct but
# terse answers such as "84" or "Au" (it read "1" as "yes"). Explicit anchors and a "Score: N" line fix that.
JUDGE_PROMPT = """You are grading an answer to a question{ref_clause}.

QUESTION:
{question}
{reference}
ANSWER TO GRADE:
{answer}

Grade the ANSWER on this scale:
10 = correct and complete (a short answer that is correct gets 10; length and style do not matter)
7 = mostly correct, minor mistake or missing detail
4 = partially correct
1 = wrong, irrelevant or empty{strict}

Reply with exactly one line: "Score: N" where N is 1, 4, 7 or 10 (or a number in between)."""
_STRICT = "\nAn answer that states a different fact than the REFERENCE (another number, name, place, ...) is wrong: 1."


def normalize(text: str) -> str:
    text = _PUNCT.sub(" ", (text or "").lower())
    return " ".join(text.split())


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize(prediction) == normalize(reference))


def contains(prediction: str, reference: str) -> float:
    ref = normalize(reference)
    return float(bool(ref) and ref in normalize(prediction))


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = normalize(prediction).split(), normalize(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    common = Counter(pred) & Counter(ref)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(ref)
    return 2 * precision * recall / (precision + recall)


def run_checks(prediction: str, checks: dict[str, Any]) -> tuple[float, list[str]]:
    failures: list[str] = []
    lowered = (prediction or "").lower()
    for needle in _as_list(checks.get("contains")):
        if needle.lower() not in lowered:
            failures.append(f"missing '{needle}'")
    for needle in _as_list(checks.get("not_contains")):
        if needle.lower() in lowered:
            failures.append(f"must not contain '{needle}'")
    pattern = checks.get("regex")
    if pattern:
        try:
            if not re.search(pattern, prediction or "", re.IGNORECASE | re.DOTALL):
                failures.append(f"regex /{pattern}/ did not match")
        except re.error as exc:
            failures.append(f"bad regex: {exc}")
    max_chars = checks.get("max_chars")
    if max_chars and len(prediction or "") > int(max_chars):
        failures.append(f"longer than {max_chars} chars")
    return (0.0 if failures else 1.0), failures


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def judge_messages(question: str, answer: str, reference: str | None) -> list[dict[str, str]]:
    prompt = JUDGE_PROMPT.format(
        ref_clause=" (a REFERENCE answer is given as ground truth)" if reference else "",
        question=question,
        reference=f"\nREFERENCE ANSWER:\n{reference}\n" if reference else "",
        answer=answer,
        strict=_STRICT if reference else "",
    )
    return [{"role": "user", "content": prompt}]


def parse_judge_score(text: str) -> float | None:
    """The judge's grade as 0.1..1.0: the "Score: N" line if present, else the first number from 1 to 10."""
    text = text or ""
    match = re.search(r"score\s*[:=]?\s*\**\s*(10|[1-9])\b", text, re.IGNORECASE) or re.search(r"\b(10|[1-9])\b", text)
    return int(match.group(1)) / 10 if match else None


def score_item(prediction: str, row: dict[str, Any], judge_score: float | None = None) -> dict[str, Any]:
    expected = row.get("expected")
    out: dict[str, Any] = {}
    signals: list[float] = []
    if expected is not None:
        out["exact_match"] = exact_match(prediction, expected)
        out["contains"] = contains(prediction, expected)
        out["token_f1"] = round(token_f1(prediction, expected), 4)
    if row.get("checks"):
        passed, failures = run_checks(prediction, row["checks"])
        out["checks_passed"] = passed
        out["check_failures"] = failures
        signals.append(passed)
    if judge_score is not None:
        out["judge"] = judge_score
        signals.append(judge_score)
    elif expected is not None:
        signals.append(out["token_f1"])
    out["score"] = round(sum(signals) / len(signals), 4) if signals else 0.0
    return out


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ("score", "exact_match", "contains", "token_f1", "checks_passed", "judge", "latency_ms",
            "completion_tokens")
    summary: dict[str, Any] = {"items": len(items), "errors": sum(1 for i in items if i.get("error"))}
    for key in keys:
        values = [i[key] for i in items if isinstance(i.get(key), (int, float))]
        if values:
            summary[key] = round(sum(values) / len(values), 4)
    return summary
