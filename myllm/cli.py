"""Command line: ``myllm serve | token | key create NAME | train --config cfg.json``."""

from __future__ import annotations

import argparse
import logging
import sys

from .config import Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="myllm", description="Your own LLM platform")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the server (API + dashboard)")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--reload", action="store_true")
    serve.add_argument("--log-file", default=None,
                       help="append the server's output to this file (kept under 20 MB; used by the auto-start)")

    sub.add_parser("token", help="print the admin token")

    key = sub.add_parser("key", help="manage API keys")
    key_sub = key.add_subparsers(dest="key_command", required=True)
    create = key_sub.add_parser("create", help="create an API key")
    create.add_argument("name")
    key_sub.add_parser("list", help="list API keys")

    train = sub.add_parser("train", help="run the fine-tuning script directly (same as training/train.py)")
    train.add_argument("--config", required=True)
    train.add_argument("--archive", action="store_true")

    backup = sub.add_parser("backup", help="write a .tar.gz with the database, datasets and trained models")
    backup.add_argument("--output", default=None, help="archive path (default: ./myllm-backup-<date>.tar.gz)")

    restore = sub.add_parser("restore", help="unpack a backup into MYLLM_DATA_DIR (stop the server first)")
    restore.add_argument("archive")
    restore.add_argument("--force", action="store_true", help="replace a non-empty data folder (kept aside)")

    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.command == "backup":
        return _backup(settings, args.output)
    if args.command == "restore":
        return _restore(settings, args.archive, args.force)

    if args.command == "serve":
        import uvicorn

        if args.log_file:
            _log_to_file(args.log_file)
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        settings.resolve_admin_token()
        host, port = args.host or settings.host, args.port or settings.port
        shown = "localhost" if host in ("0.0.0.0", "::", "127.0.0.1") else host
        print(f"\n  MyLLM dashboard:  http://{shown}:{port}")
        print(f"  OpenAI-compatible API base URL: http://{shown}:{port}/v1")
        print(f"  Admin token: run 'myllm token' (stored in {settings.data_dir / 'admin_token'})\n")
        if args.reload and sys.platform == "win32":
            print("  Note: with --reload, Windows runs the server on an event loop that cannot start training jobs.\n")
        uvicorn.run("myllm.app:create_app", factory=True, host=host, port=port, reload=args.reload,
                    proxy_headers=True, forwarded_allow_ips="*")
        return 0

    if args.command == "token":
        print(settings.resolve_admin_token())
        return 0

    if args.command == "key":
        from .db import Database
        from .security import create_api_key

        settings.ensure_dirs()
        db = Database(settings.db_path)
        if args.key_command == "create":
            _, secret = create_api_key(db, args.name)
            print(secret)
        else:
            for row in db.all("SELECT id, name, prefix, revoked, last_used_at FROM api_keys ORDER BY id"):
                state = "revoked" if row["revoked"] else "active"
                print(f"{row['id']:>4}  {row['prefix']}…  {state:8}  {row['name']}  last used: {row['last_used_at']}")
        return 0

    if args.command == "train":
        from .training.train import main as train_main

        return train_main(["--config", args.config] + (["--archive"] if args.archive else []))
    return 1


def _log_to_file(path: str, keep_bytes: int = 20 * 1024**2) -> None:
    """Send print/logging output to ``path`` (UTF-8, line by line); the previous log is kept as ``<path>.1``."""
    import os
    from pathlib import Path

    log = Path(path).expanduser()
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists() and log.stat().st_size > keep_bytes:
        os.replace(log, log.with_name(log.name + ".1"))
    stream = open(log, "a", encoding="utf-8", errors="replace", buffering=1)  # noqa: SIM115 - open until exit
    sys.stdout = sys.stderr = stream


def _backup(settings: Settings, output: str | None) -> int:
    """Consistent snapshot: SQLite via its backup API, plus every file except caches and partial uploads."""
    import sqlite3
    import tarfile
    import tempfile
    from datetime import datetime
    from pathlib import Path

    data = settings.data_dir
    if not settings.db_path.exists():
        print(f"No MyLLM data found in {data}", file=sys.stderr)
        return 1
    target = Path(output or f"myllm-backup-{datetime.now():%Y%m%d-%H%M%S}.tar.gz").resolve()
    skip = {"hf-cache", "uploads"}
    with tempfile.TemporaryDirectory() as tmp:
        snapshot = Path(tmp) / "myllm.db"
        src = sqlite3.connect(settings.db_path)
        dst = sqlite3.connect(snapshot)
        src.backup(dst)
        dst.close()
        src.close()
        with tarfile.open(target, "w:gz") as tar:
            tar.add(snapshot, arcname="data/myllm.db")
            for entry in sorted(data.iterdir()):
                if entry.name in skip or entry.name.startswith("myllm.db") or entry.resolve() == target:
                    continue
                tar.add(entry, arcname=f"data/{entry.name}")
    print(f"Backup written to {target} ({target.stat().st_size / 1024**2:.1f} MB)")
    print("Restore it with: myllm restore <archive>  (MYLLM_DATA_DIR = where the data should live; stop MyLLM first)")
    print("Base models are not in the backup: MyLLM pulls them again and re-imports your fine-tunes into Ollama.")
    return 0


def _restore(settings: Settings, archive_path: str, force: bool) -> int:
    """Unpack a backup into the data folder. Paths and Ollama models are fixed when MyLLM next starts."""
    import shutil
    import tempfile
    from datetime import datetime
    from pathlib import Path

    from .services.jobs import JobError, safe_extract

    archive = Path(archive_path).expanduser().resolve()
    if not archive.is_file():
        print(f"No such file: {archive}", file=sys.stderr)
        return 1
    data = settings.data_dir
    if data.exists() and any(data.iterdir()):
        if not force:
            print(f"{data} is not empty. Stop MyLLM and run again with --force: the current data folder is kept "
                  f"next to it as '{data.name}.before-restore-<date>'.", file=sys.stderr)
            return 1
        aside = data.with_name(f"{data.name}.before-restore-{datetime.now():%Y%m%d-%H%M%S}")
        data.rename(aside)
        print(f"Current data moved to {aside}")
    data.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".myllm-restore-", dir=data.parent))
    try:
        try:
            safe_extract(archive, staging)
        except JobError as exc:
            print(f"Not restored: {exc}", file=sys.stderr)
            return 1
        source = staging / "data"
        if not (source / "myllm.db").exists():
            print("Not restored: this is not a MyLLM backup (no data/myllm.db inside)", file=sys.stderr)
            return 1
        if data.exists():
            data.rmdir()  # empty, checked above
        shutil.move(str(source), str(data))
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(f"Restored into {data}.")
    print("Start MyLLM: it fixes stored paths and puts missing models back into Ollama by itself "
          "(progress on the Overview page).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
