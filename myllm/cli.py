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

    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.command == "backup":
        return _backup(settings, args.output)

    if args.command == "serve":
        import uvicorn

        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        settings.resolve_admin_token()
        host, port = args.host or settings.host, args.port or settings.port
        print(f"\n  MyLLM dashboard:  http://{'localhost' if host == '0.0.0.0' else host}:{port}")
        print(f"  OpenAI-compatible API base URL: http://{'localhost' if host == '0.0.0.0' else host}:{port}/v1")
        print(f"  Admin token: run 'myllm token' (stored in {settings.data_dir / 'admin_token'})\n")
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
    print("Restore: stop MyLLM, extract the archive and point MYLLM_DATA_DIR at the extracted data/ folder.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
