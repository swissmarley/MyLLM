import sys

from myllm import cli
from myllm.config import Settings


def test_server_listens_on_this_machine_only_by_default(monkeypatch):
    monkeypatch.delenv("MYLLM_HOST", raising=False)
    assert Settings.from_env().host == "127.0.0.1"
    monkeypatch.setenv("MYLLM_HOST", "0.0.0.0")
    assert Settings.from_env().host == "0.0.0.0"


def test_log_file_gets_the_output_and_is_rotated(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "stdout", sys.stdout)  # restored after the test
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    log = tmp_path / "logs" / "myllm.log"
    log.parent.mkdir()
    log.write_text("old run\n" * 20, encoding="utf-8")
    cli._log_to_file(str(log), keep_bytes=100)
    print("ciao è 🙂")
    print("an error", file=sys.stderr)
    sys.stdout.close()
    assert log.read_text(encoding="utf-8") == "ciao è 🙂\nan error\n"
    assert (tmp_path / "logs" / "myllm.log.1").read_text(encoding="utf-8").startswith("old run")
