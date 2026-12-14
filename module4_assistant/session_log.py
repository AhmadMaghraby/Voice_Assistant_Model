"""Write every entry of SessionState.log to a JSON-lines file, one line per entry."""
import json
import sys
from datetime import datetime
from pathlib import Path

SESSIONS_FOLDER = Path("outputs/sessions")  # gitignored


def new_log_path(folder: Path = SESSIONS_FOLDER) -> Path:
    return folder / f"{datetime.now():%Y%m%d_%H%M%S}.jsonl"


class SessionLog:
    """Pass it as SessionState(on_record=...).

    A full disk must not stop the assistant in the middle of an operation: the
    first write error is printed, and the log in memory stays complete.
    """

    def __init__(self, path: Path):
        self.path = path
        self.failed = False

    def __call__(self, entry: dict) -> None:
        line = json.dumps(entry, ensure_ascii=False, default=_to_json)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError as error:
            if not self.failed:
                print(f"WARNING: session log is not being saved: {error}", file=sys.stderr)
            self.failed = True


def _to_json(value):
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds")
    raise TypeError(f"cannot write {type(value).__name__} to the session log")
