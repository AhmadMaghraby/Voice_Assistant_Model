"""Everything Module 4 remembers during one operation. Internal only."""
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from model3_intent.normalize import normalize_text

STEPS_FILE = Path(__file__).with_name("steps.txt")


@dataclass
class Step:
    id: str
    label_ar: str
    label_en: str
    aliases: list  # normalized phrases
    done: bool = False
    done_at: Optional[datetime] = None

    def label(self, language: str) -> str:
        return self.label_en if language == "en" else self.label_ar


def steps_file(surgery: Optional[str] = None, folder: Path = STEPS_FILE.parent) -> Path:
    """steps.txt, or steps_<surgery>.txt for one type of surgery."""
    if surgery is None:
        return folder / STEPS_FILE.name
    path = folder / f"steps_{surgery}.txt"
    if not path.is_file():
        known = sorted(p.stem[len("steps_"):] for p in folder.glob("steps_*.txt"))
        raise ValueError(f"no steps for surgery '{surgery}': {path.name} not found "
                         f"(available: {', '.join(known) or 'none, only the default steps.txt'})")
    return path


def is_placeholder(path: Path = STEPS_FILE) -> bool:
    """True while the file is still the example list, not the team's real steps."""
    return "PLACEHOLDER" in path.read_text(encoding="utf-8-sig")


def load_steps(path: Path = STEPS_FILE) -> list:
    """Steps in order. Any mistake in the file stops loading with its line number."""
    steps, seen = [], {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        where = f"{path.name}:{number}"
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 4:
            raise ValueError(f"{where}: expected 'id | ar | en | aliases'")
        step_id, label_ar, label_en, aliases = parts
        if not re.fullmatch("[a-z][a-z0-9_]*", step_id):
            raise ValueError(f"{where}: bad id '{step_id}' (small English letters, digits and _)")
        if step_id in {s.id for s in steps}:
            raise ValueError(f"{where}: id '{step_id}' is repeated")
        if not label_ar or not label_en:
            raise ValueError(f"{where}: step '{step_id}' needs an Arabic and an English name")
        phrases = {normalize_text(p) for p in [label_ar, label_en, *aliases.replace("،", ",").split(",")]}
        phrases.discard("")
        for phrase in phrases:
            if seen.get(phrase, step_id) != step_id:
                raise ValueError(f"{where}: '{phrase}' already means {seen[phrase]}")
            seen[phrase] = step_id
        steps.append(Step(step_id, label_ar, label_en, sorted(phrases)))
    if not steps:
        raise ValueError(f"{path.name}: no steps")
    return steps


@dataclass
class PendingConfirmation:
    """A command waiting for the doctor's yes/no."""
    kind: str  # "execute", "negation", "close_checklist"
    intent: Any  # IntentResult
    event: Any  # PerceptionEvent
    question: str
    created_at: datetime


@dataclass
class SessionState:
    steps: list = field(default_factory=load_steps)
    clock: Callable[[], datetime] = datetime.now
    log: list = field(default_factory=list)  # ordered, every entry has a time
    current_step_id: Optional[str] = None
    tool_requests: Counter = field(default_factory=Counter)
    item_counts: dict = field(default_factory=dict)  # tool -> count reported by the doctor
    alert_active: bool = False
    alert_text: str = ""
    reminders: list = field(default_factory=list)
    checklist_closed: bool = False
    last_reply: str = ""
    pending: Optional[PendingConfirmation] = None
    ended: bool = False
    on_record: Optional[Callable[[dict], None]] = None  # e.g. session_log.SessionLog

    def record(self, event: str, **details) -> dict:
        entry = {"time": self.clock(), "event": event, **details}
        self.log.append(entry)
        if self.on_record is not None:
            self.on_record(entry)
        return entry

    # ---- steps
    def step(self, step_id: Optional[str]) -> Optional[Step]:
        return next((s for s in self.steps if s.id == step_id), None)

    def find_steps(self, phrase: str) -> list:
        """Steps whose names or aliases appear as whole words in the phrase."""
        words = normalize_text(phrase).split()
        found = []
        for step in self.steps:
            for alias in step.aliases:
                size = len(alias.split())
                if any(" ".join(words[i:i + size]) == alias for i in range(len(words) - size + 1)):
                    found.append(step)
                    break
        return found

    def mark_step(self, step: Step) -> datetime:
        when = self.clock()
        step.done, step.done_at = True, when
        self.current_step_id = step.id
        self.record("step_done", step=step.id)
        return when

    def current_step(self) -> Optional[Step]:
        return self.step(self.current_step_id)

    def next_step(self) -> Optional[Step]:
        """First step not done after the current one (from the start if none yet)."""
        start = self.steps.index(self.current_step()) + 1 if self.current_step() else 0
        return next((s for s in self.steps[start:] if not s.done), None)

    def skipped_steps(self) -> list:
        """Steps not done that come before the furthest done step."""
        done = [i for i, s in enumerate(self.steps) if s.done]
        return [s for s in self.steps[:done[-1]] if not s.done] if done else []

    def remaining_steps(self) -> list:
        return [s for s in self.steps if not s.done]

    # ---- counts the doctor reported (no voice command sets this yet)
    def report_count(self, tool: str, count: int) -> None:
        self.item_counts[tool] = count
        self.record("count_reported", tool=tool, count=count)

    # ---- end of the operation
    def summary(self) -> dict:
        return {
            "steps_done": [{"step": s.id, "time": s.done_at} for s in self.steps if s.done],
            "steps_not_logged": [s.id for s in self.remaining_steps()],
            "tools_requested": dict(self.tool_requests),
            "alerts_dismissed": sum(entry["event"] == "alert_dismissed" for entry in self.log),
            "reminders_pending": list(self.reminders),
        }

    # ---- alerts (raised by future modules; only dismissed by voice for now)
    def raise_alert(self, text: str) -> None:
        self.alert_active, self.alert_text = True, text
        self.record("alert_raised", text=text)
