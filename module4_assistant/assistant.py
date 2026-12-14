"""Module 4: decide, reply and execute (internal actions only).

Model 3 only says what the sentence means. Here we decide what to do:
- internal actions change SessionState and are logged;
- external actions (devices, monitor) go to a DeviceGateway, which for now
  is NoDevices: nothing is executed and the reply says no device is connected;
- negated or unsure commands are never executed directly: the assistant asks
  first, and the next "yes"/"no" confirms or cancels.
"""
import re
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from model3_intent.normalize import normalize_text
from shared.contracts import Action, IntentResult, PerceptionEvent, Reply

from .devices import DeviceGateway, NoDevices
from .state import PendingConfirmation, SessionState

REPLIES_FILE = Path(__file__).with_name("replies.txt")
WAKE_WORDS_FILE = Path(__file__).with_name("wake_words.txt")
CONFIRM_TIMEOUT_S = 30
OTHER, CONFIRM, CANCEL, UNCLEAR = "other", "confirm", "cancel", "unclear"
NEEDS_TOOL = {"request_tool", "ask_tool_location", "equipment_action"}
ALWAYS_CONFIRM = {"end_session"}  # asked about even when clearly understood
# intent -> action type. Anything listed in EXTERNAL affects the real world.
EXTERNAL = {"equipment_action": "equipment", "ask_vital": "read_vital"}
INTERNAL = {
    "request_tool": "log_tool_request",
    "ask_tool_location": "log_tool_location_query",
    "report_step": "mark_step",
    "ask_step": "read_steps",
    "ask_missing": "read_missing",
    "count_items": "read_counts",
    "dismiss_alert": "dismiss_alert",
    "repeat_last": "repeat_last",
    "set_reminder": "set_reminder",
    "close_checklist": "close_checklist",
    "end_session": "end_session",
}


def load_wake_words(path: Path = WAKE_WORDS_FILE) -> list:
    """Normalized names of the assistant. Empty: every sentence is for the assistant."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return [normalize_text(line) for line in lines if normalize_text(line) and line[0] != "#"]


def without_wake_word(text: str, wake_words: list) -> Optional[str]:
    """The sentence without the name at its start or end; None when there is no name."""
    words = text.split()
    for size in range(1, len(words) + 1):
        if normalize_text(" ".join(words[:size])) in wake_words:
            return " ".join(words[size:])
        if normalize_text(" ".join(words[-size:])) in wake_words:
            return " ".join(words[:-size])
    return None


def is_addressed(event: PerceptionEvent, wake_words: list) -> bool:
    """Was the sentence said to the assistant? Without wake words, always yes."""
    text = event.normalized_transcript or event.raw_transcript or ""
    return not wake_words or without_wake_word(text, wake_words) is not None


def reply_language(event: PerceptionEvent) -> str:
    """The reply follows the detected language; falls back to the script used."""
    language = (event.detected_language or "").lower()
    if language in ("ar", "en"):
        return language
    text = event.normalized_transcript or event.raw_transcript or ""
    return "ar" if re.search("[؀-ۿ]", text) else "en"


def load_replies(path: Path = REPLIES_FILE) -> dict:
    """{key: {"ar": text, "en": text}}"""
    replies = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 3:
            raise ValueError(f"{path.name}:{number}: expected 'key | ar | en'")
        replies[parts[0]] = {"ar": parts[1], "en": parts[2]}
    return replies


class Assistant:
    def __init__(self, state: Optional[SessionState] = None,
                 devices: Optional[DeviceGateway] = None,
                 replies: Optional[dict] = None,
                 confirm_timeout_s: float = CONFIRM_TIMEOUT_S,
                 wake_words: Optional[list] = None):  # None: wake_words.txt
        self.state = state or SessionState()
        self.devices = devices or NoDevices()
        self.replies = replies or load_replies()
        self.confirm_timeout = timedelta(seconds=confirm_timeout_s)
        names = load_wake_words() if wake_words is None else map(normalize_text, wake_words)
        self.wake_words = [name for name in names if name]

    def without_name(self, event: PerceptionEvent) -> PerceptionEvent:
        """The event Model 3 should read: "يا مساعد أيوه" is just "أيوه"."""
        text = without_wake_word(event.normalized_transcript or event.raw_transcript or "",
                                 self.wake_words)
        return event if text is None else replace(event, normalized_transcript=text,
                                                  raw_transcript=text)

    # ---------------- entry point
    def handle(self, intent: IntentResult, event: PerceptionEvent) -> Reply:
        language = reply_language(event)
        self._expire_pending(event)
        # the answer to our own question does not need the assistant's name
        pending, is_answer = self.state.pending, intent.intent in (CONFIRM, CANCEL)
        if pending and is_answer and self._said_at(event) < pending.created_at:
            return Reply("", language)  # said to someone else, before we even asked
        answering = pending is not None and is_answer
        if intent.intent == OTHER or not (answering or is_addressed(event, self.wake_words)):
            return Reply("", language)  # nobody asked us anything
        if intent.intent in (CONFIRM, CANCEL):
            reply = self._answer(intent, language)
        else:
            if self.state.pending:
                self.state.record("confirmation_dropped", intent=self.state.pending.intent.intent,
                                  reason="new command")
                self.state.pending = None
            reply = self._command(intent, event, language)
        if reply.text:
            self.state.last_reply = reply.text
        return reply

    # ---------------- decisions
    def _command(self, intent, event, language) -> Reply:
        if intent.intent == UNCLEAR:  # a tool was named but the request was not understood: ask
            self.state.record("unclear", tool=intent.tool, text=intent.text, event_id=event.event_id)
            action = Action("ask_clarify", {"tool": intent.tool}, "internal", "skipped")
            key = "unclear_tool" if intent.tool else "unclear"
            return Reply(self._say(key, language, tool=intent.tool), language, [action])
        if intent.negated:
            return self._ask("negation", intent, event, language)
        if intent.intent in NEEDS_TOOL and not intent.tool:
            self.state.record("tool_missing", intent=intent.intent, event_id=event.event_id)
            action = Action("ask_repeat", {"intent": intent.intent}, "internal", "skipped")
            return Reply(self._say("tool_missing", language), language, [action])
        if intent.needs_confirmation or intent.intent in ALWAYS_CONFIRM:
            return self._ask("execute", intent, event, language)
        return self._execute(intent, event, language)

    def _answer(self, intent, language) -> Reply:
        pending = self.state.pending
        if pending is None:
            return Reply("", language)  # a "yes" said to someone else
        if intent.needs_confirmation:  # the yes/no itself was unclear: ask again
            return Reply(pending.question, language, [self._action(pending.intent)], True)
        self.state.pending = None
        language = reply_language(pending.event)
        if intent.intent == CANCEL:
            # "no" to "I won't do anything, right?" is unclear, so still do nothing
            key = "negation_cancelled" if pending.kind == "negation" else "cancelled"
            self.state.record("cancelled", intent=pending.intent.intent)
            action = self._action(pending.intent, "skipped")
            return Reply(self._say(key, language), language, [action])
        if pending.kind == "negation":
            self.state.record("negation_acknowledged", intent=pending.intent.intent,
                              tool=pending.intent.tool)
            action = self._action(pending.intent, "skipped")
            return Reply(self._say("negation_ack", language), language, [action])
        if pending.kind == "close_checklist":
            return self._close_checklist(language)
        return self._execute(pending.intent, pending.event, language)

    def _ask(self, kind, intent, event, language) -> Reply:
        question = self._question(kind, intent, event, language)
        self.state.pending = PendingConfirmation(kind, intent, event, question, self.state.clock())
        self.state.record("confirmation_asked", confirmation=kind, intent=intent.intent,
                          tool=intent.tool, reasons=list(intent.reasons), event_id=event.event_id)
        return Reply(question, language, [self._action(intent)], True)

    def _question(self, kind, intent, event, language) -> str:
        if kind == "negation":
            if intent.tool:
                return self._say("confirm_negated_tool", language, tool=intent.tool)
            return self._say("confirm_negated", language)
        if intent.intent == "equipment_action" and intent.tool:
            power = intent.params.get("power")
            if power in ("on", "off"):
                return self._say(f"confirm_equipment_{power}", language, tool=intent.tool)
        if intent.intent in ("request_tool", "ask_tool_location", "count_items") and intent.tool:
            return self._say(f"confirm_{intent.intent}", language, tool=intent.tool)
        if intent.intent == "report_step" and intent.step:
            steps = self.state.find_steps(intent.step)
            name = steps[0].label(language) if len(steps) == 1 else intent.step
            return self._say("confirm_report_step", language, step=name)
        if intent.intent == "end_session":
            return self._say("confirm_end_session", language)
        text = event.normalized_transcript or event.raw_transcript
        return self._say("confirm_default", language, text=text)

    def _said_at(self, event) -> datetime:
        """When the sentence was said; live recognition can finish much later."""
        delay = event.processing_metadata.get("live_delay_s", 0)
        return self.state.clock() - timedelta(seconds=delay)

    def _expire_pending(self, event) -> None:
        pending = self.state.pending
        if pending and self._said_at(event) - pending.created_at > self.confirm_timeout:
            self.state.record("confirmation_expired", intent=pending.intent.intent)
            self.state.pending = None

    # ---------------- execution
    def _execute(self, intent, event, language) -> Reply:
        if intent.intent in EXTERNAL:
            return self._external(intent, event, language)
        handler = getattr(self, f"_do_{intent.intent}", None)
        if handler is None:  # an intent Model 3 knows but Module 4 does not handle yet
            self.state.record("unhandled_intent", intent=intent.intent, event_id=event.event_id)
            return Reply("", language)
        return handler(intent, event, language)

    def _external(self, intent, event, language) -> Reply:
        params = {k: v for k, v in {"tool": intent.tool, **intent.params}.items() if v is not None}
        action = Action(EXTERNAL[intent.intent], params, "external", "pending_confirmation")
        action.status = self.devices.execute(action)
        self.state.record("external_action", type=action.type, params=params,
                          status=action.status, event_id=event.event_id)
        if action.status != "not_connected":
            return Reply(self._say("external_done", language), language, [action])
        if intent.intent == "ask_vital":
            return Reply(self._say("vital_not_connected", language), language, [action])
        power = intent.params.get("power")
        key = f"equipment_{power}" if power in ("on", "off") else "equipment_other"
        return Reply(self._say(key, language, tool=intent.tool), language, [action])

    def _do_request_tool(self, intent, event, language) -> Reply:
        self.state.tool_requests[intent.tool] += 1
        self.state.record("tool_requested", tool=intent.tool, event_id=event.event_id)
        return self._done(intent, "tool_logged", language, tool=intent.tool)

    def _do_ask_tool_location(self, intent, event, language) -> Reply:
        self.state.record("tool_location_asked", tool=intent.tool, event_id=event.event_id)
        return self._done(intent, "tool_location", language, tool=intent.tool)

    def _do_report_step(self, intent, event, language) -> Reply:
        steps = self.state.find_steps(intent.step or "")
        if len(steps) != 1:
            key = "step_unknown" if not steps else "step_ambiguous"
            self.state.record(key, said=intent.step, event_id=event.event_id)
            names = self._join([s.label(language) for s in steps], language)
            action = self._action(intent, "skipped")
            return Reply(self._say(key, language, steps=names, text=intent.step), language, [action])
        when = self.state.mark_step(steps[0])
        return self._done(intent, "step_marked", language, step=steps[0].label(language),
                          time=when.strftime("%H:%M"), params={"step": steps[0].id})

    def _do_ask_step(self, intent, event, language) -> Reply:
        current, upcoming = self.state.current_step(), self.state.next_step()
        if current is None:
            key = "step_none_yet" if upcoming else "step_all_done"
        else:
            key = "step_status" if upcoming else "step_status_last"
        self.state.record("steps_read", event_id=event.event_id)
        return self._done(intent, key, language,
                          step=current.label(language) if current else "",
                          next=upcoming.label(language) if upcoming else "")

    def _do_ask_missing(self, intent, event, language) -> Reply:
        skipped = self.state.skipped_steps()
        if skipped:
            text = self._say("missing_some", language,
                             steps=self._join([s.label(language) for s in skipped], language))
        else:
            text = self._say("missing_none", language, count=len(self.state.remaining_steps()))
        if self.state.reminders:
            text += " " + self._say("missing_reminders", language,
                                    text=self._join(self.state.reminders, language))
        self.state.record("read_missing", skipped=[s.id for s in skipped])
        return Reply(text, language, [self._action(intent, "done")])

    def _do_count_items(self, intent, event, language) -> Reply:
        tool, s = intent.tool, self.state
        s.record("counts_read", tool=tool, event_id=event.event_id)
        if tool:
            if tool in s.item_counts:
                key, count = "count_reported", s.item_counts[tool]
            elif s.tool_requests[tool]:
                key, count = "count_tool", s.tool_requests[tool]
            else:
                key, count = "count_none", 0
            return self._done(intent, key, language, tool=tool, count=count)
        parts = [f"{name} {count}" for name, count in sorted(s.item_counts.items())]
        parts += [f"{name} {count}" for name, count in sorted(s.tool_requests.items())
                  if name not in s.item_counts and count]
        if not parts:
            return self._done(intent, "count_nothing", language)
        return self._done(intent, "count_all", language, text=self._join(parts, language))

    def _do_dismiss_alert(self, intent, event, language) -> Reply:
        if not self.state.alert_active:
            self.state.record("alert_none", event_id=event.event_id)
            return self._done(intent, "alert_none", language, status="skipped")
        self.state.alert_active, self.state.alert_text = False, ""
        self.state.record("alert_dismissed", event_id=event.event_id)
        return self._done(intent, "alert_dismissed", language)

    def _do_repeat_last(self, intent, event, language) -> Reply:
        if not self.state.last_reply:
            return self._done(intent, "repeat_none", language, status="skipped")
        self.state.record("reply_repeated", event_id=event.event_id)
        return Reply(self.state.last_reply, language, [self._action(intent, "done")])

    def _do_set_reminder(self, intent, event, language) -> Reply:
        text = intent.params.get("text") or event.normalized_transcript
        self.state.reminders.append(text)
        self.state.record("reminder_saved", text=text, tool=intent.tool, event_id=event.event_id)
        return self._done(intent, "reminder_saved", language, text=text, params={"text": text})

    def _do_close_checklist(self, intent, event, language) -> Reply:
        remaining = self.state.remaining_steps()
        if not remaining:
            return self._close_checklist(language)
        question = self._say("checklist_open_steps", language, count=len(remaining))
        self.state.pending = PendingConfirmation("close_checklist", intent, event, question,
                                                 self.state.clock())
        self.state.record("confirmation_asked", confirmation="close_checklist",
                          remaining=[s.id for s in remaining])
        return Reply(question, language, [self._action(intent)], True)

    def _close_checklist(self, language) -> Reply:
        self.state.checklist_closed = True
        self.state.record("checklist_closed", remaining=[s.id for s in self.state.remaining_steps()])
        action = Action(INTERNAL["close_checklist"], {}, "internal", "done")
        return Reply(self._say("checklist_closed", language), language, [action])

    def _do_end_session(self, intent, event, language) -> Reply:
        s = self.state
        s.ended = True
        summary = s.summary()
        s.record("session_ended", summary=summary, event_id=event.event_id)
        nothing = self._say("nothing", language)
        done = [f"{step.label(language)} {step.done_at:%H:%M}" for step in s.steps if step.done]
        tools = [f"{name} {count}" for name, count in sorted(s.tool_requests.items()) if count]
        missing = [step.label(language) for step in s.remaining_steps()]
        return self._done(intent, "session_summary", language,
                          steps=self._join(done, language) or nothing,
                          missing=self._join(missing, language) or nothing,
                          tools=self._join(tools, language) or nothing,
                          count=summary["alerts_dismissed"],
                          reminders=self._join(s.reminders, language) or nothing)

    # ---------------- helpers
    def _done(self, intent, key, language, status="done", params=None, **values) -> Reply:
        action = self._action(intent, status)
        action.params.update(params or {})
        return Reply(self._say(key, language, **values), language, [action])

    def _action(self, intent, status="pending_confirmation") -> Action:
        scope = "external" if intent.intent in EXTERNAL else "internal"
        kind = EXTERNAL.get(intent.intent) or INTERNAL.get(intent.intent, intent.intent)
        params = {k: v for k, v in {"tool": intent.tool, "step": intent.step,
                                    **intent.params}.items() if v is not None}
        return Action(kind, params, scope, status)

    def _say(self, key, language, **values) -> str:
        template = self.replies[key].get(language) or self.replies[key]["ar"]
        return template.format(**values)

    @staticmethod
    def _join(items, language) -> str:
        return ("، " if language == "ar" else ", ").join(str(i) for i in items)
