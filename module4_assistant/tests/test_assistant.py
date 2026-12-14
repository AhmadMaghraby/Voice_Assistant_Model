from datetime import datetime, timedelta

import pytest

from model3_intent import classify
from module4_assistant import Assistant, SessionState, load_steps
from module4_assistant.assistant import load_replies
from shared.contracts import Action, PerceptionEvent


class FakeClock:
    def __init__(self):
        self.now = datetime(2026, 12, 5, 10, 30)

    def __call__(self):
        return self.now


def event(text, uncertain=False, language=None):
    if language is None:
        language = "en" if text.isascii() else "ar"
    return PerceptionEvent(
        event_id=f"e-{text}", modality="audio", source="test", sample_rate=16000,
        timestamp_start=0.0, timestamp_end=1.0, detected_language=language,
        language_probability=0.9, raw_transcript=text, normalized_transcript=text,
        segments=[], terminology_matches=[], preprocessing_applied=[], uncertain=uncertain,
        uncertainty_reasons=[],
    )


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def bot(clock):
    return Assistant(SessionState(clock=clock))


def say(bot, text, **kwargs):
    e = event(text, **kwargs)
    return bot.handle(classify(e), e)


# ---- internal actions

def test_request_tool_is_logged(bot):
    reply = say(bot, "هات الـ clamp")
    assert reply.text == "تمام، سجلت طلب الـ clamp."
    assert reply.language == "ar" and not reply.needs_confirmation
    assert reply.actions == [Action("log_tool_request", {"tool": "clamp"}, "internal", "done")]
    assert bot.state.tool_requests["clamp"] == 1
    assert bot.state.log[-1]["event"] == "tool_requested"


def test_tool_location_does_not_invent_a_place(bot):
    reply = say(bot, "Where is the suction")
    assert "don't know where" in reply.text
    assert reply.actions[0].status == "done"


def test_steps_report_ask_and_missing(bot, clock):
    assert "First step" in say(bot, "What is the next step").text

    reply = say(bot, "سجل وقت بداية العملية")
    assert reply.text == "سجلت بداية العملية الساعة 10:30."
    assert reply.actions[0].params["step"] == "start"

    clock.now += timedelta(minutes=5)
    say(bot, "سجل إن الـ incision بدأت")
    state = bot.state
    assert state.current_step_id == "incision"
    assert [s.id for s in state.steps if s.done] == ["start", "incision"]
    assert state.step("incision").done_at == datetime(2026, 12, 5, 10, 35)

    reply = say(bot, "إيه الخطوة اللي بعد كده")
    assert reply.text.startswith("إحنا في الشق")
    reply = say(bot, "أنا نسيت حاجة")
    assert "مراجعة ما قبل الشق" in reply.text  # skipped between start and incision
    assert [e["event"] for e in state.log if e["event"] == "step_done"] == ["step_done"] * 2
    times = [e["time"] for e in state.log]
    assert times == sorted(times)


def test_unknown_step_marks_nothing(bot):
    reply = say(bot, "سجل إن الـ anastomosis خلصت")
    assert "مش لاقي الخطوة" in reply.text
    assert reply.actions[0].status == "skipped"
    assert not any(s.done for s in bot.state.steps)


def test_count_reports_only_what_was_logged(bot):
    assert say(bot, "عندنا كام clamp بره").text == "مفيش عدد متسجل للـ clamp."
    assert say(bot, "Count the gauze").text == "No count is logged for the gauze."
    say(bot, "هات الـ clamp")
    say(bot, "اديني clamp تاني")
    reply = say(bot, "عندنا كام clamp بره")
    assert "2" in reply.text and "مش عد فعلي" in reply.text
    bot.state.report_count("gauze", 10)
    assert "10" in say(bot, "Count the gauze").text
    assert "Nothing" not in say(bot, "how many").text


def test_dismiss_alert(bot):
    assert say(bot, "وقف التنبيه").text == "مفيش تنبيه شغال."
    bot.state.raise_alert("test")
    assert say(bot, "Stop the alert").text == "Alert dismissed."
    assert bot.state.alert_active is False


def test_repeat_last(bot):
    assert say(bot, "عيد آخر حاجة قلتها").text == "لسه ما قلتش حاجة."
    first = say(bot, "هات الـ clamp").text
    assert say(bot, "عيد آخر حاجة قلتها").text == first
    say(bot, "الجو حر النهارده")  # silent, does not replace the last reply
    assert say(bot, "Repeat the last step").text == first


def test_reminder_is_saved_and_shown_with_missing(bot):
    assert say(bot, "فكرني أشيل الـ drain").text == "سجلت التفكير: أشيل الـ drain."
    assert "أشيل الـ drain" in say(bot, "أنا نسيت حاجة").text


def test_close_checklist_warns_then_confirms(bot):
    reply = say(bot, "خلصنا اقفل الـ checklist")
    assert reply.needs_confirmation and "7 خطوات" in reply.text
    assert bot.state.checklist_closed is False
    assert say(bot, "ايوه").text == "قفلت الـ checklist."
    assert bot.state.checklist_closed is True


def test_close_checklist_when_all_done(bot):
    for step in bot.state.steps:
        bot.state.mark_step(step)
    reply = say(bot, "Close the checklist")
    assert reply.text == "Checklist closed." and not reply.needs_confirmation


# ---- external actions are never executed

@pytest.mark.parametrize("text,key", [
    ("شغل الـ suction دلوقتي", "مفيش جهاز متوصل"),
    ("Turn on the suction", "No device is connected"),
    ("الـ blood pressure كام", "مونيتور"),
    ("What is the blood pressure", "no monitor"),
])
def test_external_scope_is_not_connected(bot, text, key):
    reply = say(bot, text)
    assert key in reply.text
    assert [(a.scope, a.status) for a in reply.actions] == [("external", "not_connected")]


def test_external_goes_through_the_gateway_only():
    calls = []

    class RecordingGateway:
        def execute(self, action):
            calls.append(action)
            return "not_connected"

    bot = Assistant(SessionState(), devices=RecordingGateway())
    say(bot, "وقف الـ suction")
    assert calls[0].type == "equipment" and calls[0].params == {"tool": "suction", "power": "off"}


# ---- confirmation (two turns)

def test_uncertain_then_yes_executes(bot):
    reply = say(bot, "هات الـ clamp", uncertain=True)
    assert reply.needs_confirmation and reply.text == "عايز الـ clamp؟"
    assert reply.actions[0].status == "pending_confirmation"
    assert bot.state.tool_requests["clamp"] == 0
    reply = say(bot, "ايوه")
    assert reply.text == "تمام، سجلت طلب الـ clamp."
    assert bot.state.tool_requests["clamp"] == 1 and bot.state.pending is None


def test_uncertain_then_no_cancels(bot):
    say(bot, "Give me the scalpel", uncertain=True)
    reply = say(bot, "no")
    assert reply.text == "OK, cancelled." and reply.actions[0].status == "skipped"
    assert bot.state.tool_requests["scalpel"] == 0


def test_negated_is_never_executed_even_after_yes(bot):
    reply = say(bot, "مش عايز scalpel دلوقتي")
    assert reply.needs_confirmation and "scalpel" in reply.text
    reply = say(bot, "ايوه")
    assert reply.text == "تمام، مش هعمل حاجة."
    assert reply.actions[0].status == "skipped"
    assert bot.state.tool_requests["scalpel"] == 0


def test_negated_then_no_still_does_nothing(bot):
    say(bot, "متشغلش الـ suction")
    reply = say(bot, "لا")
    assert reply.actions[0].status == "skipped"
    assert not any(e["event"] == "external_action" for e in bot.state.log)


def test_confirmed_external_is_still_not_connected(bot):
    say(bot, "شغل الـ suction", uncertain=True)
    reply = say(bot, "تمام")
    assert reply.actions[0].status == "not_connected"


def test_yes_without_question_is_silent(bot):
    reply = say(bot, "تمام")
    assert reply.text == "" and reply.actions == []


def test_unclear_yes_asks_again(bot):
    question = say(bot, "هات الـ clamp", uncertain=True).text
    reply = say(bot, "ايوه", uncertain=True)
    assert reply.text == question and reply.needs_confirmation
    assert bot.state.tool_requests["clamp"] == 0 and bot.state.pending is not None


def test_new_command_drops_the_question(bot):
    say(bot, "هات الـ clamp", uncertain=True)
    say(bot, "وقف التنبيه")
    assert bot.state.pending is None
    assert say(bot, "ايوه").text == ""
    assert bot.state.tool_requests["clamp"] == 0


def test_question_expires(bot, clock):
    say(bot, "هات الـ clamp", uncertain=True)
    clock.now += timedelta(seconds=31)
    assert say(bot, "ايوه").text == ""
    assert bot.state.tool_requests["clamp"] == 0


def test_slow_recognition_does_not_expire_the_question(bot, clock):
    say(bot, "هات الـ clamp", uncertain=True)
    clock.now += timedelta(seconds=75)
    answer = event("ايوه")
    answer.processing_metadata["live_delay_s"] = 70.0  # said 5 seconds after the question
    assert bot.handle(classify(answer), answer).actions[0].status == "done"


def test_yes_said_before_the_question_does_not_confirm(bot, clock):
    say(bot, "هات الـ clamp", uncertain=True)
    clock.now += timedelta(seconds=5)
    earlier = event("تمام")  # said to the nurse while the ASR was still busy
    earlier.processing_metadata["live_delay_s"] = 8.0
    assert bot.handle(classify(earlier), earlier).text == ""
    assert bot.state.tool_requests["clamp"] == 0
    assert say(bot, "ايوه").actions[0].status == "done"  # the question still waits


def test_missing_tool_asks_to_repeat_without_pending(bot):
    reply = say(bot, "هات الحاجة دي")
    assert reply.text == "مش فاهم الأداة. قولها تاني؟"
    assert bot.state.pending is None and reply.actions[0].status == "skipped"


# ---- silence and language

def test_other_is_silent(bot):
    for text in ("الجو حر النهارده", "ثبت الـ retractor هنا", "متشيلش الـ clamp",
                 "المريض أخد الـ antibiotic ولا لأ"):
        reply = say(bot, text)
        assert reply.text == "" and reply.actions == []
    assert bot.state.log == []


def test_reply_language_follows_detected_language(bot):
    assert say(bot, "Give me the scalpel").language == "en"
    assert say(bot, "Give me the scalpel").text.startswith("OK")
    assert say(bot, "ناولني المشرط").language == "ar"
    # the detected language wins, even for a mixed sentence
    reply = say(bot, "هات الـ clamp", language="en")
    assert reply.language == "en" and reply.text.startswith("OK")
    # no detected language: fall back to the script
    assert say(bot, "هات الـ clamp", language="").language == "ar"


# ---- data files

def test_steps_file_is_a_marked_placeholder():
    from module4_assistant.state import STEPS_FILE
    assert "PLACEHOLDER" in STEPS_FILE.read_text(encoding="utf-8")
    assert [s.id for s in load_steps()][0] == "start"


def test_every_reply_has_both_languages():
    for key, texts in load_replies().items():
        assert texts["ar"] and texts["en"], key


# ---- "I did not understand" when a tool is named but the request is unclear

def test_unclear_tool_asks_what_is_needed_and_executes_nothing(bot):
    reply = say(bot, "الـ suction شغال ولا لأ")
    assert reply.text == "مفهمتش، تقصد إيه بالـ suction؟"
    assert reply.actions[0].type == "ask_clarify" and reply.actions[0].status == "skipped"
    assert bot.state.pending is None and bot.state.tool_requests["suction"] == 0
    assert say(bot, "Is the suction on").text == "I didn't understand. What do you need with the suction?"


def test_staff_instruction_with_a_tool_stays_silent(bot):
    for text in ("شيل الـ clamp", "متشيلش الـ clamp", "Remove the clamp"):
        assert say(bot, text).text == ""
    assert bot.state.log == []


def test_unclear_drops_a_waiting_question(bot):
    say(bot, "هات الـ clamp", uncertain=True)
    say(bot, "غير الـ scalpel ده")
    assert say(bot, "ايوه").text == "" and bot.state.tool_requests["clamp"] == 0
