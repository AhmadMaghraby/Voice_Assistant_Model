"""Steps files, wake word, session log, end of session, speakers."""
import json
from types import SimpleNamespace

import pytest

from model3_intent import classify
from module4_assistant import (Assistant, SessionLog, SessionState, create_speaker, is_placeholder,
                               load_steps, steps_file)
from module4_assistant.assistant import load_wake_words, without_wake_word
from module4_assistant.speaker import PrintSpeaker, TtsSpeaker
from shared.assistant_pipeline import text_event


def say(bot, text, uncertain=False):
    event = bot.without_name(text_event(text, uncertain))
    return bot.handle(classify(event), text_event(text, uncertain))


# ---- steps per surgery

def test_steps_file_per_surgery(tmp_path):
    (tmp_path / "steps_hernia.txt").write_text("open | فتح | opening | open\n", encoding="utf-8")
    path = steps_file("hernia", tmp_path)
    assert [s.id for s in load_steps(path)] == ["open"] and not is_placeholder(path)
    assert is_placeholder(steps_file())
    with pytest.raises(ValueError, match="steps_heart.txt not found.*available: hernia"):
        steps_file("heart", tmp_path)


@pytest.mark.parametrize("content,message", [
    ("", "no steps"),
    ("open | فتح | opening", "steps.txt:1: expected"),
    ("Open it | فتح | opening | x", "bad id"),
    ("open | | opening | x", "needs an Arabic and an English name"),
    ("a | واحد | one | x\na | اتنين | two | y", "steps.txt:2: id 'a' is repeated"),
    ("a | واحد | one | x\nb | اتنين | two | x", "steps.txt:2: 'x' already means a"),
])
def test_bad_steps_files_say_what_is_wrong(tmp_path, content, message):
    path = tmp_path / "steps.txt"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_steps(path)


def test_unknown_step_is_named_in_the_reply():
    reply = say(Assistant(), "سجل إن الـ anastomosis خلصت")
    assert "anastomosis" in reply.text and reply.actions[0].status == "skipped"


# ---- wake word

def test_default_wake_words_accept_everything():
    assert load_wake_words() == []
    assert say(Assistant(), "هات الـ clamp").actions[0].status == "done"


def test_wake_word_file(tmp_path):
    path = tmp_path / "wake.txt"
    path.write_text("# comment\n\nيا مُساعد\nAssistant\n", encoding="utf-8")
    assert load_wake_words(path) == ["يا مساعد", "assistant"]


def test_wake_word_is_needed_at_the_start_or_the_end():
    bot = Assistant(wake_words=["يا مساعد", "assistant"])
    assert say(bot, "هات الـ clamp").text == ""
    assert say(bot, "هات يا مساعد الدكتور الـ clamp").text == ""
    assert bot.state.log == []
    for text in ("يا مساعد، هات الـ clamp", "هات الـ clamp يا مساعد", "Assistant give me the clamp"):
        assert say(bot, text).actions[0].status == "done"
    assert bot.state.tool_requests["clamp"] == 3
    assert say(bot, "يا مساعد").text == ""  # only the name


def test_answers_need_no_name_only_while_a_question_waits():
    bot = Assistant(wake_words=["يا مساعد"])
    assert say(bot, "ايوه").text == ""
    say(bot, "يا مساعد هات الـ clamp", uncertain=True)
    assert say(bot, "هات الـ gauze").text == ""  # said to the team: the question still waits
    assert say(bot, "ايوه").actions[0].status == "done"
    say(bot, "يا مساعد هات الـ clamp", uncertain=True)
    assert say(bot, "يا مساعد أيوه").actions[0].status == "done"
    assert bot.state.tool_requests == {"clamp": 2}


def test_name_is_removed_from_the_sentence():
    assert without_wake_word("يا مساعد فكرني أشيل الـ drain", ["يا مساعد"]) == "فكرني أشيل الـ drain"
    assert without_wake_word("فكرني أشيل الـ drain", ["يا مساعد"]) is None


# ---- session log and end of session

def test_every_action_is_written_to_the_log(tmp_path):
    path = tmp_path / "new" / "session.jsonl"
    bot = Assistant(SessionState(on_record=SessionLog(path)))
    for text in ("هات الـ clamp", "What is the next step", "how many", "وقف التنبيه",
                 "شغل الـ suction", "عيد آخر حاجة"):
        say(bot, text)
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [line["event"] for line in lines] == ["tool_requested", "steps_read", "counts_read",
                                                 "alert_none", "external_action", "reply_repeated"]
    assert all(line["time"] for line in lines) and lines[0]["tool"] == "clamp"


def test_log_write_error_is_reported_once_and_does_not_stop(tmp_path, capsys):
    bot = Assistant(SessionState(on_record=SessionLog(tmp_path)))  # a folder cannot be written
    assert say(bot, "هات الـ clamp").actions[0].status == "done"
    say(bot, "هات الـ clamp")
    assert capsys.readouterr().err.count("session log is not being saved") == 1
    assert len(bot.state.log) == 2


@pytest.mark.parametrize("text", ["خلصنا العملية", "End surgery", "انهي الجلسة"])
def test_end_session_always_asks_first(text):
    bot = Assistant()
    reply = say(bot, text)
    assert reply.needs_confirmation and not bot.state.ended
    say(bot, "لا")
    assert not bot.state.ended


def test_end_session_summary():
    bot = Assistant()
    bot.state.raise_alert("test")
    for text in ("سجل وقت بداية العملية", "هات الـ clamp", "هات الـ clamp", "وقف التنبيه",
                 "فكرني أشيل الـ drain", "خلصنا العملية"):
        say(bot, text)
    reply = say(bot, "ايوه")
    assert bot.state.ended
    for part in ("بداية العملية", "clamp 2", "تنبيهات اتقفلت: 1", "أشيل الـ drain", "نهاية العملية"):
        assert part in reply.text
    summary = bot.state.log[-1]["summary"]
    assert summary["steps_done"][0]["step"] == "start" and len(summary["steps_not_logged"]) == 6
    assert summary["tools_requested"] == {"clamp": 2} and summary["alerts_dismissed"] == 1
    assert summary["reminders_pending"] == ["أشيل الـ drain"]


def test_negated_end_never_ends():
    bot = Assistant()
    say(bot, "لسه ما خلصناش العملية")
    say(bot, "ايوه")
    assert not bot.state.ended


# ---- speakers

class FakeEngine:
    def __init__(self, voices, broken=False):
        self.voices, self.broken, self.said = voices, broken, []

    def getProperty(self, name):
        return self.voices

    def setProperty(self, name, value):
        self.voice = value

    def say(self, text):
        if self.broken:
            raise RuntimeError("no audio device")
        self.said.append((self.voice, text))

    def runAndWait(self):
        pass


ENGLISH = SimpleNamespace(id="TTS_MS_EN-US_DAVID", name="David", languages=[])
ARABIC = SimpleNamespace(id="ar1", name="Hoda", languages=[b"\x05ar_EG"])


def test_tts_uses_the_voice_of_the_language(capsys):
    engine = FakeEngine([ENGLISH, ARABIC])
    speaker = TtsSpeaker(engine)
    speaker.say("تمام", "ar")
    speaker.say("OK", "en")
    assert engine.said == [("ar1", "تمام"), ("TTS_MS_EN-US_DAVID", "OK")]
    assert "تمام" in capsys.readouterr().out


def test_tts_without_an_arabic_voice_prints_and_says_so(capsys):
    engine = FakeEngine([ENGLISH])
    TtsSpeaker(engine).say("تمام", "ar")
    output = capsys.readouterr()
    assert engine.said == [] and "تمام" in output.out and "no 'ar' voice" in output.err


def test_tts_failure_while_speaking_is_reported(capsys):
    TtsSpeaker(FakeEngine([ENGLISH, ARABIC], broken=True)).say("OK", "en")
    output = capsys.readouterr()
    assert "OK" in output.out and "no audio device" in output.err


def test_missing_tts_package_falls_back_to_print(monkeypatch, capsys):
    monkeypatch.setitem(__import__("sys").modules, "pyttsx3", None)  # import fails
    assert isinstance(create_speaker("tts"), PrintSpeaker)
    assert "printing instead" in capsys.readouterr().err
    with pytest.raises(ValueError):
        create_speaker("radio")
