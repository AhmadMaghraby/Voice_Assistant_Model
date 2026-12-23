"""JSON lines of the VAD -> ASR -> intent mode."""
import io
import json

import numpy as np
import pytest
import soundfile as sf

from shared import intent_pipeline
from shared.assistant_pipeline import text_event
from shared.contracts import SAMPLE_RATE
from shared.intent_pipeline import to_dict
from shared.pipeline import PerceptionPipeline
from shared.tests.test_live import SENTENCE, FakeAsr, FakeVad

from model3_intent import classify


def as_dict(text, uncertain=False):
    event = text_event(text, uncertain)
    return to_dict(event, classify(event))


def test_a_clear_command_is_safe_to_act_on():
    result = as_dict("Turn off the suction")
    assert (result["intent"], result["tool"], result["params"]) == (
        "equipment_action", "suction", {"power": "off"})
    assert result["safe_to_act"] and result["text"] == "Turn off the suction"


@pytest.mark.parametrize("text,uncertain", [
    ("Do not turn off the suction", False), ("Turn off the suction", True),
    ("هو الـ gauze ناقص", False), ("القهوة بردت", False), ("Nefer turn off the suction", False)])
def test_everything_else_is_not(text, uncertain):
    assert not as_dict(text, uncertain)["safe_to_act"]


def test_typed_lines_become_json_lines(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("هات الـ clamp\n\nStop the alert\n"))
    assert intent_pipeline.main(["--text"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["intent"] for line in lines] == ["request_tool", "dismiss_alert"]
    assert lines[0]["text"] == "هات الـ clamp"


def test_wav_prints_only_json_on_stdout(tmp_path, monkeypatch, capsys):
    path = tmp_path / "a.wav"
    sf.write(path, np.concatenate(SENTENCE + SENTENCE), SAMPLE_RATE)

    def load(args):
        print("Loading...")  # like the real one: must not end up between the JSON lines
        return PerceptionPipeline(FakeVad(), FakeAsr("Give me the clamp", "Where is the gauze"))

    monkeypatch.setattr(intent_pipeline, "load_perception", load)
    assert intent_pipeline.main(["--wav", str(path)]) == 0
    captured = capsys.readouterr()
    lines = [json.loads(line) for line in captured.out.splitlines()]
    assert [(line["intent"], line["tool"]) for line in lines] == [
        ("request_tool", "clamp"), ("ask_tool_location", "gauze")]
    assert lines[0]["end_s"] <= lines[1]["start_s"]
    assert "Loading..." in captured.err


def test_missing_file_is_a_clear_error():
    with pytest.raises(SystemExit, match="could not decode audio file"):
        intent_pipeline.main(["--wav", "missing.wav"])
