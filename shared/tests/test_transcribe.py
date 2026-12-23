"""The transcript-only command, without speech models."""
import numpy as np
import pytest
import soundfile as sf

from shared import transcribe
from shared.contracts import SAMPLE_RATE
from shared.pipeline import PerceptionPipeline
from shared.tests.test_live import SENTENCE, FakeAsr, FakeVad


def test_wav_prints_only_the_text(tmp_path, monkeypatch, capsys):
    path = tmp_path / "a.wav"
    sf.write(path, np.concatenate(SENTENCE * 3), SAMPLE_RATE)

    def load(args):
        print("Loading...")
        return PerceptionPipeline(FakeVad(), FakeAsr("هات الـ clamp", "", "Where is the gauze"))

    monkeypatch.setattr(transcribe, "load_perception", load)
    assert transcribe.main(["--wav", str(path)]) == 0
    captured = capsys.readouterr()
    assert captured.out == "هات الـ clamp\nWhere is the gauze\n"  # an empty sentence is not a line
    assert "Loading..." in captured.err


def test_microphone_messages_stay_off_stdout(monkeypatch, capsys):
    def listen(printer, perception, device):
        print("Listening. Ctrl+C to stop.")
        printer.run(perception)
        raise KeyboardInterrupt

    events = PerceptionPipeline(FakeVad(), FakeAsr("تمام")).process_audio(np.concatenate(SENTENCE))
    monkeypatch.setattr(transcribe, "load_perception", lambda args: events)
    monkeypatch.setattr(transcribe, "listen", listen)
    assert transcribe.main([]) == 0
    captured = capsys.readouterr()
    assert captured.out == "تمام\n" and "Stopped." in captured.err


def test_a_missing_file_is_a_clear_error():
    with pytest.raises(SystemExit, match="could not decode audio file"):
        transcribe.main(["--wav", "missing.wav"])


def test_there_is_nothing_to_type():
    with pytest.raises(SystemExit):
        transcribe.main(["--text"])
