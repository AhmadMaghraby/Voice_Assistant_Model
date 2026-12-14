"""The recorder window with a fake screen, clock and microphone."""
from unittest.mock import MagicMock

import numpy as np
import pytest

from finetuning import dataset, record

RATE = dataset.SAMPLE_RATE


class FakeMicrophone:
    def InputStream(self, callback, **_):
        self.callback, self.open = callback, True
        return self

    def start(self):
        pass

    def stop(self):
        self.open = False

    def close(self):
        pass

    def speak(self, seconds, level=0.5):
        self.callback(np.full((int(seconds * RATE), 1), level, np.float32))


@pytest.fixture
def window(monkeypatch, tmp_path):
    monkeypatch.setattr(record, "tk", MagicMock())
    root, microphone = MagicMock(), FakeMicrophone()
    recorder = record.Recorder(root, microphone, [(1, "mixed", "هات الـ clamp")], tmp_path, "spk01")
    return recorder, root, microphone


def test_tail_after_the_stop_key_is_kept(window, tmp_path):
    recorder, root, microphone = window
    recorder.toggle()
    microphone.speak(1.0)
    recorder.toggle()  # stop
    delay, finish = root.after.call_args.args
    assert delay == record.TAIL_S * 1000 == 500
    assert microphone.open and recorder.audio is None
    microphone.speak(0.5, level=0.25)  # the last syllable
    finish()
    assert not microphone.open
    assert len(recorder.audio) == 1.5 * RATE and recorder.audio[-1] == 0.25
    recorder.keep()
    assert len(dataset.read_metadata(tmp_path)) == 1


def test_keys_do_nothing_during_the_tail(window, tmp_path):
    recorder, root, microphone = window
    recorder.toggle()
    microphone.speak(1.0)
    recorder.toggle()
    recorder.toggle()
    recorder.keep()
    recorder.skip()
    assert root.after.call_count == 1 and microphone.open
    assert dataset.read_metadata(tmp_path) == [] and len(recorder.prompts) == 1


def test_tail_does_not_hide_a_too_short_recording(window):
    recorder, root, microphone = window
    recorder.toggle()
    microphone.speak(0.1)
    recorder.toggle()
    microphone.speak(0.5)
    root.after.call_args.args[1]()
    assert recorder.audio is None
    recorder.toggle()  # and it can start again
    assert microphone.open
