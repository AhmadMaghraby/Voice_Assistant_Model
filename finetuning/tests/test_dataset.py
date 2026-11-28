import re

import numpy as np
import pytest

from finetuning import dataset

AUDIO = (0.3 * np.sin(np.linspace(0, 2000, 16000))).astype(np.float32)


def test_prompts_follow_the_writing_rules():
    prompts = dataset.load_prompts()
    ids = [p[0] for p in prompts]
    assert len(ids) == len(set(ids))
    assert {p[1] for p in prompts} == set(dataset.TYPES)
    for _, _, text in prompts:
        assert not re.search("[ً-ْ.,!?،؟]", text), text


def test_save_resume_and_redo(tmp_path):
    prompts = [(1, "mixed", "هات الـ clamp"), (2, "english", "Stop the alert")]
    dataset.save_recording(tmp_path, "spk01", prompts[0], AUDIO)
    dataset.save_recording(tmp_path, "spk01", prompts[0], AUDIO)  # redo: still one row
    rows = dataset.read_metadata(tmp_path)
    assert rows == [{"file": "audio/spk01_0001.wav", "speaker": "spk01",
                     "type": "mixed", "text": "هات الـ clamp"}]
    assert dataset.pending(prompts, tmp_path, "spk01") == prompts[1:]
    assert dataset.pending(prompts, tmp_path, "spk02") == prompts


def test_bad_audio_is_reported():
    assert dataset.audio_problem(AUDIO) == ""
    assert dataset.audio_problem(AUDIO[:100])
    assert dataset.audio_problem(AUDIO * 0.01)
    assert dataset.audio_problem(np.ones(16000, dtype=np.float32))


def test_speaker_name():
    assert dataset.check_speaker("spk01") == "spk01"
    with pytest.raises(ValueError):
        dataset.check_speaker("../x")
