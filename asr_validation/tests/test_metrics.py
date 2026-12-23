import json

import numpy as np
import pytest

from asr_validation.metrics import compare, count_errors, latin_words, lost_speech, summarize
from shared.contracts import SpeechSegment


def rows(errors: list, name="mixed", condition="clean") -> list:
    return [{"set": name, "id": str(i), "condition": condition, "counts": [e, 10, e, 40]}
            for i, e in enumerate(errors)]


def test_errors_of_one_sentence():
    assert count_errors("هات الـ clamp", "هات clamp") == (1, 3, 3, 12)
    assert count_errors("", "two words")[0] == 2


def test_the_interval_holds_the_value_and_is_repeatable():
    data = rows([0, 1, 5, 2, 0, 3, 1, 0])
    wer = summarize(data)["mixed"]["wer"]
    assert wer[0] == pytest.approx(12 / 80) and wer[1] < wer[0] < wer[2]
    assert summarize(data)["mixed"]["wer"] == wer


def test_the_average_gives_every_set_the_same_weight():
    result = summarize(rows([0] * 20) + rows([10] * 2, name="msa"))
    assert result["average"]["wer"][0] == pytest.approx(0.5)


def test_a_clear_difference_is_outside_zero_and_no_difference_is_not():
    old = rows([4, 5, 6, 4, 5, 6])
    assert compare(old, rows([1, 1, 2, 1, 1, 2]))["average"][2] < 0
    assert compare(old, old)["average"] == (0, 0, 0)


def test_only_the_same_clips_can_be_compared():
    with pytest.raises(ValueError, match="same clips"):
        compare(rows([1, 2]), rows([1]))


def test_english_words_written_in_arabic_letters_are_counted():
    assert latin_words("خلصت الـ task و review", "خلصت التاسك و review") == (1, 2)


def segment(start_ms, end_ms):
    return SpeechSegment(0, start_ms, end_ms, np.zeros(1, dtype=np.float32))


def test_lost_speech_at_the_start_the_end_and_everywhere():
    frames = np.zeros(100, dtype=bool)
    frames[10:60] = True  # 320 to 1920 ms
    whole = lost_speech(frames, [segment(0, 3200)])
    assert whole["lost_ms"] == 0 and whole["speech_ms"] == 1600 and not whole["missed"]
    cut = lost_speech(frames, [segment(640, 1600)])
    assert (cut["start_ms"], cut["end_ms"], cut["lost_ms"]) == (320, 320, 640)
    assert lost_speech(frames, [])["missed"]
    json.dumps(cut)  # goes to a json file
