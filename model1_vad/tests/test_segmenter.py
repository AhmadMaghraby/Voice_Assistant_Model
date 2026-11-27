"""Segmenter logic with a fake model, so no weights are needed."""
import numpy as np
import pytest

from model1_vad import Segmenter
from model1_vad.segmenter import CHUNK


class FakeVad:
    """The first sample of each chunk is its speech probability."""
    def prob(self, chunk):
        return float(chunk[0])

    def reset(self):
        pass


def run(*parts):
    audio = np.concatenate([np.full(n * CHUNK, p, dtype=np.float32) for p, n in parts])
    return list(Segmenter(FakeVad()).segments(audio))


def test_silence_gives_nothing():
    assert run((0, 100)) == []


def test_one_sentence_with_padding():
    [s] = run((0, 20), (1, 30), (0, 40))
    assert len(s.audio) == (9 + 30 + 9) * CHUNK
    assert s.start_ms == 352 and s.end_ms == 1888


def test_short_noise_is_ignored():
    assert run((0, 10), (1, 3), (0, 40)) == []


def test_short_pause_does_not_split():
    assert len(run((1, 20), (0, 10), (1, 20), (0, 40))) == 1


def test_long_pause_splits():
    assert [s.id for s in run((1, 20), (0, 30), (1, 20), (0, 30))] == [0, 1]


def test_long_speech_is_cut():
    segments = run((1, 2000))
    assert len(segments) == 3
    assert all(len(s.audio) <= 25 * 16000 for s in segments)


def test_wrong_chunk_size():
    with pytest.raises(ValueError):
        Segmenter(FakeVad()).push(np.zeros(100, dtype=np.float32))
