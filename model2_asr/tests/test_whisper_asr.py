"""Wrapper logic with a fake model, so no weights are downloaded."""
from types import SimpleNamespace

import numpy as np

from model2_asr import WhisperAsr, load_terms
from shared.contracts import SpeechSegment


class FakeModel:
    def __init__(self, *parts, languages=(("ar", 0.9), ("en", 0.1))):
        self.parts = parts
        self.languages = list(languages)

    def detect_language(self, audio):
        return self.languages[0][0], self.languages[0][1], self.languages

    def transcribe(self, audio, **options):
        self.options = options
        return iter(self.parts), None


def part(text, logprob, start=0.0, end=1.0):
    return SimpleNamespace(text=text, avg_logprob=logprob, start=start, end=end)


SEGMENT = SpeechSegment(7, 100, 2100, np.zeros(32000, dtype=np.float32))


def test_joins_text_and_keeps_timing():
    fake = FakeModel(part(" هات ", -0.1), part(" الـ clamp", -0.1))
    t = WhisperAsr(model=fake, terms="clamp").transcribe(SEGMENT)
    assert t.text == "هات الـ clamp"
    assert (t.segment_id, t.start_ms, t.end_ms) == (7, 100, 2100)
    assert t.confidence == 0.905 and not t.uncertain
    assert fake.options["no_repeat_ngram_size"] == 3
    assert fake.options["hotwords"] == "clamp" and fake.options["language"] == "ar"


def test_nothing_recognised():
    t = WhisperAsr(model=FakeModel()).transcribe(SEGMENT)
    assert t.text == "" and t.confidence == 0.0 and t.uncertain


def test_low_confidence_is_marked():
    assert WhisperAsr(model=FakeModel(part("x", -0.8))).transcribe(SEGMENT).uncertain


def test_only_arabic_or_english_is_chosen():
    other = FakeModel(part("x", -0.1), languages=[("fr", 0.6), ("en", 0.3), ("ar", 0.1)])
    assert WhisperAsr(model=other).transcribe(SEGMENT).language == "en"
    assert other.options["language"] == "en"
    arabic = FakeModel(part("x", -0.1), languages=[("fa", 0.7), ("ar", 0.2), ("en", 0.1)])
    assert WhisperAsr(model=arabic).transcribe(SEGMENT).language == "ar"


def test_load_terms(tmp_path):
    f = tmp_path / "terms.txt"
    f.write_text("# comment\nclamp\n\n suture \n", encoding="utf-8-sig")
    assert load_terms(f) == "clamp, suture"
