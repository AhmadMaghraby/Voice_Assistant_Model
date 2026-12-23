"""Wrapper logic with a fake model, so no weights are downloaded."""
from types import SimpleNamespace

import numpy as np
import pytest

from model2_asr import AsrConfig, WhisperAsr, load_terms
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
    fake.parts[1].start, fake.parts[1].end = 1.0, 2.0
    t = WhisperAsr(model=fake, terms="clamp").transcribe(SEGMENT)
    assert t.text == "هات الـ clamp"
    assert (t.segment_id, t.start_ms, t.end_ms) == (7, 100, 2100)
    assert t.confidence == 0.905 and not t.uncertain
    assert fake.options["no_repeat_ngram_size"] == 3
    assert fake.options["hotwords"] == "clamp" and fake.options["language"] is None
    assert fake.options["multilingual"] is True
    assert fake.options["chunk_length"] is None
    assert fake.options["word_timestamps"] is True
    assert t.language_probability == 0.9
    assert [(p["start_ms"], p["end_ms"]) for p in t.segments] == [(100, 1100), (1100, 2100)]
    assert not t.uncertainty_reasons


def test_alias_metadata_preserves_raw_transcript():
    fake = FakeModel(part("spoken", -0.1))
    t = WhisperAsr(model=fake, aliases={"spoken": "clamp"}).transcribe(SEGMENT)
    assert t.raw_text == "spoken"
    assert t.normalized_text == "clamp"
    assert t.terminology_matches == [{"source": "spoken", "normalized": "clamp"}]


def test_nothing_recognised():
    t = WhisperAsr(model=FakeModel()).transcribe(SEGMENT)
    assert t.text == "" and t.confidence == 0.0 and t.uncertain
    assert t.uncertainty_reasons == ["empty_transcript"]


def test_low_confidence_is_marked():
    assert WhisperAsr(model=FakeModel(part("x", -0.8))).transcribe(SEGMENT).uncertain


def test_high_no_speech_probability_is_reported():
    item = SimpleNamespace(text="You", avg_logprob=-0.8, start=0.0, end=1.0,
                           no_speech_prob=0.95)
    transcript = WhisperAsr(model=FakeModel(item)).transcribe(SEGMENT)
    assert transcript.uncertain
    assert "high_no_speech_probability" in transcript.uncertainty_reasons
    assert transcript.segments[0]["no_speech_probability"] == 0.95


def test_only_arabic_or_english_is_chosen():
    other = FakeModel(part("x", -0.1), languages=[("fr", 0.6), ("en", 0.3), ("ar", 0.1)])
    assert WhisperAsr(model=other).transcribe(SEGMENT).language == "en"
    assert other.options["language"] is None and other.options["multilingual"] is True
    arabic = FakeModel(part("x", -0.1), languages=[("fa", 0.7), ("ar", 0.2), ("en", 0.1)])
    assert WhisperAsr(model=arabic).transcribe(SEGMENT).language == "ar"
    assert arabic.options["language"] is None and arabic.options["multilingual"] is True


def test_load_terms(tmp_path):
    f = tmp_path / "terms.txt"
    f.write_text("# comment\nclamp\n\n suture \n", encoding="utf-8-sig")
    assert load_terms(f) == "clamp, suture"


def test_model_path_points_to_a_converted_folder(tmp_path):
    from model2_asr.whisper_asr import model_source
    assert AsrConfig().model_path is None
    assert model_source(AsrConfig(model="large-v3-turbo")) == "large-v3-turbo"
    for name in ("model.bin", "config.json", "tokenizer.json"):
        (tmp_path / name).touch()
    with pytest.raises(FileNotFoundError, match="missing preprocessor_config.json"):
        model_source(AsrConfig(model_path=str(tmp_path)))
    (tmp_path / "preprocessor_config.json").touch()
    assert model_source(AsrConfig(model_path=str(tmp_path))) == str(tmp_path)


def test_default_model_falls_back_with_a_warning(tmp_path, monkeypatch):
    from model2_asr import whisper_asr
    monkeypatch.setitem(whisper_asr.LOCAL_MODELS, whisper_asr.EGYPTIAN_MODEL, tmp_path)
    with pytest.warns(UserWarning, match="using large-v3-turbo instead"):
        assert whisper_asr.model_source(AsrConfig()) == "large-v3-turbo"
    for name in whisper_asr.MODEL_FILES:
        (tmp_path / name).touch()
    assert whisper_asr.model_source(AsrConfig()) == str(tmp_path)


def test_language_detection_and_transcription_share_one_encoder_pass(monkeypatch):
    from faster_whisper import WhisperModel
    from model2_asr.one_pass import OnePassWhisper
    passes = []
    monkeypatch.setattr(WhisperModel, "encode", lambda self, features: passes.append(features) or len(passes))
    monkeypatch.setattr(WhisperModel, "detect_language",
                        lambda self, audio, features, **options: self.encode(features))
    model = OnePassWhisper.__new__(OnePassWhisper)  # no weights
    features = np.random.default_rng(0).random((4, 11))
    assert model.detect_language(features=features) == model.encode(features[:, :-1]) == 1
    assert model.encode(features[:, 1:]) == 2 and len(passes) == 2
