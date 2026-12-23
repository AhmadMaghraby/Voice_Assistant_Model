"""Wrapper logic with a fake model, so no weights are downloaded."""
import logging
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
    assert fake.options["hotwords"] == "clamp" and fake.options["language"] == "ar"
    assert fake.options["multilingual"] is False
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
    assert other.options["language"] == "en" and other.options["multilingual"] is False
    arabic = FakeModel(part("x", -0.1), languages=[("fa", 0.7), ("ar", 0.2), ("en", 0.1)])
    assert WhisperAsr(model=arabic).transcribe(SEGMENT).language == "ar"
    assert arabic.options["language"] == "ar" and arabic.options["multilingual"] is False


@pytest.mark.parametrize("languages", [
    [(code, 0.9), ("en", 0.02), ("ar", 0.01)] for code in ("he", "kk", "de", "is", "fa", "ur")
] + [[("he", 1.0)], []])
def test_a_third_language_never_reaches_transcribe(languages):
    fake = FakeModel(part("x", -0.1))
    fake.detect_language = lambda audio: ("he", 1.0, languages)
    transcript = WhisperAsr(model=fake).transcribe(SEGMENT)
    assert fake.options["language"] in ("ar", "en") and fake.options["multilingual"] is False
    assert transcript.language == fake.options["language"]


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


class StopDecoding(Exception):
    pass


@pytest.mark.parametrize("seconds", [2, 12, 29.99, 35])
def test_language_detection_and_transcription_share_one_encoder_pass(monkeypatch, seconds):
    """The real faster-whisper code around a fake network, up to the first decode."""
    from faster_whisper import WhisperModel
    from faster_whisper.feature_extractor import FeatureExtractor
    from model2_asr.one_pass import OnePassWhisper
    passes = []

    def decode(self, encoder_output, *args):
        assert encoder_output == 1
        raise StopDecoding

    monkeypatch.setattr(WhisperModel, "encode", lambda self, features: passes.append(1) or len(passes))
    monkeypatch.setattr(WhisperModel, "generate_with_fallback", decode)
    monkeypatch.setattr(WhisperModel, "get_prompt", lambda *args, **options: [])
    monkeypatch.setattr("faster_whisper.transcribe.Tokenizer", lambda *args, **options: SimpleNamespace(
        sot_sequence=[], encode=lambda text: [], non_speech_tokens=(), transcribe=0, translate=0, sot=0,
        sot_prev=0, sot_lm=0, no_speech=0))
    model = OnePassWhisper.__new__(OnePassWhisper)  # no weights
    model.logger = logging.getLogger("test")
    model.feature_extractor = FeatureExtractor()
    model.input_stride, model.time_precision, model.max_length = 2, 0.02, 448
    model.num_samples_per_token, model.frames_per_second, model.tokens_per_second = 320, 100, 50
    model.hf_tokenizer = None
    model.model = SimpleNamespace(is_multilingual=True,
                                  detect_language=lambda output: [[("<|he|>", 0.8), ("<|en|>", 0.1)]])
    audio = np.random.default_rng(0).normal(0, 0.1, int(seconds * 16000)).astype(np.float32)
    with pytest.raises(StopDecoding):
        WhisperAsr(model=model).transcribe(SpeechSegment(1, 0, int(seconds * 1000), audio))
    assert len(passes) == 1
