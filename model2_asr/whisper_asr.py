"""SpeechSegment -> Transcript using faster-whisper."""
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from shared.contracts import SpeechSegment, Transcript

from .aliases import apply_aliases, load_aliases

TERMS_FILE = Path(__file__).with_name("terms.txt")
BASE_MODEL = "large-v3-turbo"
EGYPTIAN_MODEL = "egyptian-turbo"  # mohammedaly22/whisper-large-v3-turbo-egyptian-code-switching, int8
LOCAL_MODELS = {EGYPTIAN_MODEL: Path(__file__).parents[1] / "outputs/models/egyptian-turbo-int8"}
MODEL_FILES = ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json")


@dataclass
class AsrConfig:
    model: str = EGYPTIAN_MODEL  # BASE_MODEL switches back to the original Whisper
    model_path: Optional[str] = None  # converted fine-tuned model folder; used instead of model
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = "auto"  # "auto" picks ar or en per sentence; or force "ar" / "en"
    beam_size: int = 5
    min_confidence: float = 0.6  # below this the transcript is marked uncertain
    repetition_penalty: float = 1.1
    no_repeat_ngram_size: int = 3  # counted in tokens, not words
    language_detection_window_s: Optional[int] = None  # auto mode: split into windows this long (None: 30 s)
    max_no_speech_probability: float = 0.6


def missing_files(folder) -> list:
    return [name for name in MODEL_FILES if not (Path(folder) / name).is_file()]


def model_source(config: AsrConfig) -> str:
    """Model name, or the local folder after checking it: a typo must not start a download."""
    if config.model_path is None:
        folder = LOCAL_MODELS.get(config.model)
        if folder is None:
            return config.model
        if missing_files(folder):
            warnings.warn(f"{config.model} is not in {folder}, using {BASE_MODEL} instead "
                          "(see model2_asr/README.md)", stacklevel=2)
            return BASE_MODEL
        return str(folder)
    missing = missing_files(config.model_path)
    if missing:
        raise FileNotFoundError(f"not a converted faster-whisper model: {config.model_path} "
                                f"(missing {', '.join(missing)})")
    return str(config.model_path)


def load_terms(path: Path = TERMS_FILE) -> str:
    """One term per line; empty lines and lines starting with # are skipped."""
    if not path.exists():
        return ""
    lines = (line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines())
    return ", ".join(line for line in lines if line and not line.startswith("#"))


class WhisperAsr:
    def __init__(self, config: Optional[AsrConfig] = None, terms: str = "", model=None,
                 aliases: Optional[dict] = None):  # None: aliases.txt, {}: off
        self.aliases = load_aliases() if aliases is None else aliases
        self.cfg = config or AsrConfig()
        self.terms = terms
        if model is None:
            source = model_source(self.cfg)
            from .one_pass import OnePassWhisper
            model = OnePassWhisper(source, device=self.cfg.device,
                                   compute_type=self.cfg.compute_type)
        self.model = model

    def pick_language(self, audio) -> str:
        """Only Arabic and English are allowed. Ties and missing scores mean Arabic."""
        if self.cfg.language != "auto":
            return self.cfg.language
        return self._detected_language(audio)[0]

    def _detected_language(self, audio):
        detected = self.model.detect_language(audio)
        probs = dict(detected[2])
        language = "en" if probs.get("en", 0.0) > probs.get("ar", 0.0) else "ar"
        return language, float(probs.get(language, 0.0))

    def transcribe(self, segment: SpeechSegment) -> Transcript:
        if self.cfg.language_detection_window_s is not None and self.cfg.language_detection_window_s <= 0:
            raise ValueError("language_detection_window_s must be positive or None")
        if not 0 <= self.cfg.max_no_speech_probability <= 1:
            raise ValueError("max_no_speech_probability must be between 0 and 1")
        auto_language = self.cfg.language == "auto"
        parts, info = self.model.transcribe(
            segment.audio,
            language=None if auto_language else self.cfg.language,
            task="transcribe",
            beam_size=self.cfg.beam_size,
            hotwords=self.terms or None,
            repetition_penalty=self.cfg.repetition_penalty,
            no_repeat_ngram_size=self.cfg.no_repeat_ngram_size,
            condition_on_previous_text=False,
            vad_filter=False,  # Model 1 already did this
            multilingual=auto_language,
            chunk_length=self.cfg.language_detection_window_s if auto_language else None,
            word_timestamps=True,
        )
        parts = list(parts)
        if auto_language and info is not None and getattr(info, "language", None):
            language = info.language
            language_probability = getattr(info, "language_probability", None)
        elif auto_language:
            language, language_probability = self._detected_language(segment.audio)
        else:
            language, language_probability = self.cfg.language, None
        raw_text = " ".join(p.text.strip() for p in parts).strip()
        text = apply_aliases(raw_text, self.aliases)
        confidence = 0.0
        if raw_text:
            weights = [max(p.end - p.start, 0.01) for p in parts]
            logprob = sum(p.avg_logprob * w for p, w in zip(parts, weights)) / sum(weights)
            confidence = min(1.0, math.exp(logprob))
        confidence = round(confidence, 3)
        uncertainty_reasons = []
        if not raw_text:
            uncertainty_reasons.append("empty_transcript")
        elif confidence < self.cfg.min_confidence:
            uncertainty_reasons.append("low_logprobability_proxy")
        no_speech_probabilities = [
            float(part.no_speech_prob) for part in parts
            if getattr(part, "no_speech_prob", None) is not None
        ]
        if no_speech_probabilities and all(
            probability >= self.cfg.max_no_speech_probability
            for probability in no_speech_probabilities
        ):
            uncertainty_reasons.append("high_no_speech_probability")

        timed_parts = []
        for part in parts:
            start_ms = segment.start_ms + int(round(float(part.start) * 1000))
            end_ms = segment.start_ms + int(round(float(part.end) * 1000))
            words = []
            for word in getattr(part, "words", None) or []:
                words.append({
                    "start_ms": segment.start_ms + int(round(float(word.start) * 1000)),
                    "end_ms": segment.start_ms + int(round(float(word.end) * 1000)),
                    "text": word.word,
                    "probability": (float(word.probability)
                                    if getattr(word, "probability", None) is not None else None),
                })
            timed_parts.append({"start_ms": start_ms, "end_ms": end_ms,
                                "text": part.text.strip(), "words": words,
                                "no_speech_probability": (
                                    float(part.no_speech_prob)
                                    if getattr(part, "no_speech_prob", None) is not None else None
                                )})

        terminology_matches = []
        if text != raw_text:
            for spelling, term in self.aliases.items():
                if spelling and apply_aliases(raw_text, {spelling: term}) != raw_text:
                    terminology_matches.append({"source": spelling, "normalized": term})

        return Transcript(
            segment_id=segment.id,
            text=text,
            confidence=confidence,
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            uncertain=bool(uncertainty_reasons),
            language=language,
            raw_text=raw_text,
            normalized_text=text,
            language_probability=language_probability,
            segments=timed_parts,
            terminology_matches=terminology_matches,
            uncertainty_reasons=uncertainty_reasons,
            source=segment.source,
            processing_metadata={
                "confidence_kind": "exp_avg_logprob_proxy",
                "decoding_strategy": "multilingual" if auto_language else "forced_language",
                "language_detection_window_s": self.cfg.language_detection_window_s if auto_language else None,
                "no_speech_probabilities": no_speech_probabilities,
            },
        )
