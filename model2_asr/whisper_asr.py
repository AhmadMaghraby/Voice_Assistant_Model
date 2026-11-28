"""SpeechSegment -> Transcript using faster-whisper."""
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from shared.contracts import SpeechSegment, Transcript

from .aliases import apply_aliases, load_aliases

TERMS_FILE = Path(__file__).with_name("terms.txt")


@dataclass
class AsrConfig:
    model: str = "large-v3-turbo"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = "auto"  # "auto" picks ar or en per sentence; or force "ar" / "en"
    beam_size: int = 5
    min_confidence: float = 0.6  # below this the transcript is marked uncertain
    repetition_penalty: float = 1.1
    no_repeat_ngram_size: int = 3  # counted in tokens, not words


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
            from faster_whisper import WhisperModel
            model = WhisperModel(self.cfg.model, device=self.cfg.device,
                                 compute_type=self.cfg.compute_type)
        self.model = model

    def pick_language(self, audio) -> str:
        """Only Arabic and English are allowed. Ties and missing scores mean Arabic."""
        if self.cfg.language != "auto":
            return self.cfg.language
        probs = dict(self.model.detect_language(audio)[2])
        return "en" if probs.get("en", 0.0) > probs.get("ar", 0.0) else "ar"

    def transcribe(self, segment: SpeechSegment) -> Transcript:
        language = self.pick_language(segment.audio)
        parts, _ = self.model.transcribe(
            segment.audio,
            language=language,
            task="transcribe",
            beam_size=self.cfg.beam_size,
            hotwords=self.terms or None,
            repetition_penalty=self.cfg.repetition_penalty,
            no_repeat_ngram_size=self.cfg.no_repeat_ngram_size,
            condition_on_previous_text=False,
            vad_filter=False,  # Model 1 already did this
        )
        parts = list(parts)
        text = " ".join(p.text.strip() for p in parts).strip()
        confidence = 0.0
        if text:
            weights = [max(p.end - p.start, 0.01) for p in parts]
            logprob = sum(p.avg_logprob * w for p, w in zip(parts, weights)) / sum(weights)
            confidence = min(1.0, math.exp(logprob))
        confidence = round(confidence, 3)
        return Transcript(segment.id, apply_aliases(text, self.aliases), confidence, segment.start_ms, segment.end_ms,
                          uncertain=confidence < self.cfg.min_confidence,
                          language=language, raw_text=text)
