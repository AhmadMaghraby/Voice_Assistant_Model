"""Data passed between the modules."""
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000


@dataclass
class SpeechSegment:
    """Output of Model 1 (VAD)."""
    id: int
    start_ms: int
    end_ms: int
    audio: np.ndarray  # float32, mono, 16kHz


@dataclass
class Transcript:
    """Output of Model 2 (ASR)."""
    segment_id: int
    text: str
    confidence: float  # 0..1, estimated from Whisper's log probabilities
    start_ms: int
    end_ms: int
    uncertain: bool  # True: ask the user to confirm, do not act on it
    language: str  # "ar" (Egyptian, MSA, mixed) or "en"
    raw_text: str  # as Whisper wrote it, before term aliases


# IntentResult and Reply are added once their design is reviewed.
