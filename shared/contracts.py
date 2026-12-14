"""Data passed between the modules."""
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

SAMPLE_RATE = 16000


@dataclass
class SpeechSegment:
    """Output of Model 1 (VAD)."""
    id: int
    start_ms: int
    end_ms: int
    audio: np.ndarray  # float32, mono, 16kHz
    source: str = "file"


@dataclass
class AudioGap:
    """Live audio that was not listened to. Sentences are never joined across it."""
    samples: int
    reason: str  # "assistant speaking", "too much audio waiting", "audio lost by the driver"


@dataclass
class Transcript:
    """Output of Model 2 (ASR)."""
    segment_id: int
    text: str
    confidence: Optional[float]  # deprecated log-probability proxy; never calibrated accuracy
    start_ms: int
    end_ms: int
    uncertain: bool  # True: ask the user to confirm, do not act on it
    language: str  # "ar" (Egyptian, MSA, mixed) or "en"
    raw_text: str  # as Whisper wrote it, before term aliases
    normalized_text: str = ""
    language_probability: Optional[float] = None
    segments: list = field(default_factory=list)
    terminology_matches: list = field(default_factory=list)
    uncertainty_reasons: list = field(default_factory=list)
    modality: str = "audio"
    source: str = "file"
    sample_rate: int = SAMPLE_RATE
    preprocessing_applied: list = field(default_factory=list)
    processing_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.normalized_text:
            self.normalized_text = self.text


@dataclass
class PerceptionEvent:
    """Integration boundary. Times are offsets from the input recording, not wall clock."""
    event_id: str
    modality: str
    source: str
    sample_rate: int
    timestamp_start: float
    timestamp_end: float
    detected_language: Optional[str]
    language_probability: Optional[float]
    raw_transcript: str
    normalized_transcript: str
    segments: list
    terminology_matches: list
    preprocessing_applied: list
    uncertain: bool
    uncertainty_reasons: list
    processing_metadata: dict[str, Any] = field(default_factory=dict)
    session_id: Optional[str] = None


@dataclass
class IntentResult:
    """Output of Model 3 (intent). Understanding only; nothing is executed here."""
    intent: str  # e.g. "request_tool"; "other" when nothing matched
    tool: Optional[str]  # canonical tool name from model3_intent/tools.txt
    step: Optional[str]  # step text mentioned in the sentence, if any
    negated: bool  # True: never execute
    confidence: float  # rule-based: 1.0 exact match, lower for partial
    needs_confirmation: bool
    reasons: list = field(default_factory=list)
    matched_rule: Optional[str] = None
    text: str = ""  # normalized text the result was computed from
    source_event_id: Optional[str] = None
    params: dict = field(default_factory=dict)  # rule extras, e.g. {"power": "on"}, {"vital": ...}


@dataclass
class Action:
    """One thing Module 4 did, or would do, for a reply."""
    type: str
    params: dict = field(default_factory=dict)
    scope: str = "internal"  # "internal" | "external"
    status: str = "done"  # "done" | "not_connected" | "pending_confirmation" | "skipped"


@dataclass
class Reply:
    """Output of Module 4. Empty text means stay silent."""
    text: str
    language: str  # "ar" or "en"
    actions: list = field(default_factory=list)
    needs_confirmation: bool = False
