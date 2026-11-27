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


# Transcript, IntentResult and Reply are added once their design is reviewed.
