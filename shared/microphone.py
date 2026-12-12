"""Optional microphone capture; kept independent of decoding and ASR."""
import numpy as np

from .audio import AudioData, validate_audio
from .contracts import SAMPLE_RATE


def record_microphone(duration_s: float, sample_rate: int = SAMPLE_RATE,
                      device=None) -> AudioData:
    """Capture one recording. Import sounddevice only when this function is used."""
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    try:
        import sounddevice as sd
        samples = sd.rec(round(duration_s * sample_rate), samplerate=sample_rate,
                         channels=1, dtype="float32", device=device)
        sd.wait()
    except Exception as error:
        raise RuntimeError(f"microphone capture failed: {error}") from error
    return AudioData(validate_audio(np.asarray(samples).reshape(-1), sample_rate),
                     sample_rate, "microphone")
