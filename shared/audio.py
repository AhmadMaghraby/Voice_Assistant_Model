"""Audio decoding, validation, conversion, and opt-in lightweight preprocessing."""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import soundfile as sf
import soxr

from .contracts import SAMPLE_RATE


class AudioValidationError(ValueError):
    """Input audio cannot be safely passed to the perception pipeline."""


@dataclass
class PreprocessConfig:
    normalize: bool = False
    target_peak: float = 0.95
    highpass_hz: Optional[float] = None


@dataclass
class AudioData:
    samples: np.ndarray
    sample_rate: int = SAMPLE_RATE
    source: str = "file"
    preprocessing_applied: list = field(default_factory=list)
    clipped: bool = False


def validate_audio(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Return mono float32 audio or raise a useful validation error."""
    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise AudioValidationError("sample rate must be a positive integer")
    value = np.asarray(audio)
    if value.size == 0:
        raise AudioValidationError("audio is empty")
    if value.ndim not in (1, 2):
        raise AudioValidationError("audio must be mono or a frames-by-channels array")
    if value.ndim == 2:
        if value.shape[1] == 0:
            raise AudioValidationError("audio has no channels")
        value = value.astype(np.float32).mean(axis=1)
    value = np.asarray(value, dtype=np.float32)
    if not np.isfinite(value).all():
        raise AudioValidationError("audio contains NaN or infinite samples")
    return np.ascontiguousarray(value)


def convert_audio(audio: np.ndarray, sample_rate: int, target_rate: int = SAMPLE_RATE) -> np.ndarray:
    if not isinstance(target_rate, int) or target_rate <= 0:
        raise AudioValidationError("target sample rate must be a positive integer")
    audio = validate_audio(audio, sample_rate)
    if sample_rate != target_rate:
        audio = soxr.resample(audio, sample_rate, target_rate)
    return validate_audio(audio, target_rate)


def load_audio(path: str, target_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode an audio file and convert it to float32 mono at target_rate."""
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as error:
        raise AudioValidationError(f"could not decode audio file {path!s}: {error}") from error
    return convert_audio(audio, int(sr), target_rate)


def preprocess_audio(audio: np.ndarray, config: Optional[PreprocessConfig] = None,
                     sample_rate: int = SAMPLE_RATE, source: str = "file") -> AudioData:
    """Preserve input values by default; normalization/filtering are explicit opt-ins."""
    cfg = config or PreprocessConfig()
    data = validate_audio(audio, sample_rate)
    clipped = bool(np.mean(np.abs(data) >= 0.999) > 0.001)
    applied = []
    if cfg.normalize and not 0 < cfg.target_peak <= 1:
        raise ValueError("target_peak must be greater than 0 and at most 1")
    if cfg.highpass_hz is not None:
        if not 0 < cfg.highpass_hz < sample_rate / 2:
            raise ValueError("highpass_hz must be between 0 and Nyquist")
        from scipy.signal import butter, sosfiltfilt
        data = sosfiltfilt(butter(2, cfg.highpass_hz, "highpass", fs=sample_rate, output="sos"), data).astype(np.float32)
        applied.append(f"highpass:{cfg.highpass_hz:g}Hz")
    if cfg.normalize:
        peak = float(np.max(np.abs(data)))
        if peak > 1e-8:
            data = (data * (cfg.target_peak / peak)).astype(np.float32)
            applied.append(f"peak_normalization:{cfg.target_peak:g}")
    return AudioData(validate_audio(data, sample_rate), sample_rate, source, applied, clipped)
