"""Load any audio file as float32 mono 16kHz."""
import numpy as np
import soundfile as sf
import soxr

from .contracts import SAMPLE_RATE


def load_audio(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = soxr.resample(audio, sr, SAMPLE_RATE)
    return audio.astype(np.float32)
