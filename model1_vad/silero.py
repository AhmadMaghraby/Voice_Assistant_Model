"""Silero VAD wrapper. Weights ship with the silero-vad package."""
import numpy as np
import torch
from silero_vad import load_silero_vad

from shared.contracts import SAMPLE_RATE


class SileroVad:
    def __init__(self):
        self.model = load_silero_vad()
        self.reset()

    def reset(self) -> None:
        self.model.reset_states()

    def prob(self, chunk: np.ndarray) -> float:
        """Speech probability of one 512-sample chunk."""
        with torch.no_grad():
            return self.model(torch.from_numpy(chunk), SAMPLE_RATE).item()
