"""faster-whisper that encodes each audio window once.

detect_language() and then transcribe() on the same audio encode the same first window twice.
The encoder is almost all of the time on a CPU, so this keeps its last output.
The text does not change.
"""
import numpy as np
from faster_whisper import WhisperModel


class OnePassWhisper(WhisperModel):
    _last_features = None
    _last_output = None

    def detect_language(self, audio=None, features=None, **options):
        if features is None:
            features = self.feature_extractor(audio)
        # transcribe() leaves the last frame out: same window, one pass
        return super().detect_language(features=features[..., :-1], **options)

    def encode(self, features):
        if self._last_features is None or not np.array_equal(features, self._last_features):
            self._last_output = super().encode(features)
            self._last_features = features.copy()
        return self._last_output
