"""faster-whisper that encodes each audio window once.

In auto mode faster-whisper encodes the first window to detect the language, then encodes the
same window again to transcribe it. The encoder is almost all of the time on a CPU, so this
keeps its last output. The text does not change.
"""
import numpy as np
from faster_whisper import WhisperModel


class OnePassWhisper(WhisperModel):
    _last_features = None
    _last_output = None

    def detect_language(self, audio=None, features=None, **options):
        if features is not None:
            features = features[..., :-1]  # transcribe() leaves this frame out: same window, one pass
        return super().detect_language(audio, features, **options)

    def encode(self, features):
        if self._last_features is None or not np.array_equal(features, self._last_features):
            self._last_output = super().encode(features)
            self._last_features = features.copy()
        return self._last_output
