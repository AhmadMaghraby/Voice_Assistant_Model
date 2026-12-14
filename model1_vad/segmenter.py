"""Turn per-chunk speech probabilities into SpeechSegments."""
from collections import deque
from dataclasses import dataclass
from typing import Iterator, Optional, Protocol

import numpy as np

from shared.contracts import SAMPLE_RATE, SpeechSegment

CHUNK = 512  # samples, 32ms at 16kHz
CHUNK_MS = CHUNK * 1000 / SAMPLE_RATE


class VadModel(Protocol):
    def prob(self, chunk: np.ndarray) -> float: ...
    def reset(self) -> None: ...


@dataclass
class VadConfig:
    threshold: float = 0.5
    min_speech_ms: int = 250
    min_silence_ms: int = 700
    pre_roll_ms: int = 300  # padding kept before and after speech
    max_segment_s: float = 25.0


class Segmenter:
    """Streaming: call push() with 512-sample chunks, then flush() at the end."""

    def __init__(self, model: VadModel, config: Optional[VadConfig] = None):
        self.model = model
        self.cfg = config or VadConfig()
        self._pad = round(self.cfg.pre_roll_ms / CHUNK_MS)
        self._min_speech = round(self.cfg.min_speech_ms / CHUNK_MS)
        self._min_silence = round(self.cfg.min_silence_ms / CHUNK_MS)
        self._max = int(self.cfg.max_segment_s * 1000 / CHUNK_MS)
        self.reset()

    def reset(self) -> None:
        self.model.reset()
        self._pre = deque(maxlen=self._pad)
        self._buf = []
        self._index = 0      # chunks seen so far
        self._start = 0      # chunk index of _buf[0]
        self._first = 0      # first voiced position in _buf
        self._last = 0       # last voiced position in _buf
        self._next_id = 0

    @property
    def in_speech(self) -> bool:
        """A sentence has started and is not closed yet."""
        return bool(self._buf)

    def push(self, chunk: np.ndarray) -> Optional[SpeechSegment]:
        if len(chunk) != CHUNK:
            raise ValueError(f"chunk must have {CHUNK} samples, got {len(chunk)}")
        voiced = self.model.prob(chunk) >= self.cfg.threshold
        self._index += 1

        if not self._buf:
            if not voiced:
                self._pre.append(chunk)
                return None
            self._buf = [*self._pre, chunk]
            self._pre.clear()
            self._start = self._index - len(self._buf)
            self._first = self._last = len(self._buf) - 1
        else:
            self._buf.append(chunk)
            if voiced:
                self._last = len(self._buf) - 1

        silence = len(self._buf) - 1 - self._last
        if silence >= self._min_silence or len(self._buf) >= self._max:
            return self._close()
        return None

    def flush(self) -> Optional[SpeechSegment]:
        return self._close() if self._buf else None

    def _close(self) -> Optional[SpeechSegment]:
        buf, self._buf = self._buf, []
        if self._last - self._first + 1 < self._min_speech:
            self._pre.extend(buf)
            return None
        kept = buf[: self._last + 1 + self._pad]
        start_ms = int(self._start * CHUNK_MS)
        segment = SpeechSegment(
            id=self._next_id,
            start_ms=start_ms,
            end_ms=start_ms + int(len(kept) * CHUNK_MS),
            audio=np.concatenate(kept),
        )
        self._next_id += 1
        return segment

    def segments(self, audio: np.ndarray) -> Iterator[SpeechSegment]:
        """Run over a whole recording."""
        self.reset()
        for i in range(0, len(audio), CHUNK):
            chunk = audio[i:i + CHUNK]
            if len(chunk) < CHUNK:
                chunk = np.pad(chunk, (0, CHUNK - len(chunk)))
            segment = self.push(chunk)
            if segment:
                yield segment
        segment = self.flush()
        if segment:
            yield segment
