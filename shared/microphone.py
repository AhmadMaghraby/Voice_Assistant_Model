"""Optional microphone capture; kept independent of decoding and ASR."""
import queue
import time
from contextlib import contextmanager
from typing import Callable, Iterator, Optional, Union

import numpy as np

from .audio import AudioData, validate_audio
from .contracts import SAMPLE_RATE, AudioGap

CHUNK = 512  # samples per VAD step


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


class EchoGuard:
    """Closes the microphone while the assistant speaks, and a short margin after.

    Without it the assistant hears its own voice and may answer itself.
    """

    def __init__(self, margin_s: float = 0.5, clock: Callable[[], float] = time.monotonic):
        self.margin_s, self.clock = margin_s, clock
        self._speaking, self._quiet_at = False, float("-inf")

    @contextmanager
    def speaking(self):
        self._speaking = True
        try:
            yield
        finally:
            self._quiet_at = self.clock() + self.margin_s
            self._speaking = False

    def is_muted(self) -> bool:
        return self._speaking or self.clock() < self._quiet_at


class MicrophoneStream:
    """Continuous capture: with MicrophoneStream(guard) as mic: for chunk in mic.chunks(): ...

    The guard is checked when the sound arrives, not when it is processed, so
    speech said while the ASR was busy is kept and only the echo is dropped.
    """

    def __init__(self, guard: EchoGuard, device=None, max_waiting_s: float = 60,
                 audio_device=None, clock: Callable[[], float] = time.monotonic):
        if audio_device is None:
            import sounddevice as audio_device
        self.sd, self.guard, self.device = audio_device, guard, device
        self._max_waiting = int(max_waiting_s * SAMPLE_RATE / CHUNK)
        self.clock = clock
        self._queue = queue.Queue()  # (arrival time, chunk or gap)
        self._arrived = clock()  # of the item given out last
        self._gap: Optional[AudioGap] = None
        self._stream = None

    def __enter__(self) -> "MicrophoneStream":
        try:
            self._stream = self.sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                               blocksize=CHUNK, device=self.device,
                                               callback=self._on_audio)
            self._stream.start()
        except Exception as error:
            raise RuntimeError(f"microphone is not available: {error}") from error
        return self

    def __exit__(self, *_) -> None:
        self._stream.stop()
        self._stream.close()

    def _on_audio(self, data, frames, _time, status) -> None:
        if self.guard.is_muted():
            self._skip(frames, "assistant speaking")
            return
        if self._queue.qsize() >= self._max_waiting:
            self._skip(frames, "too much audio waiting")
            return
        if status:
            self._skip(0, "audio lost by the driver")
        if self._gap:
            self._queue.put((self.clock(), self._gap))
            self._gap = None
        self._queue.put((self.clock(), data[:, 0].copy()))

    def _skip(self, frames: int, reason: str) -> None:
        self._gap = AudioGap((self._gap.samples if self._gap else 0) + frames, reason)

    def chunks(self) -> Iterator[Union[np.ndarray, AudioGap]]:
        while True:
            try:
                self._arrived, item = self._queue.get(timeout=0.5)
            except queue.Empty:
                if not self._stream.active:
                    raise RuntimeError("microphone stopped (was it unplugged?)")
                continue
            yield item

    def lag(self) -> float:
        """Seconds since the last chunk from chunks() was really heard."""
        return self.clock() - self._arrived
