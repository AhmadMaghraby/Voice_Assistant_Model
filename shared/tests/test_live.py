"""Streaming input, echo guard, microphone stream and the command line."""
import sys

import numpy as np
import pytest
import soundfile as sf

from shared import assistant_pipeline
from shared.assistant_pipeline import AssistantPipeline, text_event
from shared.contracts import AudioGap, SAMPLE_RATE, Transcript
from shared.microphone import CHUNK, EchoGuard, MicrophoneStream
from shared.pipeline import PerceptionPipeline

LOUD, QUIET = np.ones(CHUNK, np.float32) * 0.9, np.zeros(CHUNK, np.float32)
SENTENCE = [LOUD] * 20 + [QUIET] * 30


class FakeVad:
    def prob(self, chunk):
        return float(chunk[0])

    def reset(self):
        pass


class FakeAsr:
    def __init__(self, *texts):
        self.texts, self.segments = list(texts), []

    def transcribe(self, segment):
        self.segments.append(segment)
        text = self.texts.pop(0)
        return Transcript(segment_id=segment.id, text=text, confidence=0.9, start_ms=segment.start_ms,
                          end_ms=segment.end_ms, uncertain=False, language="en", raw_text=text)


class FakeClock:
    now = 0.0

    def __call__(self):
        return self.now


class FakeSpeaker:
    audible = True

    def __init__(self, during=lambda: None):
        self.said, self.during = [], during

    def say(self, text, language):
        self.said.append(text)
        self.during()


# ---- process_stream

def test_stream_gives_one_event_per_sentence_with_running_time():
    asr = FakeAsr("one", "two")
    events = list(PerceptionPipeline(FakeVad(), asr).process_stream(SENTENCE + SENTENCE, lag=lambda: 3.0))
    assert [e.raw_transcript for e in events] == ["one", "two"]
    assert events[1].timestamp_start - events[0].timestamp_start == pytest.approx(1.6, abs=0.3)
    assert events[0].source == "microphone"
    assert 3.7 - 1e-6 <= events[0].processing_metadata["live_delay_s"] < 4.7  # lag + closing silence + ASR


def test_gap_drops_the_unfinished_sentence_and_keeps_the_clock():
    asr, lost = FakeAsr("after"), []
    chunks = [LOUD] * 20 + [AudioGap(SAMPLE_RATE * 10, "assistant speaking")] + SENTENCE
    events = list(PerceptionPipeline(FakeVad(), asr).process_stream(chunks, on_discard=lost.append))
    assert [e.raw_transcript for e in events] == ["after"]  # the halves are not joined
    assert len(asr.segments[0].audio) < 35 * CHUNK
    assert events[0].timestamp_start >= 10
    assert lost == ["assistant speaking"]


def test_gap_in_silence_is_not_reported_unless_audio_was_really_lost():
    lost = []
    pipeline = PerceptionPipeline(FakeVad(), FakeAsr())
    list(pipeline.process_stream([QUIET, AudioGap(512, "assistant speaking"),
                                  AudioGap(512, "too much audio waiting")], on_discard=lost.append))
    assert lost == ["too much audio waiting"]


# ---- echo guard

def test_guard_is_closed_while_speaking_and_for_the_margin():
    clock = FakeClock()
    guard = EchoGuard(margin_s=0.5, clock=clock)
    assert not guard.is_muted()
    with guard.speaking():
        clock.now = 3.0
        assert guard.is_muted()
    clock.now = 3.4
    assert guard.is_muted()
    clock.now = 3.6
    assert not guard.is_muted()


def test_guard_opens_again_after_a_speaker_error():
    clock = FakeClock()
    guard = EchoGuard(0.5, clock)
    with pytest.raises(RuntimeError), guard.speaking():
        raise RuntimeError("voice broke")
    clock.now = 1.0
    assert not guard.is_muted()


class FakeSoundDevice:
    """Keeps the callback so a test can play the role of the sound card."""

    def __init__(self, error=None):
        self.error, self.active, self.closed = error, True, False

    def InputStream(self, callback, **_):
        if self.error:
            raise self.error
        self.callback = callback
        return self

    def start(self):
        pass

    def stop(self):
        self.active = False

    def close(self):
        self.closed = True

    def hear(self, chunk, status=None):
        self.callback(chunk.reshape(-1, 1), len(chunk), None, status)


def collect(microphone, count):
    chunks = microphone.chunks()
    return [next(chunks) for _ in range(count)]


def test_assistant_does_not_hear_its_own_voice():
    clock, card = FakeClock(), FakeSoundDevice()
    guard = EchoGuard(0.5, clock)

    def own_voice():
        for _ in range(40):
            card.hear(LOUD)

    speaker = FakeSpeaker(during=own_voice)
    assistant = AssistantPipeline(speaker=speaker, guard=guard)
    with MicrophoneStream(guard, audio_device=card) as microphone:
        assistant.handle_event(text_event("هات الـ clamp"))
        card.hear(LOUD)  # still inside the margin
        clock.now = 1.0
        card.hear(QUIET)  # the doctor's turn again
        gap, chunk = collect(microphone, 2)
        assert microphone._queue.empty()
    assert speaker.said and gap == AudioGap(41 * CHUNK, "assistant speaking")
    assert chunk[0] == 0
    assert card.closed


def test_printed_replies_do_not_close_the_microphone():
    class Silent(FakeSpeaker):
        audible = False

    states, guard = [], EchoGuard()
    speaker = Silent(during=lambda: states.append(guard.is_muted()))
    AssistantPipeline(speaker=speaker, guard=guard).handle_event(text_event("هات الـ clamp"))
    assert states == [False] and not guard.is_muted()


# ---- microphone stream

def test_full_queue_and_driver_losses_become_gaps():
    card = FakeSoundDevice()
    with MicrophoneStream(EchoGuard(), max_waiting_s=2 * CHUNK / SAMPLE_RATE,
                          audio_device=card) as microphone:
        for _ in range(4):
            card.hear(QUIET)
        collect(microphone, 2)
        card.hear(QUIET)
        assert collect(microphone, 1) == [AudioGap(2 * CHUNK, "too much audio waiting")]
        collect(microphone, 1)
        card.hear(QUIET, status="input overflow")
        assert collect(microphone, 1) == [AudioGap(0, "audio lost by the driver")]


def test_lag_is_the_age_of_the_last_chunk():
    clock, card = FakeClock(), FakeSoundDevice()
    with MicrophoneStream(EchoGuard(clock=clock), audio_device=card, clock=clock) as microphone:
        card.hear(QUIET)
        clock.now = 4.0
        collect(microphone, 1)
        assert microphone.lag() == 4.0


def test_missing_or_unplugged_microphone_is_a_clear_error():
    broken = MicrophoneStream(EchoGuard(), audio_device=FakeSoundDevice(OSError("no device")))
    with pytest.raises(RuntimeError, match="microphone is not available: no device"):
        broken.__enter__()
    card = FakeSoundDevice()
    with MicrophoneStream(EchoGuard(), audio_device=card) as microphone:
        card.active = False
        with pytest.raises(RuntimeError, match="unplugged"):
            next(microphone.chunks())


# ---- command line

@pytest.fixture
def in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def log_lines(folder):
    return next((folder / "outputs/sessions").glob("*.jsonl")).read_text(encoding="utf-8")


def test_text_mode_runs_until_the_session_ends(in_tmp, monkeypatch, capsys):
    typed = iter(["هات الـ clamp", "?Give me the scalpel", "yes", "End surgery", "yes", "never read"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    assert assistant_pipeline.main(["--text"]) == 0
    output = capsys.readouterr().out
    assert "سجلت طلب الـ clamp" in output and "scalpel 1" in output
    assert "still the example list" in output
    assert next(typed) == "never read"
    assert "session_ended" in log_lines(in_tmp) and "session_stopped" not in log_lines(in_tmp)


def test_wav_mode(in_tmp, monkeypatch, capsys):
    sf.write("a.wav", np.concatenate(SENTENCE), SAMPLE_RATE)
    pipeline = PerceptionPipeline(FakeVad(), FakeAsr("Give me the clamp"))
    monkeypatch.setattr(assistant_pipeline, "load_perception", lambda args: pipeline)
    assert assistant_pipeline.main(["--wav", "a.wav"]) == 0
    output = capsys.readouterr().out
    assert "[heard] Give me the clamp" in output and "logged a request for the clamp" in output


def test_live_mode_stops_cleanly_on_ctrl_c(in_tmp, monkeypatch, capsys):
    card = FakeSoundDevice()
    pipeline = PerceptionPipeline(FakeVad(), FakeAsr("Give me the clamp"))
    monkeypatch.setattr(assistant_pipeline, "load_perception", lambda args: pipeline)
    monkeypatch.setitem(sys.modules, "sounddevice", card)

    def chunks(self):
        yield from SENTENCE
        raise KeyboardInterrupt

    monkeypatch.setattr(MicrophoneStream, "chunks", chunks)
    assert assistant_pipeline.main([]) == 0
    output = capsys.readouterr().out
    assert "logged a request for the clamp" in output and "Stopped." in output
    assert card.closed and "session_stopped" in log_lines(in_tmp)


@pytest.mark.parametrize("arguments,message", [
    (["--wav", "missing.wav"], "could not decode audio file"),
    (["--text", "--surgery", "heart"], "no steps for surgery 'heart'"),
    (["--wav", "a.wav", "--model-path", "nowhere"], "not a converted faster-whisper model"),
])
def test_startup_errors_are_clear(in_tmp, monkeypatch, arguments, message):
    sf.write("a.wav", np.concatenate(SENTENCE), SAMPLE_RATE)
    with pytest.raises(SystemExit, match=message):
        assistant_pipeline.main(arguments)


def test_wake_word_is_removed_before_the_intent():
    from module4_assistant import Assistant
    assistant = AssistantPipeline(Assistant(wake_words=["assistant"]))
    assert assistant.handle_event(text_event("Give me the clamp")).reply.text == ""
    assistant.handle_event(text_event("Assistant end surgery"))
    assert assistant.handle_event(text_event("assistant yes")).reply.text.startswith("Session ended")
