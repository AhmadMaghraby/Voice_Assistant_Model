import json
from dataclasses import asdict

import numpy as np

from shared.audio import AudioData
from shared.contracts import SAMPLE_RATE, Transcript
from shared.pipeline import PerceptionPipeline


class FakeVad:
    def prob(self, chunk):
        return float(chunk[0])

    def reset(self):
        pass


class FakeAsr:
    def transcribe(self, segment):
        return Transcript(
            segment_id=segment.id,
            text="clamp",
            confidence=0.8,
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            uncertain=False,
            language="en",
            raw_text="clamp",
            segments=[{"start_ms": segment.start_ms, "end_ms": segment.end_ms,
                       "text": "clamp", "words": []}],
        )


def recording(speech_chunks=40, silence_chunks=30):
    chunk_size = 512
    speech = np.ones(speech_chunks * chunk_size, dtype=np.float32)
    silence = np.zeros(silence_chunks * chunk_size, dtype=np.float32)
    return np.concatenate([np.zeros(20 * chunk_size, dtype=np.float32), speech, silence])


def test_pipeline_emits_structured_events_and_keeps_session_offsets():
    emitted = []
    pipeline = PerceptionPipeline(FakeVad(), FakeAsr(), session_id="session-a",
                                  event_callback=emitted.append)
    events = pipeline.process_audio(recording(), source="microphone", timestamp_offset_ms=5000)
    assert len(events) == 1 and emitted == events
    event = events[0]
    assert event.modality == "audio"
    assert event.source == "microphone"
    assert event.sample_rate == SAMPLE_RATE
    assert event.session_id == "session-a"
    assert event.timestamp_start >= 5.0
    assert event.timestamp_end > event.timestamp_start
    assert event.raw_transcript == event.normalized_transcript == "clamp"
    assert event.segments[0]["start_ms"] == round(event.timestamp_start * 1000)
    json.dumps(asdict(event), ensure_ascii=False)


def test_pipeline_returns_no_events_for_silence():
    pipeline = PerceptionPipeline(FakeVad(), FakeAsr())
    silence = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    assert pipeline.process_audio(silence) == []


def test_consecutive_recordings_keep_pipeline_session_id():
    pipeline = PerceptionPipeline(FakeVad(), FakeAsr(), session_id="stable")
    first = pipeline.process_audio(recording(), timestamp_offset_ms=0)
    second = pipeline.process_audio(recording())
    assert first[0].session_id == second[0].session_id == "stable"
    assert second[0].timestamp_start >= first[0].timestamp_end


def test_microphone_capture_flows_through_the_pipeline(monkeypatch):
    import shared.microphone as microphone

    monkeypatch.setattr(
        microphone,
        "record_microphone",
        lambda duration_s, sample_rate, device: AudioData(
            recording(), sample_rate, "microphone"
        ),
    )
    pipeline = PerceptionPipeline(FakeVad(), FakeAsr())
    [event] = pipeline.process_microphone(1.0)
    assert event.source == "microphone"
