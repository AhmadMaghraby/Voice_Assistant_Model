"""Recording and microphone input through VAD/ASR to structured perception events."""
from dataclasses import replace
from typing import Callable, Optional, Protocol
from uuid import uuid4

import numpy as np

from model1_vad import Segmenter, VadConfig
from shared.audio import AudioData, PreprocessConfig, convert_audio, preprocess_audio
from shared.contracts import PerceptionEvent, SAMPLE_RATE, SpeechSegment, Transcript


class AsrModel(Protocol):
    def transcribe(self, segment: SpeechSegment) -> Transcript: ...


class PerceptionPipeline:
    """Independent audio perception pipeline; emits one event per speech segment."""

    def __init__(self, vad_model, asr: AsrModel, vad_config: Optional[VadConfig] = None,
                 preprocess_config: Optional[PreprocessConfig] = None,
                 session_id: Optional[str] = None,
                 event_callback: Optional[Callable[[PerceptionEvent], None]] = None):
        self.vad_model = vad_model
        self.asr = asr
        self.vad_config = vad_config or VadConfig()
        self.preprocess_config = preprocess_config or PreprocessConfig()
        self.session_id = session_id or uuid4().hex
        self.event_callback = event_callback
        self._next_timestamp_offset_ms = 0

    def process_audio(self, audio, sample_rate: Optional[int] = None,
                      source: Optional[str] = None, timestamp_offset_ms: Optional[int] = None,
                      session_id: Optional[str] = None) -> list[PerceptionEvent]:
        """Process a recording or AudioData and return emitted events.

        By default timestamps continue from the previous buffer in this pipeline
        instance. An explicit offset can synchronize a buffer to an external clock.
        Input is converted to mono 16 kHz before VAD.
        """
        offset_ms = self._next_timestamp_offset_ms if timestamp_offset_ms is None else timestamp_offset_ms
        if offset_ms < 0:
            raise ValueError("timestamp_offset_ms cannot be negative")
        if isinstance(audio, AudioData):
            samples = audio.samples
            input_rate = sample_rate if sample_rate is not None else audio.sample_rate
            input_source = source or audio.source
            inherited_preprocessing = list(audio.preprocessing_applied)
            inherited_clipping = audio.clipped
        else:
            samples = audio
            input_rate = sample_rate if sample_rate is not None else SAMPLE_RATE
            input_source = source or "file"
            inherited_preprocessing = []
            inherited_clipping = False

        converted = convert_audio(np.asarray(samples), input_rate, SAMPLE_RATE)
        self._next_timestamp_offset_ms = offset_ms + round(len(converted) * 1000 / SAMPLE_RATE)
        prepared = preprocess_audio(converted, self.preprocess_config, SAMPLE_RATE, input_source)
        preprocessing = inherited_preprocessing + prepared.preprocessing_applied
        clipped = inherited_clipping or prepared.clipped
        active_session = session_id or self.session_id
        events = []

        segmenter = Segmenter(self.vad_model, self.vad_config)
        for speech in segmenter.segments(prepared.samples):
            speech = replace(
                speech,
                start_ms=speech.start_ms + offset_ms,
                end_ms=speech.end_ms + offset_ms,
                source=input_source,
            )
            transcript = self.asr.transcribe(speech)
            transcript.source = input_source
            transcript.sample_rate = SAMPLE_RATE
            transcript.preprocessing_applied = list(preprocessing)
            transcript.processing_metadata = dict(transcript.processing_metadata)
            transcript.processing_metadata.update({"input_clipped": clipped})

            event = PerceptionEvent(
                event_id=uuid4().hex,
                modality="audio",
                source=input_source,
                sample_rate=SAMPLE_RATE,
                timestamp_start=transcript.start_ms / 1000.0,
                timestamp_end=transcript.end_ms / 1000.0,
                detected_language=transcript.language,
                language_probability=transcript.language_probability,
                raw_transcript=transcript.raw_text,
                normalized_transcript=transcript.normalized_text,
                segments=list(transcript.segments),
                terminology_matches=list(transcript.terminology_matches),
                preprocessing_applied=list(preprocessing),
                uncertain=transcript.uncertain,
                uncertainty_reasons=list(transcript.uncertainty_reasons),
                processing_metadata={
                    **transcript.processing_metadata,
                    "confidence": transcript.confidence,
                },
                session_id=active_session,
            )
            events.append(event)
            if self.event_callback is not None:
                self.event_callback(event)
        return events

    def process_microphone(self, duration_s: float, device=None,
                           timestamp_offset_ms: Optional[int] = None,
                           session_id: Optional[str] = None) -> list[PerceptionEvent]:
        """Capture one mic buffer and run it through the same pipeline."""
        from shared.microphone import record_microphone

        recording = record_microphone(duration_s, SAMPLE_RATE, device)
        return self.process_audio(recording, timestamp_offset_ms=timestamp_offset_ms,
                                  session_id=session_id)


def create_default_pipeline(**kwargs) -> PerceptionPipeline:
    """Load the project's standard Silero VAD and Faster-Whisper models."""
    from model1_vad.silero import SileroVad
    from model2_asr import WhisperAsr

    return PerceptionPipeline(SileroVad(), WhisperAsr(), **kwargs)
