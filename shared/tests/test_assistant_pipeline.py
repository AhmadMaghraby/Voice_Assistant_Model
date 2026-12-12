import numpy as np

from shared.assistant_pipeline import AssistantPipeline
from shared.contracts import SAMPLE_RATE, Transcript
from shared.pipeline import PerceptionPipeline


class FakeVad:
    def prob(self, chunk):
        return float(chunk[0])

    def reset(self):
        pass


class FakeAsr:
    def __init__(self, text, language="ar", uncertain=False):
        self.text, self.language, self.uncertain = text, language, uncertain

    def transcribe(self, segment):
        return Transcript(segment_id=segment.id, text=self.text, confidence=0.8,
                          start_ms=segment.start_ms, end_ms=segment.end_ms,
                          uncertain=self.uncertain, language=self.language, raw_text=self.text)


def speech():
    audio = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    audio[SAMPLE_RATE // 2:SAMPLE_RATE] = 1.0
    return audio


def test_process_audio_gives_one_turn_per_event():
    pipeline = PerceptionPipeline(FakeVad(), FakeAsr("هات الـ clamp"))
    turns = AssistantPipeline().process_audio(pipeline, speech())
    assert len(turns) == 1
    assert turns[0].intent.intent == "request_tool"
    assert turns[0].intent.source_event_id == turns[0].event.event_id
    assert turns[0].reply.text == "تمام، سجلت طلب الـ clamp."


def test_attach_keeps_the_existing_callback():
    seen, turns = [], []
    pipeline = PerceptionPipeline(FakeVad(), FakeAsr("Turn on the suction", "en"),
                                  event_callback=seen.append)
    AssistantPipeline(turn_callback=turns.append).attach(pipeline)
    events = pipeline.process_audio(speech())
    assert seen == events
    assert turns[0].reply.actions[0].status == "not_connected"


def test_uncertain_transcript_reaches_the_assistant():
    pipeline = PerceptionPipeline(FakeVad(), FakeAsr("هات الـ clamp", uncertain=True))
    turn = AssistantPipeline().process_audio(pipeline, speech())[0]
    assert turn.intent.needs_confirmation and turn.reply.needs_confirmation
