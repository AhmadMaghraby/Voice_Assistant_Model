"""PerceptionEvent -> Model 3 (intent) -> Module 4 (reply), on top of PerceptionPipeline.

PerceptionPipeline itself is not changed: either pass handle_event as its
event_callback, attach() to an existing pipeline, or call process_audio here.
"""
from dataclasses import dataclass
from typing import Callable, Optional

from shared.contracts import IntentResult, PerceptionEvent, Reply


@dataclass
class AssistantTurn:
    event: PerceptionEvent
    intent: IntentResult
    reply: Reply


class AssistantPipeline:
    def __init__(self, assistant=None, classify_fn: Optional[Callable] = None,
                 turn_callback: Optional[Callable[[AssistantTurn], None]] = None):
        from model3_intent import classify
        from module4_assistant import Assistant

        self.assistant = assistant or Assistant()
        self.classify = classify_fn or classify
        self.turn_callback = turn_callback

    def handle_event(self, event: PerceptionEvent) -> AssistantTurn:
        intent = self.classify(event)
        turn = AssistantTurn(event, intent, self.assistant.handle(intent, event))
        if self.turn_callback is not None:
            self.turn_callback(turn)
        return turn

    def attach(self, pipeline) -> None:
        """Handle every event the pipeline emits, keeping its own callback."""
        previous = pipeline.event_callback

        def callback(event):
            if previous is not None:
                previous(event)
            self.handle_event(event)

        pipeline.event_callback = callback

    def process_audio(self, pipeline, audio, **kwargs) -> list:
        """Run one buffer through the pipeline and return an AssistantTurn per event."""
        return [self.handle_event(event) for event in pipeline.process_audio(audio, **kwargs)]
