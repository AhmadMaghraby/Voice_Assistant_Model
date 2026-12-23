"""PerceptionEvent -> Model 3 (intent) -> Module 4 (reply) -> speaker, and the live loop.

    python -m shared.assistant_pipeline                 # microphone, Ctrl+C to stop
    python -m shared.assistant_pipeline --text          # typed sentences, no models needed
    python -m shared.assistant_pipeline --wav FILE      # a recording instead of the microphone
"""
import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional
from uuid import uuid4

from model3_intent import classify
from module4_assistant import (Assistant, SessionLog, SessionState, create_speaker, is_placeholder,
                               load_steps, new_log_path, steps_file)
from shared.contracts import IntentResult, PerceptionEvent, Reply
from shared.microphone import EchoGuard


@dataclass
class AssistantTurn:
    event: PerceptionEvent
    intent: IntentResult
    reply: Reply


class AssistantPipeline:
    """Connects the parts. Use one of: handle_event, attach() or process_audio."""

    def __init__(self, assistant: Optional[Assistant] = None,
                 classify_fn: Optional[Callable] = None,
                 turn_callback: Optional[Callable[[AssistantTurn], None]] = None,
                 speaker=None, guard: Optional[EchoGuard] = None):
        self.assistant = assistant or Assistant()
        self.classify = classify_fn or classify
        self.turn_callback = turn_callback
        self.speaker = speaker  # None: the caller shows the reply
        self.guard = guard or EchoGuard()

    def handle_event(self, event: PerceptionEvent) -> AssistantTurn:
        intent = self.classify(self.assistant.without_name(event))
        turn = AssistantTurn(event, intent, self.assistant.handle(intent, event))
        if self.turn_callback is not None:
            self.turn_callback(turn)
        if self.speaker is not None and turn.reply.text:
            self._say(turn.reply)
        return turn

    def _say(self, reply: Reply) -> None:
        if not self.speaker.audible:
            self.speaker.say(reply.text, reply.language)
            return
        with self.guard.speaking():
            self.speaker.say(reply.text, reply.language)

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

    def run(self, events) -> None:
        """Handle events one by one until they end or the doctor ends the session."""
        for event in events:
            self.handle_event(event)
            if self.assistant.state.ended:
                return


def text_event(text: str, uncertain: bool = False) -> PerceptionEvent:
    """A typed sentence as if the ASR had heard it."""
    language = "ar" if re.search("[\u0600-\u06ff]", text) else "en"
    return PerceptionEvent(
        event_id=uuid4().hex, modality="text", source="keyboard", sample_rate=0,
        timestamp_start=0.0, timestamp_end=0.0, detected_language=language,
        language_probability=None, raw_transcript=text, normalized_transcript=text,
        segments=[], terminology_matches=[], preprocessing_applied=[], uncertain=uncertain,
        uncertainty_reasons=["typed as uncertain"] if uncertain else [], session_id="typed",
    )


# ---------------- command line

def typed_events():
    """One event per typed line; an empty line ends. "?" first marks it uncertain."""
    print("Type a sentence (empty line to quit). Start with ? for an uncertain sentence.")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            return
        if not line.strip("? "):
            return
        yield text_event(line.lstrip("? "), uncertain=line.startswith("?"))


def show_heard(turn: AssistantTurn) -> None:
    mark = " [uncertain]" if turn.event.uncertain else ""
    print(f"[heard] {turn.event.normalized_transcript or '(nothing)'}{mark}", flush=True)


def load_perception(args):
    """Silero VAD + Whisper. Imported here so --text works without them."""
    from model1_vad.silero import SileroVad
    from model2_asr import AsrConfig, WhisperAsr
    from shared.pipeline import PerceptionPipeline

    config = AsrConfig(model=args.model or AsrConfig.model, model_path=args.model_path,
                       language=args.language, beam_size=args.beam)
    print(f"Loading the speech models ({config.model_path or config.model}); "
          "a model that is not on this computer is downloaded first...", flush=True)
    asr = WhisperAsr(config)  # first: a wrong --model-path fails at once
    return PerceptionPipeline(SileroVad(), asr)


def listen(assistant: AssistantPipeline, perception, device) -> None:
    from shared.microphone import MicrophoneStream

    def lost(reason):
        print(f"[not heard] {reason}: the sentence was cut, please say it again", flush=True)

    with MicrophoneStream(assistant.guard, device) as microphone:
        print("Listening. Ctrl+C to stop.", flush=True)
        assistant.run(perception.process_stream(microphone.chunks(), on_discard=lost,
                                                lag=microphone.lag))


def build_parser(description: str, typing: bool = True) -> argparse.ArgumentParser:
    """Input and speech model options, shared with intent_pipeline and transcribe."""
    parser = argparse.ArgumentParser(description=description)
    mode = parser.add_mutually_exclusive_group()
    if typing:
        mode.add_argument("--text", action="store_true", help="type sentences, no microphone or models")
    mode.add_argument("--wav", type=Path, help="use this recording instead of the microphone")
    parser.add_argument("--model", help="faster-whisper model name (default: the AsrConfig one)")
    parser.add_argument("--model-path", help="folder of a converted fine-tuned model")
    parser.add_argument("--language", choices=("auto", "ar", "en"), default="auto")
    parser.add_argument("--beam", type=int, default=5)
    parser.add_argument("--device", type=lambda v: int(v) if v.isdigit() else v,
                        help="microphone index or name (default: the system one)")
    return parser


def parse_args(argv=None):
    parser = build_parser("Surgery voice assistant")
    parser.add_argument("--speaker", choices=("print", "tts"), default="print")
    parser.add_argument("--surgery", help="use module4_assistant/steps_<surgery>.txt")
    return parser.parse_args(argv)


def use_utf8() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def main(argv=None) -> int:
    args = parse_args(argv)
    use_utf8()
    try:
        steps_path = steps_file(args.surgery)
        steps = load_steps(steps_path)
    except ValueError as error:
        raise SystemExit(f"steps file: {error}")
    if is_placeholder(steps_path):
        print(f"WARNING: {steps_path.name} is still the example list, not real surgery steps")

    log = SessionLog(new_log_path())
    state = SessionState(steps=steps, on_record=log)
    assistant = AssistantPipeline(Assistant(state), speaker=create_speaker(args.speaker),
                                  turn_callback=None if args.text else show_heard)
    try:
        if args.text:
            assistant.run(typed_events())
        else:
            from shared.audio import load_audio
            audio = load_audio(str(args.wav)) if args.wav else None  # a bad file fails early
            perception = load_perception(args)
            if args.wav:
                assistant.run(perception.process_audio(audio, source=args.wav.name))
            else:
                listen(assistant, perception, args.device)
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception as error:
        state.record("stopped_by_error", error=str(error))
        raise SystemExit(f"ERROR: {error}") from error
    if not state.ended:
        state.record("session_stopped", summary=state.summary())
    print(f"Session log: {log.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
