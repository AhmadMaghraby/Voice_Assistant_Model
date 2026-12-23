"""VAD -> ASR -> intent only: one JSON object per sentence, for the team's brain.

    python -m shared.intent_pipeline --wav FILE
    python -m shared.intent_pipeline --text      # typed sentences, no speech models
    python -m shared.intent_pipeline             # microphone, Ctrl+C to stop

Nothing is executed and nothing is said. Only JSON lines go to stdout; messages go to stderr.
"""
import json
import sys
from contextlib import redirect_stdout

from model3_intent import classify
from shared.assistant_pipeline import (build_parser, listen, load_perception, text_event,
                                       use_utf8)
from shared.contracts import IntentResult, PerceptionEvent
from shared.microphone import EchoGuard

NO_ACTION = {"other", "unclear"}


def to_dict(event: PerceptionEvent, intent: IntentResult) -> dict:
    return {
        "event_id": event.event_id,
        "start_s": round(event.timestamp_start, 3),
        "end_s": round(event.timestamp_end, 3),
        "text": event.normalized_transcript,
        "raw_text": event.raw_transcript,
        "language": event.detected_language,
        "uncertain": event.uncertain,
        "intent": intent.intent,
        "tool": intent.tool,
        "step": intent.step,
        "params": intent.params,
        "negated": intent.negated,
        "needs_confirmation": intent.needs_confirmation,
        # the only case where a command may run without asking the doctor first
        "safe_to_act": not (intent.needs_confirmation or intent.negated or event.uncertain
                            or intent.intent in NO_ACTION),
        "confidence": intent.confidence,
        "reasons": intent.reasons,
    }


class IntentPrinter:
    """Prints every event; has the guard and run() that listen() expects."""

    def __init__(self, output=None):
        self.output = output or sys.stdout
        self.guard = EchoGuard()

    def run(self, events) -> None:
        for event in events:
            print(json.dumps(to_dict(event, classify(event)), ensure_ascii=False),
                  file=self.output, flush=True)


def typed_events():
    """One event per line of stdin, until it ends."""
    for line in sys.stdin:
        if line.strip():
            yield text_event(line.strip())


def main(argv=None) -> int:
    args = build_parser("Speech to intent, as JSON lines").parse_args(argv)
    use_utf8()
    printer = IntentPrinter()
    try:
        with redirect_stdout(sys.stderr):
            if args.text:
                printer.run(typed_events())
            elif args.wav:
                from shared.audio import load_audio
                audio = load_audio(str(args.wav))  # a bad file fails before the models load
                printer.run(load_perception(args).process_audio(audio, source=args.wav.name))
            else:
                listen(printer, load_perception(args), args.device)
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
    except Exception as error:
        raise SystemExit(f"ERROR: {error}") from error
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
