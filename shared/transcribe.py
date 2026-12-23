"""Speech to text only: prints what was said and nothing else.

    python -m shared.transcribe --wav FILE
    python -m shared.transcribe             # microphone, Ctrl+C to stop

One line per sentence on stdout; messages go to stderr.
"""
import sys
from contextlib import redirect_stdout

from shared.assistant_pipeline import build_parser, listen, load_perception, use_utf8
from shared.microphone import EchoGuard


class TranscriptPrinter:
    """Prints the text of every event; has the guard and run() that listen() expects."""

    def __init__(self, output=None):
        self.output = output or sys.stdout
        self.guard = EchoGuard()

    def run(self, events) -> None:
        for event in events:
            if event.normalized_transcript:
                print(event.normalized_transcript, file=self.output, flush=True)


def main(argv=None) -> int:
    args = build_parser("Speech to text", typing=False).parse_args(argv)
    use_utf8()
    printer = TranscriptPrinter()
    try:
        with redirect_stdout(sys.stderr):
            if args.wav:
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
