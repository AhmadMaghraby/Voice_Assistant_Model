"""Manual smoke test: type a sentence, see Model 3's IntentResult and Module 4's Reply.

No microphone, no model download. Not part of the automated tests.

    python test_assistant_text.py                       # interactive, empty line to quit
    python test_assistant_text.py "هات الـ clamp" "ايوه"   # each argument is one turn
Start a line with "?" to mark it uncertain (as if the ASR was unsure).
"""
import sys
from dataclasses import asdict

from shared.assistant_pipeline import AssistantPipeline, text_event


def run_turn(pipeline, line: str) -> None:
    uncertain = line.startswith("?")
    turn = pipeline.handle_event(text_event(line.lstrip("?").strip(), uncertain))
    intent = asdict(turn.intent)
    print("  intent:", {k: intent[k] for k in ("intent", "tool", "step", "negated", "confidence",
                                                "needs_confirmation", "reasons", "params")})
    print("  rule:  ", turn.intent.matched_rule)
    print("  reply: ", repr(turn.reply.text), f"[{turn.reply.language}]",
          "(waiting for yes/no)" if turn.reply.needs_confirmation else "")
    for action in turn.reply.actions:
        print("  action:", asdict(action))


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    pipeline = AssistantPipeline()
    lines = (argv if argv is not None else sys.argv[1:])
    if lines:
        for line in lines:
            print(">", line)
            run_turn(pipeline, line)
        return 0
    print("Type a sentence (empty line to quit). Start with ? for an uncertain sentence.")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line:
            break
        run_turn(pipeline, line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
