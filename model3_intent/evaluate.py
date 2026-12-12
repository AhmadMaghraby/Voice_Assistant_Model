"""Accuracy of Model 3 on examples.txt.

An example is right only when intent, tool and negation all match.
Sentences from finetuning/test_prompts.txt that are not in the development
sets are reported separately as held-out.

    python -m model3_intent.evaluate
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

from .classifier import classify_text
from .normalize import normalize_text

HERE = Path(__file__).parent
ROOT = HERE.parent
EXAMPLES_FILE = HERE / "examples.txt"
DEV_FILES = [ROOT / "finetuning" / "prompts.txt", ROOT / "model2_asr" / "commands.txt"]
HELD_OUT_FILE = ROOT / "finetuning" / "test_prompts.txt"


def load_examples(path: Path = EXAMPLES_FILE) -> list:
    """[(text, intent, tool or None, negated)]"""
    examples = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 4 or parts[3] not in ("yes", "no"):
            raise ValueError(f"{path.name}:{number}: expected 'text | intent | tool | yes/no'")
        text, intent, tool, negated = parts
        examples.append((text, intent, None if tool == "-" else tool, negated == "yes"))
    return examples


def prompt_texts(path: Path) -> set:
    """Normalized sentences of a 'number | type | text' file."""
    if not path.exists():
        return set()
    texts = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip() and not line.startswith("#") and line.count("|") >= 2:
            texts.add(normalize_text(line.split("|", 2)[2]))
    return texts


def evaluate(examples: list) -> dict:
    per_intent = defaultdict(lambda: [0, 0])
    mistakes, confirmations = [], 0
    for text, intent, tool, negated in examples:
        result = classify_text(text)
        ok = (result.intent, result.tool, result.negated) == (intent, tool, negated)
        per_intent[intent][0] += ok
        per_intent[intent][1] += 1
        confirmations += result.needs_confirmation
        if not ok:
            mistakes.append((text, (intent, tool, negated), result))
    right = sum(r for r, _ in per_intent.values())
    return {"right": right, "total": len(examples), "per_intent": dict(per_intent),
            "mistakes": mistakes, "confirmations": confirmations}


def report(name: str, scores: dict) -> None:
    total = scores["total"]
    print(f"\n== {name}: {scores['right']}/{total}"
          + (f" ({100 * scores['right'] / total:.1f}%)" if total else ""))
    print(f"   asked for confirmation: {scores['confirmations']}/{total}")
    for intent, (right, count) in sorted(scores["per_intent"].items()):
        print(f"   {intent:18} {right}/{count}")
    for text, (intent, tool, negated), result in scores["mistakes"]:
        print(f"   MISTAKE: {text}")
        print(f"      expected {intent} / {tool or '-'} / negated={negated}")
        print(f"      got      {result.intent} / {result.tool or '-'} / negated={result.negated}"
              f"  [{result.matched_rule or 'no rule'}] {result.reasons}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--examples", type=Path, default=EXAMPLES_FILE)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    examples = load_examples(args.examples)
    dev_texts = set().union(*(prompt_texts(p) for p in DEV_FILES))
    held_texts = prompt_texts(HELD_OUT_FILE) - dev_texts
    held = [e for e in examples if normalize_text(e[0]) in held_texts]
    dev = [e for e in examples if normalize_text(e[0]) not in held_texts]
    missing = held_texts - {normalize_text(e[0]) for e in examples}

    report("development (prompts.txt, commands.txt, extra cases)", evaluate(dev))
    report("held-out (test_prompts.txt)", evaluate(held))
    if missing:
        print(f"\n{len(missing)} held-out sentences have no label in examples.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
