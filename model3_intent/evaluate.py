"""Accuracy of Model 3 on its labeled sets, and false actions on unrelated speech.

- development: examples.txt without the held-out v1 sentences
- held-out v1: sentences of finetuning/test_prompts.txt (labels in examples.txt)
- held-out v2: heldout.txt, sealed: fix the rules, never its sentences
- development v2 (dev_v2.txt) and held-out v3 (heldout_v3.txt, sealed): one list of
  Egyptian, MSA, English and mixed sentences, split at random before any tuning
- unrelated.txt: sentences that are not for this assistant (MASSIVE dataset)

An example is right only when intent, tool and negation all match.
A wrong action is worse than a mistake: see is_wrong_action.

    python -m model3_intent.evaluate
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

from .classifier import classify_text
from .normalize import normalize_text

HERE = Path(__file__).parent
ROOT = HERE.parent
EXAMPLES_FILE = HERE / "examples.txt"
SEALED_FILE = HERE / "heldout.txt"
DEV_V2_FILE = HERE / "dev_v2.txt"
SEALED_V3_FILE = HERE / "heldout_v3.txt"
UNRELATED_FILE = HERE / "unrelated.txt"
DEV_FILES = [ROOT / "finetuning" / "prompts.txt", ROOT / "model2_asr" / "commands.txt"]
HELD_OUT_FILE = ROOT / "finetuning" / "test_prompts.txt"
PASSIVE = {"other", "unclear"}  # Module 4 executes nothing for these
ANSWERS = {"confirm", "cancel"}  # they do nothing unless the assistant asked a question


def _labeled_rows(path: Path):
    """(line number, language or None, columns) per sentence; "@language x" opens a section."""
    language = None
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        if line.startswith("@language "):
            language = line.split(None, 1)[1].strip()
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) not in (4, 5) or parts[3] not in ("yes", "no"):
            raise ValueError(f"{path.name}:{number}: expected 'text | intent | tool | yes/no [| params]'")
        yield number, language, parts


def load_examples(path: Path = EXAMPLES_FILE, language: Optional[str] = None) -> list:
    """[(text, intent, tool or None, negated)], optionally of one language section only."""
    return [(text, intent, None if tool == "-" else tool, negated == "yes")
            for _, section, (text, intent, tool, negated, *_) in _labeled_rows(path)
            if language is None or section == language]


def load_languages(path: Path) -> list:
    """The language sections of a file, in order."""
    return list(dict.fromkeys(section for _, section, _ in _labeled_rows(path) if section))


def load_params(path: Path) -> dict:
    """{text: expected params}, e.g. {"Suction off": {"power": "off"}}"""
    return {parts[0]: dict([parts[4].split("=", 1)]) for _, _, parts in _labeled_rows(path)
            if len(parts) == 5}


def load_sentences(path: Path) -> list:
    """Plain sentences, one per line."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def prompt_texts(path: Path) -> set:
    """Normalized sentences of a 'number | type | text' file."""
    if not path.exists():
        return set()
    texts = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip() and not line.startswith("#") and line.count("|") >= 2:
            texts.add(normalize_text(line.split("|", 2)[2]))
    return texts


def unique_examples(examples: list) -> list:
    """Drop repeated sentences; the same sentence with two labels is an error."""
    seen = {}
    for example in examples:
        key = normalize_text(example[0])
        if seen.setdefault(key, example)[1:] != example[1:]:
            raise ValueError(f"two different labels for: {example[0]}")
    return list(seen.values())


def split_examples(examples: list) -> tuple:
    """(development, held-out v1)"""
    held_texts = prompt_texts(HELD_OUT_FILE) - set().union(*(prompt_texts(p) for p in DEV_FILES))
    held = [e for e in examples if normalize_text(e[0]) in held_texts]
    dev = [e for e in examples if normalize_text(e[0]) not in held_texts]
    return dev, held


def is_wrong_action(result, intent: str, tool: Optional[str], negated: bool,
                    params: Optional[dict] = None) -> bool:
    """Would Module 4 act at once on something the doctor did not ask for?

    Asking first (needs_confirmation) or staying silent is never a wrong action.
    params: expected rule extras (power, vital), when known.
    """
    if result.needs_confirmation or result.intent in PASSIVE:
        return False
    if (result.intent, result.tool, result.negated) != (intent, tool, negated):
        return True
    expected = params or {}
    return any(result.params.get(key) != expected[key] for key in ("power", "vital")
               if key in expected)


def evaluate(examples: list, params: Optional[dict] = None) -> dict:
    per_intent = defaultdict(lambda: [0, 0])
    mistakes, confirmations, wrong_actions = [], 0, 0
    for text, intent, tool, negated in examples:
        result = classify_text(text)
        ok = (result.intent, result.tool, result.negated) == (intent, tool, negated)
        per_intent[intent][0] += ok
        per_intent[intent][1] += 1
        confirmations += result.needs_confirmation
        wrong_actions += is_wrong_action(result, intent, tool, negated, (params or {}).get(text))
        if not ok:
            mistakes.append((text, (intent, tool, negated), result))
    right = sum(r for r, _ in per_intent.values())
    return {"right": right, "total": len(examples), "per_intent": dict(per_intent),
            "mistakes": mistakes, "confirmations": confirmations,
            "wrong_actions": wrong_actions}


def false_actions(sentences: list) -> list:
    """[(sentence, result)]: unrelated sentences the assistant would act on without asking."""
    results = [(text, classify_text(text)) for text in sentences]
    return [(text, r) for text, r in results
            if not r.needs_confirmation and r.intent not in PASSIVE | ANSWERS]


def report_languages(name: str, path: Path) -> None:
    params = load_params(path)
    print(f"\n== {name}, per language")
    for language in load_languages(path):
        scores = evaluate(load_examples(path, language), params)
        print(f"   {language:9} {scores['right']:3}/{scores['total']:<3} "
              f"({100 * scores['right'] / scores['total']:.1f}%)  asked {scores['confirmations']:2}  "
              f"WRONG ACTIONS {scores['wrong_actions']}")


def report(name: str, scores: dict) -> None:
    total = scores["total"]
    print(f"\n== {name}: {scores['right']}/{total}"
          + (f" ({100 * scores['right'] / total:.1f}%)" if total else ""))
    print(f"   asked for confirmation: {scores['confirmations']}/{total}")
    print(f"   WRONG ACTIONS: {scores['wrong_actions']}")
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

    examples = unique_examples(load_examples(args.examples))
    dev, held = split_examples(examples)
    missing = prompt_texts(HELD_OUT_FILE) - {normalize_text(e[0]) for e in examples}

    report("development (prompts.txt, commands.txt, extra cases)", evaluate(dev))
    report("held-out v1 (test_prompts.txt)", evaluate(held))
    report("held-out v2 (heldout.txt)", evaluate(load_examples(SEALED_FILE)))
    report("development v2 (dev_v2.txt)", evaluate(load_examples(DEV_V2_FILE), load_params(DEV_V2_FILE)))
    report_languages("development v2", DEV_V2_FILE)
    report_languages("held-out v3 (heldout_v3.txt)", SEALED_V3_FILE)
    unrelated = load_sentences(UNRELATED_FILE)
    false = false_actions(unrelated)
    print(f"\n== unrelated speech (unrelated.txt): FALSE ACTIONS {len(false)}/{len(unrelated)}")
    for text, result in false:
        print(f"   {text} -> {result.intent}")
    if missing:
        print(f"\n{len(missing)} sentences of {HELD_OUT_FILE.name} have no label in {args.examples.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
