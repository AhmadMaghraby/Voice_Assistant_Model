"""How Model 3 behaves when the ASR makes realistic mistakes.

Every development example is changed in every way listed below, one change at a
time. Accuracy may fall; wrong actions must stay 0 (see evaluate.is_wrong_action).
The noise is synthetic: it does not replace real Whisper output (eval_transcripts.py).

    python -m model3_intent.robustness
"""
import re
import sys

from .classifier import classify_text
from .evaluate import PASSIVE, is_wrong_action, load_examples, split_examples, unique_examples
from .normalize import ALIASES

# letters that sound alike, so Whisper may write one for the other
CONFUSED_LETTERS = ["تط", "سص", "دض", "ذز", "زظ", "ثس", "شس", "هح", "كق", "قا", "عا", "غخ",
                    "pb", "td", "ck", "vf", "sz", "ie"]
FILLERS_START = ["يعني", "طيب", "بص", "آه", "يا جماعة", "لو سمحت", "um", "so", "okay"]
FILLERS_END = ["يعني", "بقى", "يا جماعة", "لو سمحت", "بسرعة", "please", "okay", "now"]


def drop_article(text: str) -> list:
    """"الـ clamp" -> "clamp", "الخطوة" -> "خطوة"."""
    changed = re.sub(r"\bالـ\s*", "", text)
    changed = re.sub(r"\bال(?=[\u0621-\u064a]{3})", "", changed)
    return [changed] if changed != text else []


def confuse_letters(text: str) -> list:
    """One variant per letter that has a sound-alike."""
    variants = []
    for pair in CONFUSED_LETTERS:
        for old, new in (pair, pair[::-1]):
            variants += [text[:m.start()] + new + text[m.end():]
                         for m in re.finditer(old, text, re.IGNORECASE)]
    return variants


def arabic_tool_names(text: str) -> list:
    """"clamp" -> "كلامب", one variant per spelling known to the ASR aliases."""
    variants = []
    for spelling, term in ALIASES.items():
        changed = re.sub(rf"\b{re.escape(term)}\b", spelling, text, flags=re.IGNORECASE)
        if changed != text:
            variants.append(changed)
    return variants


def add_fillers(text: str) -> list:
    return [f"{word} {text}" for word in FILLERS_START] + [f"{text} {word}" for word in FILLERS_END]


NOISES = {
    "article dropped": drop_article,
    "letter confused": confuse_letters,
    "tool in Arabic letters": arabic_tool_names,
    "filler words": add_fillers,
    "marked uncertain": lambda text: [text],
}


def run(examples: list) -> dict:
    """{noise: {"right", "total", "asked", "silent", "wrong": [(clean, noisy, result)]}}"""
    report = {}
    for name, noise in NOISES.items():
        scores = {"right": 0, "total": 0, "asked": 0, "silent": 0, "wrong": []}
        for text, intent, tool, negated in examples:
            clean = classify_text(text)
            for noisy in noise(text):
                result = classify_text(noisy, uncertain=name == "marked uncertain")
                scores["total"] += 1
                scores["right"] += (result.intent, result.tool, result.negated) == (intent, tool, negated)
                scores["asked"] += result.needs_confirmation or result.intent == "unclear"
                scores["silent"] += result.intent in PASSIVE and result.intent != "unclear"
                # clean.needs_confirmation: acting at once where the clean sentence makes us ask
                if is_wrong_action(result, intent, tool, negated, clean.params) or (
                        clean.needs_confirmation and not result.needs_confirmation
                        and result.intent not in PASSIVE):
                    scores["wrong"].append((text, noisy, result))
        report[name] = scores
    return report


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    dev, _ = split_examples(unique_examples(load_examples()))
    right = sum((r.intent, r.tool, r.negated) == (intent, tool, negated)
                for text, intent, tool, negated in dev for r in [classify_text(text)])
    print(f"clean development set: {right}/{len(dev)} ({100 * right / len(dev):.1f}%)\n")
    print(f"{'noise':24} {'variants':>8} {'accuracy':>9} {'asked':>6} {'silent':>7} {'WRONG ACTIONS':>14}")
    report = run(dev)
    for name, s in report.items():
        print(f"{name:24} {s['total']:8} {100 * s['right'] / s['total']:8.1f}% {s['asked']:6} "
              f"{s['silent']:7} {len(s['wrong']):14}")
    total, right = (sum(s[key] for s in report.values()) for key in ("total", "right"))
    wrong = [item for s in report.values() for item in s["wrong"]]
    print(f"{'all':24} {total:8} {100 * right / total:8.1f}% {'':6} {'':7} {len(wrong):14}")
    for clean, noisy, result in wrong:
        print(f"WRONG ACTION: {clean}  ->  {noisy}\n   got {result.intent} / {result.tool or '-'} "
              f"/ negated={result.negated} {result.params}  [{result.matched_rule}]")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
