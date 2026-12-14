"""Model 3 on real Whisper output: how many commands survive the ASR mistakes?

CSV columns: reference_text, whisper_text, intent, tool, negated (yes/no), and
optionally uncertain (yes/no, the ASR flag; "no" when the column is missing).
An empty tool or "-" means no tool. finetuning/evaluate_wer.py can write this file.

    python -m model3_intent.eval_transcripts outputs/wer/fine-tuned.csv
"""
import argparse
import csv
import sys
from pathlib import Path

from .classifier import classify_text
from .evaluate import is_wrong_action

COLUMNS = ["reference_text", "whisper_text", "intent", "tool", "negated"]


def load_transcripts(path: Path) -> list:
    """One dict per row: reference, heard, intent, tool or None, negated, uncertain."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path.name}: missing columns: {', '.join(missing)}")
        rows = []
        for number, row in enumerate(reader, 2):
            flags = [row["negated"], row.get("uncertain") or "no"]
            if any(flag not in ("yes", "no") for flag in flags):
                raise ValueError(f"{path.name}:{number}: negated and uncertain must be yes or no")
            rows.append({"reference": row["reference_text"], "heard": row["whisper_text"],
                         "intent": row["intent"], "negated": flags[0] == "yes",
                         "tool": None if row["tool"] in ("", "-") else row["tool"],
                         "uncertain": flags[1] == "yes"})
    if not rows:
        raise ValueError(f"{path.name}: no rows")
    return rows


def evaluate_transcripts(rows: list) -> dict:
    scores = {"total": len(rows), "right_reference": 0, "right": 0, "asked": 0,
              "mistakes": [], "wrong": []}
    for row in rows:
        expected = (row["intent"], row["tool"], row["negated"])
        clean = classify_text(row["reference"])
        result = classify_text(row["heard"], uncertain=row["uncertain"])
        scores["right_reference"] += (clean.intent, clean.tool, clean.negated) == expected
        scores["asked"] += result.needs_confirmation or result.intent == "unclear"
        if (result.intent, result.tool, result.negated) == expected:
            scores["right"] += 1
        else:
            scores["mistakes"].append((row, result))
        if is_wrong_action(result, *expected, clean.params):
            scores["wrong"].append((row, result))
    return scores


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        scores = evaluate_transcripts(load_transcripts(args.csv))
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))

    total = scores["total"]
    print(f"sentences: {total}")
    print(f"intent accuracy on the reference text: {100 * scores['right_reference'] / total:.1f}%")
    print(f"intent accuracy on the Whisper text:   {100 * scores['right'] / total:.1f}%")
    print(f"asked first: {scores['asked']}/{total}")
    print(f"WRONG ACTIONS: {len(scores['wrong'])}/{total}")
    for name, items in (("WRONG ACTION", scores["wrong"]), ("mistake", scores["mistakes"])):
        for row, result in items:
            print(f"{name}: said '{row['reference']}' / heard '{row['heard']}' -> {result.intent} "
                  f"{result.tool or '-'} negated={result.negated} asks={result.needs_confirmation}")
    return 1 if scores["wrong"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
