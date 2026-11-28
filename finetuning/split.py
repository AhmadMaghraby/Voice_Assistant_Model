"""Split the recordings into train / val / test by speaker.

Usage: python -m finetuning.split [--folder data/finetune]
Writes <folder>/splits/{train,val,test}.csv. Run again after new recordings.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

from . import dataset


def split_rows(rows: list, speakers: dict, test_texts: set, folder: Path):
    """({split: rows}, {reason: count of rows left out})."""
    unknown = sorted({r["speaker"] for r in rows} - set(speakers))
    if unknown:
        raise ValueError(f"add these speakers to speakers.txt: {', '.join(unknown)}")
    splits = {name: [] for name in dataset.SPLITS}
    left_out = Counter()
    for row in rows:
        name = speakers[row["speaker"]]
        is_test_text = dataset.same_text_key(row["text"]) in test_texts
        if not (folder / row["file"]).exists():
            left_out["audio file is missing"] += 1
        elif name == "test" and not is_test_text:
            left_out["test speaker, but not a test sentence"] += 1
        elif name != "test" and is_test_text:
            left_out["test sentence recorded by a train/val speaker"] += 1
        else:
            splits[name].append(row)
    return splits, left_out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=dataset.DEFAULT_FOLDER)
    args = p.parse_args()

    rows = dataset.read_metadata(args.folder)
    if not rows:
        raise SystemExit(f"no recordings in {args.folder}")
    test_texts = {dataset.same_text_key(t) for _, _, t in dataset.load_prompts(dataset.TEST_PROMPTS_FILE)}
    try:
        splits, left_out = split_rows(rows, dataset.load_speakers(), test_texts, args.folder)
    except ValueError as error:
        raise SystemExit(str(error))

    out = args.folder / "splits"
    out.mkdir(exist_ok=True)
    print(f"{'split':6} {'files':>5} {'speakers':>8} " + " ".join(f"{k:>7}" for k in dataset.TYPES))
    for name, selected in splits.items():
        with (out / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=dataset.FIELDS)
            writer.writeheader()
            writer.writerows(selected)
        kinds = Counter(r["type"] for r in selected)
        print(f"{name:6} {len(selected):5} {len({r['speaker'] for r in selected}):8} "
              + " ".join(f"{kinds[k]:7}" for k in dataset.TYPES))

    for reason, count in left_out.items():
        print(f"left out {count}: {reason}")
    for name, selected in splits.items():
        missing = [k for k in dataset.TYPES if k not in {r["type"] for r in selected}]
        if missing:
            print(f"WARNING: {name} has no {', '.join(missing)} recordings yet")


if __name__ == "__main__":
    main()
