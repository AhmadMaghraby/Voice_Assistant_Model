"""Add another person's recordings to data/finetune without overwriting anything.

Usage: python -m finetuning.merge spk02\\data\\finetune
"""
import argparse
import csv
import re
import shutil
from pathlib import Path

from . import dataset


def merge(source: Path, target: Path) -> int:
    """Number of recordings added. Checks everything first, then copies."""
    existing = {row["file"]: row for row in dataset.read_metadata(target)}
    new_rows, problems = [], []
    for row in dataset.read_metadata(source):
        name = row["file"]
        if not re.fullmatch(r"audio/[A-Za-z0-9_-]+\.wav", name) or \
                not name.startswith(f"audio/{row['speaker']}_"):
            problems.append(f"unexpected file name: {name}")
        elif not (source / name).is_file():
            problems.append(f"missing audio: {name}")
        elif (target / name).exists() and (target / name).read_bytes() != (source / name).read_bytes():
            problems.append(f"already here with different audio: {name}")
        elif name in existing and existing[name] != row:
            problems.append(f"already here with different text: {name}")
        elif name not in existing:
            new_rows.append(row)
    if problems:
        raise ValueError("nothing was changed:\n  " + "\n  ".join(problems))

    (target / "audio").mkdir(parents=True, exist_ok=True)
    for row in new_rows:
        shutil.copy2(source / row["file"], target / row["file"])
    if new_rows:
        temporary = target / "metadata.tmp"
        with temporary.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=dataset.FIELDS)
            writer.writeheader()
            writer.writerows(list(existing.values()) + new_rows)
        temporary.replace(target / "metadata.csv")
    return len(new_rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path, help="the other person's finetune folder")
    p.add_argument("--folder", type=Path, default=dataset.DEFAULT_FOLDER)
    args = p.parse_args()

    if not (args.source / "metadata.csv").is_file():
        raise SystemExit(f"no metadata.csv in {args.source}")
    try:
        added = merge(args.source, args.folder)
    except ValueError as error:
        raise SystemExit(str(error))
    print(f"added {added} recordings, {len(dataset.read_metadata(args.folder))} in total")


if __name__ == "__main__":
    main()
