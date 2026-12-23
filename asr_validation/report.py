"""Markdown tables from the result files: python -m asr_validation.report [ROOT]"""
import json
import sys
from pathlib import Path

from .metrics import latin_words, summarize
from .noise import CONDITIONS
from .run import ROOT, noise_words, read_rows, split_rows

ARABIC, LATIN = "ARABIC", "LATIN"


def percent(entry: tuple) -> str:
    value, low, high = (100 * x for x in entry)
    return f"{value:.1f} [{low:.1f}, {high:.1f}]"


def table(header: list, rows: list) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def groups(rows: list) -> dict:
    """Rows of clean, each noise, and all noises together; empty ones are left out."""
    clean, noisy = split_rows(rows)
    result = {"clean": clean, **{c: [r for r in noisy if r["condition"] == c] for c in CONDITIONS[1:]},
              "all noise": noisy}
    return {name: part for name, part in result.items() if part}


def error_tables(systems: dict) -> str:
    parts = []
    for metric in ("wer", "cer"):
        lines = []
        for name, rows in systems.items():
            for condition, part in groups(rows).items():
                scores = summarize(part)
                lines.append([name, condition, *(percent(scores[s][metric]) for s in scores)])
        sets = list(scores)
        parts.append(f"### {metric.upper()}, % [95% interval]\n\n"
                     + table(["system", "condition", *sets], lines))
    return "\n\n".join(parts)


def third_script(text: str) -> bool:
    import unicodedata
    return any(unicodedata.name(ch, "?").split()[0] not in (ARABIC, LATIN, "MODIFIER")
               for ch in text if ch.isalpha())


def vad_table(systems: dict) -> str:
    lines = []
    for name, rows in systems.items():
        for condition, part in groups(rows).items():
            vad = [r["vad"] for r in part]
            speech = sum(v["speech_ms"] for v in vad)
            lines.append([name, condition, f"{100 * sum(v['lost_ms'] for v in vad) / speech:.2f}",
                          sum(v["missed"] for v in vad),
                          sum(v["start_ms"] > 100 for v in vad), sum(v["end_ms"] > 100 for v in vad),
                          sum(v["segments"] > 1 for v in vad), len(vad)])
    return table(["system", "condition", "speech lost %", "sentences missed", "start cut > 0.1 s",
                  "end cut > 0.1 s", "split in parts", "sentences"], lines)


def noise_table(systems: dict) -> str:
    lines = []
    for name, rows in systems.items():
        for row in rows:
            if row["set"] == "noise":
                lines.append([name, row["id"], row["kept_s"], len(row["text"].split())])
    return table(["system", "noise (1 minute)", "seconds taken for speech", "words written"], lines)


def speed_table(systems: dict) -> str:
    lines = []
    for name, rows in systems.items():
        clean, noisy = split_rows(rows)
        speech = clean + noisy
        latin = [latin_words(r["ref"], r["text"]) for r in speech if r["set"] == "mixed"]
        kept, said = map(sum, zip(*latin)) if latin else (0, 0)
        seconds = sorted(r["sec"] for r in speech)
        lines.append([name, f"{seconds[len(seconds) // 2]:.2f}", noise_words(rows),
                      sum(third_script(r["text"]) for r in speech), f"{kept}/{said}"])
    return table(["system", "median s per sentence", "words for noise alone (no real speech in it)",
                  "texts with a third script", "English words in Latin letters (mixed)"], lines)


def choice_table(choice: dict) -> str:
    def points(entry):
        return percent(entry) if entry else "-"
    return (f"**Chosen: `{choice['name']}`**\n\n"
            + table(["tried", "against", "WER change in noise", "WER change on clean", "kept", "why"],
                    [[e["system"], e["against"], points(e.get("noisy")), points(e.get("clean")),
                      "yes" if e["keep"] else "no", e["why"].replace("|", "/").replace("\n", " ")]
                     for e in choice["log"]]))


def write_report(root: Path) -> Path:
    parts = ["# ASR validation results"]
    if (root / "choice.json").is_file():
        choice = json.loads((root / "choice.json").read_text(encoding="utf-8"))
        parts += ["## Choice on dev", choice_table(choice)]
    for split in ("final", "dev"):
        files = sorted((root / "results" / split).glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
        systems = {path.stem: read_rows(path) for path in files}
        systems = {name: rows for name, rows in systems.items() if any(split_rows(rows))}
        if not systems:
            continue
        heard = {name: rows for name, rows in systems.items() if not name.startswith("vad-only")}
        if heard:
            parts += [f"## {split}: errors", error_tables(heard),
                      f"## {split}: speed and unwanted text", speed_table(heard),
                      f"## {split}: noise without a speaker", noise_table(heard)]
        parts += [f"## {split}: speech lost by the VAD", vad_table(systems)]
    path = root / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write_report(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT))
