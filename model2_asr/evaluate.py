"""Measure Whisper's errors on recorded commands.

Put one recording per command in data/commands/ named by its number (01.ogg, 02.m4a ...).
Usage: python -m model2_asr.evaluate [--terms] [--language auto] [--model large-v3-turbo] [--beam 5]
"""
import argparse
import re
import sys
from pathlib import Path

COMMANDS_FILE = Path(__file__).with_name("commands.txt")
AUDIO_TYPES = {".wav", ".ogg", ".mp3", ".m4a", ".flac", ".opus", ".aac"}


def normalize(text: str) -> list:
    """Words to compare: spelling differences that do not change meaning are removed."""
    text = text.lower()
    text = re.sub("[ً-ْـ]", "", text)  # diacritics and tatweel
    text = text.translate(str.maketrans("أإآىة", "اااي" + "ه"))
    text = re.sub(r"[^\w\s]", " ", text)
    # "الclamp" and "ال clamp" are the same
    text = re.sub(r"([؀-ۿ])([a-z])", r"\1 \2", text)
    text = re.sub(r"([a-z])([؀-ۿ])", r"\1 \2", text)
    return text.split()


def edit_distance(ref: list, hyp: list) -> int:
    """Fewest word substitutions, insertions and deletions."""
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        previous, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (r != h))
    return row[-1]


def load_commands(path: Path = COMMANDS_FILE) -> dict:
    """{number: (type, text)}"""
    commands = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip() and not line.startswith("#"):
            number, kind, text = line.split("|", 2)
            commands[int(number)] = (kind.strip(), text.strip())
    return commands


def find_recordings(folder: Path) -> dict:
    return {int(f.stem): f for f in sorted(folder.glob("*"))
            if f.stem.isdigit() and f.suffix.lower() in AUDIO_TYPES}


def read_recording(path: Path):
    """float32 mono 16kHz. m4a/aac go through PyAV, the rest through shared.audio.

    faster_whisper's decode_audio is not used: it fails with newer PyAV versions.
    """
    if path.suffix.lower() not in {".m4a", ".aac"}:
        from shared.audio import load_audio
        return load_audio(str(path))
    import av
    import numpy as np
    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
    chunks = []
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            chunks += [f.to_ndarray()[0] for f in resampler.resample(frame)]
    chunks += [f.to_ndarray()[0] for f in resampler.resample(None)]
    return np.concatenate(chunks).astype(np.float32)


def summarize(rows: list) -> str:
    """rows: (reference, hypothesis, uncertain)"""
    errors = words = exact = terms = found = uncertain = confident_wrong = 0
    for reference, hypothesis, unsure in rows:
        ref, hyp = normalize(reference), normalize(hypothesis)
        errors += edit_distance(ref, hyp)
        words += len(ref)
        exact += ref == hyp
        english = [w for w in ref if re.fullmatch("[a-z]+", w)]
        terms += len(english)
        found += sum(w in hyp for w in english)
        uncertain += unsure
        confident_wrong += (ref != hyp) and not unsure
    lines = [f"commands: {len(rows)}",
             f"WER (word error rate): {100 * errors / max(words, 1):.1f}%",
             f"fully correct: {exact}/{len(rows)}",
             f"English terms recognised: {found}/{terms}",
             f"marked uncertain: {uncertain}/{len(rows)}",
             f"WRONG but not marked uncertain: {confident_wrong}/{len(rows)}"]
    return "\n".join(lines)


def report_by_type(rows: list) -> str:
    """rows: (type, reference, hypothesis, uncertain). Overall first, then each type."""
    blocks = ["== all ==\n" + summarize([r[1:] for r in rows])]
    for kind in dict.fromkeys(r[0] for r in rows):
        blocks.append(f"== {kind} ==\n" + summarize([r[1:] for r in rows if r[0] == kind]))
    return "\n\n".join(blocks)


def main():
    from . import AsrConfig, WhisperAsr, load_terms

    p = argparse.ArgumentParser()
    p.add_argument("--folder", default="data/commands")
    p.add_argument("--model", default=AsrConfig.model)
    p.add_argument("--beam", type=int, default=AsrConfig.beam_size)
    p.add_argument("--no-aliases", action="store_true", help="keep Arabic spellings of terms")
    p.add_argument("--terms", action="store_true")
    p.add_argument("--language", choices=["auto", "ar", "en"], default=AsrConfig.language)
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    commands = load_commands()
    recordings = {n: f for n, f in find_recordings(Path(args.folder)).items() if n in commands}
    if not recordings:
        raise SystemExit(f"No recordings found in {args.folder} (expected 01.ogg, 02.ogg ...)")

    from model1_vad import Segmenter
    from model1_vad.silero import SileroVad

    print(f"{len(recordings)} recordings. Loading {args.model}...", flush=True)
    asr = WhisperAsr(AsrConfig(model=args.model, beam_size=args.beam, language=args.language),
                     load_terms() if args.terms else "",
                     aliases={} if args.no_aliases else None)
    segmenter = Segmenter(SileroVad())

    rows, report = [], []
    for number, path in sorted(recordings.items()):
        # same path as the real pipeline: VAD first, then ASR
        audio = read_recording(path)
        parts = [asr.transcribe(s) for s in segmenter.segments(audio)]
        text = " ".join(t.text for t in parts)
        confidence = min((t.confidence for t in parts), default=0.0)
        uncertain = not parts or any(t.uncertain for t in parts)
        kind, said = commands[number]
        rows.append((kind, said, text, uncertain))
        ok = "OK " if normalize(said) == normalize(text) else "ERR"
        heard_as = "+".join(dict.fromkeys(t.language for t in parts)) or "-"
        mark = " [uncertain]" if uncertain else ""
        raw = " ".join(t.raw_text for t in parts)
        block = (f"{number:02d} {ok} {kind}, language={heard_as} ({confidence:.2f}){mark}\n"
                 f"   said : {said}\n   heard: {text or '(nothing)'}")
        if raw != text:
            block += f"\n   raw  : {raw}"
        print(block, flush=True)
        report.append(block)

    summary = report_by_type(rows)
    print("\n" + summary)
    tag = f"{Path(args.model).name} beam{args.beam}" + (" terms" if args.terms else "") + f" {args.language}" + (" no-aliases" if args.no_aliases else "")
    out = Path("outputs/eval") / f"{tag}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(report) + "\n\n" + summary + "\n", encoding="utf-8-sig")
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
