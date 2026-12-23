"""Compare systems on dev, keep only real improvements, then run the final set once.

    python -m asr_validation.run dev      # every step; an interrupted run continues
    python -m asr_validation.run final    # baseline against the chosen system, once
    python -m asr_validation.run vad      # VAD settings and noise reduction only, no ASR

Needs a GPU to finish in reasonable time: use finetuning/kaggle_asr_validation.ipynb.
Results are in <root>/results/<split>/<system>.jsonl, one line per clip and condition.
Large files that can be made again (clips, noises, models) go to --cache.
"""
import argparse
import gc
import hashlib
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

from model1_vad import Segmenter, VadConfig

from . import data
from .metrics import compare, count_errors, lost_speech, speech_frames
from .noise import CONDITIONS, REAL_SPEECH, NoiseMaker
from .systems import DECODING, DENOISERS, MODELS, VAD, System, load_asr, load_denoiser

ROOT = Path("outputs/asr_validation")
CLEAN_TOLERANCE = 0.005  # half a point: a smaller difference on clean audio is not "worse"
TIME_IS_UP = 3  # exit code: stopped by --hours, start it again to continue
EXTRA_WORDS = 1  # more words per minute than this on noise without a speaker is "worse"


# ---------------- one system

def read_rows(path: Path) -> list:
    """Finished rows. A last line that was cut by a disconnect is dropped and done again."""
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


class RememberingVad:
    """The same audio is heard by many systems: its speech probabilities are computed once."""

    def __init__(self, vad):
        self.vad, self.known = vad, {}
        self.reset()

    def reset(self) -> None:
        self.vad.reset()
        self.history, self.waiting = hashlib.blake2b(digest_size=16), []

    def prob(self, chunk) -> float:
        self.history.update(chunk.tobytes())
        key = self.history.digest()  # the model has a memory, so all audio so far counts
        self.waiting.append(chunk)
        if key not in self.known:
            for heard in self.waiting:
                self.known[key] = self.vad.prob(heard)
            self.waiting = []
        return self.known[key]


class Bench:
    """The clips of one split in every condition, and the results so far."""

    def __init__(self, root: Path, split: str, cache: Path = None, limit: int = None,
                 conditions=CONDITIONS, hours: float = None):
        self.root, self.cache, self.split, self.conditions = root, cache or root, split, conditions
        self.deadline = time.monotonic() + hours * 3600 if hours else float("inf")
        self.clips = data.load_clips(self.cache, split)
        if limit:
            self.clips = [clip for name in data.SETS for clip in pick(self.clips, name, limit)]
        self.noise = NoiseMaker(self.cache, split)
        self.vad, self.frames = None, {}

    def rows(self, system: System, clean_only: bool = False) -> list:
        """Run what is missing and return one row per clip and condition."""
        conditions = ("clean",) if clean_only else (*self.conditions, "noise only")
        path = self.root / "results" / self.split / f"{system.name}.jsonl"
        wanted = {(clip.set, clip.id, c) for clip in self.clips for c in conditions
                  if c != "noise only"}
        if not clean_only:
            wanted |= {("noise", name, "noise only") for name in self.noise.noise_only()}
        rows = [r for r in read_rows(path) if (r["set"], r["id"], r["condition"]) in wanted]
        done = {(r["set"], r["id"], r["condition"]) for r in rows}
        if wanted == done:
            return rows
        print(f"{system.name}: {len(wanted) - len(done)} to do", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.vad is None:
            from model1_vad.silero import SileroVad
            self.vad = RememberingVad(SileroVad())
        asr, denoise = load_asr(self.cache, system), load_denoiser(self.cache, system.denoise)
        with path.open("a", encoding="utf-8") as out:
            out.write("\n")  # a line that was cut ends here
            for condition in conditions:
                for row in self.run_condition(system, condition, done, asr, denoise):
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    rows.append(row)
                    if time.monotonic() > self.deadline:
                        print("time is up, start it again to continue", flush=True)
                        raise SystemExit(TIME_IS_UP)
                print(f"  {condition} done", flush=True)
        del asr
        free_memory()
        return rows

    def run_condition(self, system: System, condition: str, done: set, asr, denoise):
        if condition == "noise only":
            items = [("noise", name, "", audio) for name, audio in self.noise.noise_only().items()]
        else:
            items = [(clip.set, clip.id, clip.text, clip) for clip in self.clips]
        items = [item for item in items if (*item[:2], condition) not in done]
        for start in range(0, len(items), 50):  # small groups, so little is lost on a disconnect
            group = items[start:start + 50]
            audios = [item[3] if condition == "noise only" else self.noise.make(item[3], condition)
                      for item in group]
            for (name, clip_id, text, clip), audio in zip(group, denoise(audios)):
                started = time.perf_counter()
                segments = list(Segmenter(self.vad, VadConfig(**system.vad)).segments(audio))
                heard = " ".join(filter(None, (asr(s.audio).strip() for s in segments)))
                row = {"set": name, "id": clip_id, "condition": condition, "ref": text,
                       "text": heard, "sec": round(time.perf_counter() - started, 3)}
                if name == "noise":
                    row["kept_s"] = round(sum(s.end_ms - s.start_ms for s in segments) / 1000, 1)
                else:
                    row["counts"] = count_errors(text, heard)
                    row["vad"] = lost_speech(self.speech(clip), segments)
                yield row

    def speech(self, clip):
        if clip.id not in self.frames:
            self.frames[clip.id] = speech_frames(self.vad, self.noise.padded(clip))
        return self.frames[clip.id]


def pick(clips: list, name: str, limit: int) -> list:
    """The same few clips of a set every time."""
    chosen = sorted((c for c in clips if c.set == name), key=lambda c: c.id)
    random.Random(data.SEED).shuffle(chosen)
    return chosen[:limit]


def free_memory() -> None:
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------- choice

def split_rows(rows: list) -> tuple:
    """(clean, noisy) sentences"""
    speech = [r for r in rows if r["set"] != "noise"]
    return ([r for r in speech if r["condition"] == "clean"],
            [r for r in speech if r["condition"] != "clean"])


def noise_words(rows: list) -> int:
    """Words written for noise alone, without the noises that contain understandable speech."""
    return sum(count_errors("", r["text"])[0] for r in rows
               if r["set"] == "noise" and r["id"] not in REAL_SPEECH)


def clean_problems(clean: dict) -> list:
    """clean: compare() of the clean sentences"""
    problems = ["worse on clean audio"] if clean["average"][0] > CLEAN_TOLERANCE else []
    return problems + [f"worse on clean {name}" for name, (_, low, _) in clean.items()
                       if name != "average" and low > 0]


def judge(old: list, new: list) -> dict:
    """Is new better in noise and not worse on clean audio or on noise alone?"""
    (old_clean, old_noisy), (new_clean, new_noisy) = split_rows(old), split_rows(new)
    noisy, clean = compare(old_noisy, new_noisy), compare(old_clean, new_clean)
    minutes = sum(r["set"] == "noise" and r["id"] not in REAL_SPEECH for r in new)
    extra = (noise_words(new) - noise_words(old)) / max(minutes, 1)
    problems = []
    if noisy["average"][2] >= 0:
        problems.append("not clearly better in noise")
    problems += clean_problems(clean)
    if extra > EXTRA_WORDS:
        problems.append("writes more text for noise alone")
    return {"noisy": noisy["average"], "clean": clean["average"], "extra_words": extra,
            "keep": not problems, "why": ", ".join(problems) or "better in noise, not worse on clean"}


def choose(bench: Bench, current: System, candidates: list, log: list) -> System:
    """The kept candidate with the largest gain in noise, or the current system.

    Clean audio is run first: a candidate that is worse there is out, and its noise is not run.
    """
    before, best, gain = bench.rows(current), current, 0.0
    for candidate in candidates:
        if candidate == current:
            continue
        try:
            clean = compare(split_rows(before)[0], bench.rows(candidate, clean_only=True))
            problems = clean_problems(clean)
            if problems:
                verdict = {"clean": clean["average"], "keep": False,
                           "why": ", ".join(problems) + ", noise not run"}
            else:
                verdict = judge(before, bench.rows(candidate))
        except Exception as error:  # one broken model must not stop the night
            print(f"FAILED {candidate.name}: {error}", flush=True)
            log.append({"system": candidate.name, "against": current.name, "keep": False,
                        "why": f"failed: {type(error).__name__}: {error}"[:300]})
            free_memory()
            continue
        log.append({"system": candidate.name, "against": current.name, **verdict})
        print(f"{candidate.name}: {verdict['why']}", flush=True)
        if verdict["keep"] and verdict["noisy"][0] < gain:
            best, gain = candidate, verdict["noisy"][0]
    return best


def run_dev(bench: Bench, models: list, lora: Path = None) -> System:
    """One step after the other; each one starts from the winner of the step before."""
    log, best = [], System()
    best = choose(bench, best, [replace(best, model=m) for m in models], log)
    best = choose(bench, best, [replace(best, decoding=d) for d in DECODING[best.family]], log)
    best = choose(bench, best, [replace(best, vad=v) for v in VAD], log)
    best = choose(bench, best, [replace(best, denoise=d) for d in DENOISERS], log)
    if lora:
        decoding = best.decoding if best.family == "whisper" else {}
        best = choose(bench, best, [replace(best, model=str(lora), decoding=decoding)], log)
    (bench.root / "choice.json").write_text(
        json.dumps({"chosen": json.loads(best.to_json()), "name": best.name, "log": log},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nchosen on dev: {best.name}")
    return best


def run_final(bench: Bench) -> None:
    """Locks the chosen system first, so another one can never be tried on the final set."""
    lock = bench.root / "final_lock.json"
    chosen = json.loads((bench.root / "choice.json").read_text(encoding="utf-8"))["chosen"]
    if lock.is_file():
        if json.loads(lock.read_text(encoding="utf-8")) != chosen:
            raise SystemExit("the final set was already used for another system: it is run only once")
    else:
        lock.write_text(json.dumps(chosen), encoding="utf-8")
    for system in dict.fromkeys(map(System.to_json, (System(), System(**chosen)))):
        bench.rows(System(**json.loads(system)))


def run_vad(bench: Bench) -> None:
    for system in [System(model=""), *(System(model="", vad=v) for v in VAD),
                   *(System(model="", denoise=d) for d in DENOISERS)]:
        bench.rows(system)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("step", choices=("dev", "final", "vad"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--cache", type=Path, help="folder for clips, noises and models; default: --root")
    p.add_argument("--hours", type=float, help=f"stop after this time with exit code {TIME_IS_UP}")
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--lora", type=Path, help="fine-tuned model from finetuning.export_ctranslate2")
    p.add_argument("--limit", type=int, help="clips per set, only to try the code")
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    args = p.parse_args(argv)
    if args.step == "final" and (args.limit or len(args.conditions) != len(CONDITIONS)):
        p.error("the final set is only run complete")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    bench = Bench(args.root, "final" if args.step == "final" else "dev", args.cache,
                  args.limit, args.conditions, args.hours)
    if args.step == "dev":
        run_dev(bench, args.models, args.lora)
    elif args.step == "vad":
        run_vad(bench)
    else:
        run_final(bench)
    from .report import write_report
    print(write_report(args.root))


if __name__ == "__main__":
    main()
