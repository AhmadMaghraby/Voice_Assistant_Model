"""WER, CER, their bootstrap intervals, and how much speech the VAD lost."""
from collections import Counter, defaultdict

import numpy as np

from model1_vad.segmenter import CHUNK, CHUNK_MS
from model2_asr.evaluate import edit_distance, normalize

SAMPLES = 2000  # bootstrap repetitions
SEED = 20261224


# ---------------- errors; a row is {"set", "id", "condition", "ref", "text"}

def count_errors(reference: str, heard: str) -> tuple:
    """(word errors, words, character errors, characters)"""
    ref, hyp = normalize(reference), normalize(heard)
    ref_chars, hyp_chars = " ".join(ref), " ".join(hyp)
    return (edit_distance(ref, hyp), len(ref),
            edit_distance(ref_chars, hyp_chars), len(ref_chars))


def latin_words(reference: str, heard: str) -> tuple:
    """(kept, said): English words of a mixed sentence that were also written in Latin letters.

    A model that writes "task" as "تاسك" heard it, but the WER counts it as an error.
    """
    said, written = (Counter(w for w in normalize(text) if w.isascii() and w.isalpha())
                     for text in (reference, heard))
    return sum((said & written).values()), sum(said.values())


def per_clip(rows: list) -> dict:
    """{set: {clip id: summed counts}}: one clip in several noises stays one sample."""
    totals = defaultdict(dict)
    for row in rows:
        counts = np.array(row.get("counts") or count_errors(row["ref"], row["text"]), dtype=float)
        clips = totals[row["set"]]
        clips[row["id"]] = clips.get(row["id"], 0) + counts
    return totals


def rates(counts: np.ndarray) -> np.ndarray:
    """[..., clip, 4 counts] -> [..., (WER, CER)]"""
    total = counts.sum(axis=-2)
    return np.stack([total[..., 0] / total[..., 1], total[..., 2] / total[..., 3]], axis=-1)


def resample(counts: np.ndarray, rng) -> np.ndarray:
    return rates(counts[rng.integers(0, len(counts), (SAMPLES, len(counts)))])


def interval(values: np.ndarray) -> tuple:
    low, high = np.percentile(values, [2.5, 97.5], axis=0)
    return tuple(low), tuple(high)


def summarize(rows: list) -> dict:
    """{set or "average": {"wer": (value, low, high), "cer": (...), "clips": n}}

    "average" is the mean of the sets, so the larger set does not decide alone.
    """
    rng, result, values, boots = np.random.default_rng(SEED), {}, [], []
    for name, clips in sorted(per_clip(rows).items()):
        counts = np.stack(list(clips.values()))
        values.append(rates(counts))
        boots.append(resample(counts, rng))
        result[name] = entry(values[-1], boots[-1], len(clips))
    result["average"] = entry(np.mean(values, axis=0), np.mean(boots, axis=0),
                              sum(r["clips"] for r in result.values()))
    return result


def entry(value: np.ndarray, boot: np.ndarray, clips: int) -> dict:
    low, high = interval(boot)
    return {"wer": (float(value[0]), float(low[0]), float(high[0])),
            "cer": (float(value[1]), float(low[1]), float(high[1])), "clips": clips}


def compare(old: list, new: list) -> dict:
    """WER difference new - old on the same clips: {set or "average": (value, low, high)}"""
    before, after = per_clip(old), per_clip(new)
    rng, result, values, boots = np.random.default_rng(SEED), {}, [], []
    for name in sorted(before):
        if before[name].keys() != after[name].keys():
            raise ValueError(f"{name}: the two systems were not run on the same clips")
        ids = sorted(before[name])
        a, b = (np.stack([side[name][i] for i in ids]) for side in (before, after))
        picks = rng.integers(0, len(ids), (SAMPLES, len(ids)))
        values.append((rates(b) - rates(a))[0])
        boots.append((rates(b[picks]) - rates(a[picks]))[:, 0])
        low, high = interval(boots[-1][:, None])
        result[name] = (float(values[-1]), float(low[0]), float(high[0]))
    low, high = interval(np.mean(boots, axis=0)[:, None])
    result["average"] = (float(np.mean(values)), float(low[0]), float(high[0]))
    return result


# ---------------- VAD

def speech_frames(vad, clean: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Where the clean recording has speech, one value per 32 ms.

    Silero itself decides, so speech that it misses even on clean audio is not counted here;
    that shows up in the WER.
    """
    vad.reset()
    chunks = [clean[i:i + CHUNK] for i in range(0, len(clean) - CHUNK + 1, CHUNK)]
    frames = np.array([vad.prob(chunk) >= threshold for chunk in chunks])
    vad.reset()
    return frames


def lost_speech(frames: np.ndarray, segments: list) -> dict:
    """Speech outside the segments that go to the ASR."""
    kept = np.zeros(len(frames), dtype=bool)
    for segment in segments:
        kept[int(segment.start_ms / CHUNK_MS):round(segment.end_ms / CHUNK_MS)] = True
    speech = np.flatnonzero(frames)
    lost = ~kept[speech]
    inside = np.flatnonzero(~lost)
    start = end = 0
    if len(inside):
        start, end = int(inside[0]), int(len(speech) - 1 - inside[-1])
    return {"speech_ms": len(speech) * CHUNK_MS, "lost_ms": int(lost.sum()) * CHUNK_MS,
            "start_ms": start * CHUNK_MS, "end_ms": end * CHUNK_MS,
            "missed": bool(len(speech)) and not len(inside), "segments": len(segments)}
