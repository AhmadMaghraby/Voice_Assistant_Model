"""Noise for the tests: DEMAND recordings (CC BY 4.0) and babble mixed from FLEURS speakers.

dev and final use different places and different babble speakers, so nothing is tuned on the
noise of the final test.
"""
import hashlib
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from shared.audio import load_audio
from shared.contracts import SAMPLE_RATE

from . import data

DEMAND_URL = "https://zenodo.org/api/records/1227121/files/{}_16k.zip/content"
DEMAND_MD5 = {
    "DWASHING": "7e5ee9437ce9409c5f9a779b6212a240", "OMEETING": "62f7cfe7fe6d30b7d8a215fe37c2dfd2",
    "PCAFETER": "99927d148128254141a9417d051510bb", "DKITCHEN": "7ffbf52d7f4699f96927846103dc8788",
    "PRESTO": "b98d2e6854eeebb397f29a8ad7457092", "OHALLWAY": "fe918bbb0e63e73d09ba7f4843ef33f1"}
PLACES = {"dev": ("DWASHING", "OMEETING", "PCAFETER"), "final": ("DKITCHEN", "PRESTO", "OHALLWAY")}
REAL_SPEECH = ("babble", "OMEETING")  # people who can be understood: writing their words is no mistake
TALKERS = 8  # speaking at the same time: 4 Arabic and 4 English
TALKER_CLIPS = 12  # clips per talker line
SNRS = (10, 5, 0)
CONDITIONS = ("clean", *(f"{kind}_{snr}" for kind in ("demand", "babble") for snr in SNRS))
PAD_S = 1.0  # before and after the sentence, so the VAD has to find its start and end
NOISE_ONLY_S = 60
NOISE_ONLY_RMS = 10 ** (-30 / 20)


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def speech_rms(audio: np.ndarray, frame: int = 480) -> float:
    """Level of the loud frames only (within 40 dB of the loudest), without the pauses."""
    frames = audio[:len(audio) // frame * frame].reshape(-1, frame)
    power = np.mean(np.square(frames, dtype=np.float64), axis=1)
    return float(np.sqrt(power[power >= power.max() * 1e-4].mean()))


def mix(speech: np.ndarray, noise: np.ndarray, snr_db: float, level: float) -> np.ndarray:
    """level: rms of the speech without pauses. The whole mix is turned down if it would clip."""
    mixed = speech + noise * (level / rms(noise) / 10 ** (snr_db / 20))
    return (mixed / max(1.0, np.abs(mixed).max() / 0.99)).astype(np.float32)


# ---------------- noise files

def demand(root: Path, place: str) -> Path:
    """First channel of one DEMAND place, 5 minutes."""
    target = root / "noise" / f"{place}.wav"
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    archive = target.with_suffix(".zip")
    with urllib.request.urlopen(DEMAND_URL.format(place), timeout=120) as source, \
            archive.open("wb") as out:
        shutil.copyfileobj(source, out, 1 << 20)
    if hashlib.md5(archive.read_bytes()).hexdigest() != DEMAND_MD5[place]:
        archive.unlink()
        raise ValueError(f"DEMAND {place}: the download is damaged, run it again")
    with zipfile.ZipFile(archive) as z:
        temporary = target.with_suffix(".part")
        temporary.write_bytes(z.read(f"{place}/ch01.wav"))
    temporary.replace(target)
    archive.unlink()
    return target


def babble(root: Path, split: str) -> Path:
    """Many people talking at once, from the FLEURS "dev" part (the test clips are not in it)."""
    target = root / "noise" / f"babble_{split}.wav"
    if target.is_file():
        return target
    lines = []
    for config in data.FLEURS_SETS.values():
        rows = data.fleurs_rows(config, "dev")
        sentences = sorted({number for number, _ in rows.values()})
        half = set(sentences[::2] if split == "dev" else sentences[1::2])
        ids = sorted(i for i, (number, _) in rows.items() if number in half)
        random.Random(data.SEED).shuffle(ids)
        ids = ids[:TALKERS // 2 * TALKER_CLIPS]
        folder = root / "noise" / "talkers" / config
        data.extract(data.fetch(data.FLEURS, f"data/{config}/audio/dev.tar.gz"), set(ids), folder)
        for start in range(TALKERS // 2):
            clips = [load_audio(str(folder / i)) for i in ids[start::TALKERS // 2]]
            lines.append(np.concatenate([c / speech_rms(c) for c in clips]))
    length = min(map(len, lines))
    mixed = sum(line[:length] for line in lines)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".part")
    sf.write(temporary, mixed / np.abs(mixed).max() * 0.9, SAMPLE_RATE, format="WAV")
    temporary.replace(target)
    return target


class NoiseMaker:
    """The same clip and condition always give the same audio."""

    def __init__(self, root: Path, split: str):
        self.split = split
        self.places = {place: load_audio(str(demand(root, place))) for place in PLACES[split]}
        self.crowd = load_audio(str(babble(root, split)))

    def noise(self, kind: str, samples: int, key: str) -> np.ndarray:
        rng = random.Random(f"{data.SEED}/{key}")
        source = self.crowd if kind == "babble" else self.places[rng.choice(PLACES[self.split])]
        start = rng.randrange(len(source) - samples)
        return source[start:start + samples]

    def padded(self, clip: data.Clip) -> np.ndarray:
        return np.pad(load_audio(str(clip.path)), round(PAD_S * SAMPLE_RATE))

    def make(self, clip: data.Clip, condition: str) -> np.ndarray:
        audio = self.padded(clip)
        if condition == "clean":
            return audio
        kind, snr = condition.split("_")
        # the noise does not depend on the SNR: 10, 5 and 0 dB differ in level only
        noise = self.noise(kind, len(audio), f"{clip.id}/{kind}")
        return mix(audio, noise, float(snr), speech_rms(audio))

    def noise_only(self) -> dict:
        """{name: one minute without a speaker in front of the microphone}"""
        sources = {**self.places, "babble": self.crowd}
        return {name: (source[:NOISE_ONLY_S * SAMPLE_RATE]
                       * (NOISE_ONLY_RMS / rms(source[:NOISE_ONLY_S * SAMPLE_RATE]))).astype(np.float32)
                for name, source in sources.items()}
