"""data/finetune layout: audio/<speaker>_<prompt id>.wav and metadata.csv."""
import csv
import re
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
FIELDS = ["file", "speaker", "type", "text"]
TYPES = ("mixed", "msa", "english")
SPLITS = ("train", "val", "test")
PROMPTS_FILE = Path(__file__).with_name("prompts.txt")
TEST_PROMPTS_FILE = Path(__file__).with_name("test_prompts.txt")
SPEAKERS_FILE = Path(__file__).with_name("speakers.txt")
DEFAULT_FOLDER = Path("data/finetune")


def load_prompts(path: Path = PROMPTS_FILE) -> list:
    """[(id, type, text)] from lines "id | type | text"."""
    prompts = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip() and not line.startswith("#"):
            number, kind, text = (part.strip() for part in line.split("|", 2))
            prompts.append((int(number), kind, text))
    return prompts


def check_speaker(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("speaker: English letters, digits, - or _ only (for example spk01)")
    return name


def load_speakers(path: Path = SPEAKERS_FILE) -> dict:
    """{speaker: split} from lines "speaker | split"."""
    speakers = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip() and not line.startswith("#"):
            speaker, split = (part.strip() for part in line.split("|", 1))
            if split not in SPLITS or speaker in speakers:
                raise ValueError(f"speakers.txt: bad or repeated line: {line}")
            speakers[speaker] = split
    return speakers


def prompts_file(speaker: str, speakers: dict) -> Path:
    """Test speakers read the test sentences; everyone else the training ones."""
    if speaker not in speakers:
        raise ValueError(f"add {speaker} to finetuning/speakers.txt first")
    return TEST_PROMPTS_FILE if speakers[speaker] == "test" else PROMPTS_FILE


def same_text_key(text: str) -> str:
    """Two sentences with the same key count as the same sentence."""
    text = text.lower().replace("الـ", "ال")
    text = re.sub("[أإآ]", "ا", text)
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def file_name(speaker: str, number: int) -> str:
    return f"audio/{speaker}_{number:04d}.wav"


def read_metadata(folder: Path) -> list:
    path = folder / "metadata.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pending(prompts: list, folder: Path, speaker: str) -> list:
    """Prompts this speaker has not recorded yet."""
    done = {row["file"] for row in read_metadata(folder)
            if (folder / row["file"]).exists()}
    return [p for p in prompts if file_name(speaker, p[0]) not in done]


def audio_problem(audio: np.ndarray) -> str:
    """Empty string when the recording looks usable."""
    if len(audio) < SAMPLE_RATE // 2:
        return "التسجيل قصير جدا"
    peak = float(np.abs(audio).max())
    if peak < 0.03:
        return "الصوت واطي جدا"
    if np.mean(np.abs(audio) >= 0.99) > 0.001:
        return "الصوت عالي ومشوه، ابعد المايك شوية"
    return ""


def save_recording(folder: Path, speaker: str, prompt: tuple, audio: np.ndarray) -> Path:
    number, kind, text = prompt
    name = file_name(speaker, number)
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")

    rows = [r for r in read_metadata(folder) if r["file"] != name]
    rows.append({"file": name, "speaker": speaker, "type": kind, "text": text})
    temporary = folder / "metadata.tmp"
    with temporary.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(folder / "metadata.csv")
    return path
