"""Public test clips and their dev / final split. Nothing here reads data/ (private recordings).

splits.json holds the clip ids. It was made once by make_splits() and is locked by a test:
everything is chosen on "dev", and "final" is run once at the end.
"""
import csv
import hashlib
import io
import json
import random
import tarfile
from dataclasses import dataclass
from pathlib import Path

SPLITS_FILE = Path(__file__).with_name("splits.json")
SEED = 20261224
PERLE = ("Perle-ai/ASR_Code_Switch", "1cc5950241e02500c43e39e8f37cce93c2dca5fb")  # MIT
PERLE_FOLDER = "data/egyptian_arabic_english"
FLEURS = ("google/fleurs", "70bb2e84b976b7e960aa89f1c648e09c59f894dd")  # CC BY 4.0
FLEURS_SETS = {"msa": "ar_eg", "english": "en_us"}
SETS = ("mixed", *FLEURS_SETS)
FLEURS_CLIPS = 120  # per language, half dev and half final


@dataclass(frozen=True)
class Clip:
    set: str
    id: str
    path: Path
    text: str


def fetch(repo_and_revision: tuple, filename: str) -> Path:
    from huggingface_hub import hf_hub_download
    repo, revision = repo_and_revision
    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision))


# ---------------- transcripts

def perle_rows() -> dict:
    """{clip id: transcript}"""
    path = fetch(PERLE, f"{PERLE_FOLDER}/metadata.jsonl")
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {row["audio_file"]: row["transcript"] for row in rows}


def fleurs_rows(config: str, part: str = "test") -> dict:
    """{clip id: (sentence number, transcript)}; several people read the same sentence."""
    path = fetch(FLEURS, f"data/{config}/{part}.tsv")
    rows = csv.reader(io.StringIO(path.read_text(encoding="utf-8")), delimiter="\t",
                      quoting=csv.QUOTE_NONE)
    return {row[1]: (row[0], row[3]) for row in rows if row}


# ---------------- split

def halve(ids: list, seen: set, rng: random.Random) -> tuple:
    """(dev, final) of equal size. Clips that were used before can only be dev."""
    fresh = [i for i in ids if i not in seen]
    rng.shuffle(fresh)
    final = fresh[:len(ids) // 2]
    return sorted(set(ids) - set(final)), sorted(final)


def one_per_sentence(rows: dict, seen: set, count: int, rng: random.Random) -> list:
    """Clip ids with different sentences, so no sentence is in both dev and final."""
    ids = sorted(rows)
    rng.shuffle(ids)
    ids.sort(key=lambda i: i not in seen)  # stable: the used clips first
    chosen = {}
    for clip_id in ids:
        chosen.setdefault(rows[clip_id][0], clip_id)
    return list(chosen.values())[:count]


def make_splits(perle: dict, fleurs: dict, seen: set, seed: int = SEED) -> dict:
    """perle: {id: text}; fleurs: {set name: fleurs_rows()}; seen: ids used in earlier tests."""
    rng = random.Random(seed)
    dev, final = halve(sorted(perle), seen, rng)
    splits = {"dev": {"mixed": dev}, "final": {"mixed": final}}
    for name, rows in fleurs.items():
        ids = one_per_sentence(rows, seen, FLEURS_CLIPS, rng)
        splits["dev"][name], splits["final"][name] = halve(ids, seen, rng)
    return splits


def load_splits() -> dict:
    return json.loads(SPLITS_FILE.read_text(encoding="utf-8"))


def fingerprint(splits: dict) -> str:
    return hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest()


# ---------------- audio

def extract(archive: Path, wanted: set, folder: Path) -> None:
    """Copy the wanted files of a tar.gz to the folder; the ones already there are kept."""
    folder.mkdir(parents=True, exist_ok=True)
    missing = {name for name in wanted if not (folder / name).is_file()}
    if not missing:
        return
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if member.isfile() and name in missing:
                temporary = folder / (name + ".part")
                temporary.write_bytes(tar.extractfile(member).read())
                temporary.replace(folder / name)
                missing.remove(name)
                if not missing:
                    return
    raise ValueError(f"{archive.name}: {len(missing)} files not found")


def load_clips(root: Path, split: str, sets=SETS) -> list:
    """Download what is missing and return the clips of one split."""
    ids, clips = load_splits()[split], []
    if "mixed" in sets:
        texts = perle_rows()
        clips += [Clip("mixed", i, fetch(PERLE, f"{PERLE_FOLDER}/audio/{i}"), texts[i])
                  for i in ids["mixed"]]
    for name, config in FLEURS_SETS.items():
        if name not in sets:
            continue
        rows, folder = fleurs_rows(config), root / "clips" / config
        if not all((folder / i).is_file() for i in ids[name]):
            extract(fetch(FLEURS, f"data/{config}/audio/test.tar.gz"), set(ids[name]), folder)
        clips += [Clip(name, i, folder / i, rows[i][1]) for i in ids[name]]
    return clips
