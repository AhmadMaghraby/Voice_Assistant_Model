"""Public training speech for the LoRA, in the folder format of train_lora.

    python -m finetuning.public_data --output outputs/public_finetune

- Synthetic Egyptian Arabic with English words (medicine, engineering, finance, justice), only the
  rows released under CC BY 4.0.
- FLEURS "train" in Arabic and English (CC BY 4.0), so the model does not forget them.

Half of the training clips get noise from the dev noises. Sentences that look like a test
sentence are left out. The private recordings in data/ are not used.

<output>/base is the model to train: train_lora --data <output> --base <output>/base
"""
import argparse
import csv
import io
import json
import random
import shutil
from pathlib import Path

import soundfile as sf

from asr_validation import data
from asr_validation.noise import NoiseMaker, mix, speech_rms
from asr_validation.systems import BASELINE_MODEL, MODELS
from model2_asr.evaluate import normalize
from shared.audio import convert_audio, load_audio
from shared.contracts import SAMPLE_RATE

SYNTHETIC = ("abdo1819/arabic-english-code-switching-synthetic-asr",
             "eae9a87c17e91e3f59a9696d5f4ff3eb51502e82")
LICENSE = "cc-by-4.0"
FLEURS_TRAIN, FLEURS_VAL, SYNTHETIC_VAL = 800, 80, 160  # clips; FLEURS per language
MAX_S = 29  # Whisper reads 30 s
MAX_OVERLAP = 0.5  # shared words / all words with a test sentence
NOISE_SNR = (0, 15)
FIELDS = ["file", "speaker", "type", "text"]


def test_sentences() -> list:
    texts = list(data.perle_rows().values())
    texts += [text for config in data.FLEURS_SETS.values()
              for _, text in data.fleurs_rows(config).values()]
    return [frozenset(normalize(text)) for text in texts]


def is_new(text: str, tests: list) -> bool:
    words = frozenset(normalize(text))
    return bool(words) and all(len(words & t) / len(words | t) < MAX_OVERLAP for t in tests)


def synthetic_rows(part: str):
    """(id, text, audio) of the CC BY rows."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi
    files = [f for f in HfApi().list_repo_files(SYNTHETIC[0], repo_type="dataset", revision=SYNTHETIC[1])
             if f.startswith(f"data/synthetic/{part}-")]
    for name in sorted(files):
        for batch in pq.ParquetFile(data.fetch(SYNTHETIC, name)).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                if row["license"] == LICENSE:
                    audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                    yield row["id"], row["text"], convert_audio(audio, rate)


def fleurs_train(root: Path, config: str, count: int):
    rows = data.fleurs_rows(config, "train")
    ids = sorted(rows)
    random.Random(data.SEED).shuffle(ids)
    ids = ids[:count]
    folder = root / "clips" / f"{config}_train"
    data.extract(data.fetch(data.FLEURS, f"data/{config}/audio/train.tar.gz"), set(ids), folder)
    for clip_id in ids:
        yield clip_id, rows[clip_id][1], load_audio(str(folder / clip_id))


class Writer:
    """Saves the audio and the csv line of each clip; every second training clip gets noise."""

    def __init__(self, output: Path, noise: NoiseMaker, tests: list):
        self.output, self.noise, self.tests = output, noise, tests
        self.rows = {"train": [], "val": [], "test": []}
        self.skipped = 0

    def add(self, split: str, kind: str, clip_id: str, text: str, audio) -> None:
        if len(audio) > MAX_S * SAMPLE_RATE or not is_new(text, self.tests):
            self.skipped += 1
            return
        rows = self.rows[split]
        if split == "train" and len(rows) % 2:
            rng = random.Random(f"{data.SEED}/{clip_id}")
            noise = self.noise.noise(rng.choice(("demand", "babble")), len(audio), clip_id)
            audio = mix(audio, noise, rng.uniform(*NOISE_SNR), speech_rms(audio))
        file = f"audio/{Path(clip_id).stem}.wav"
        sf.write(self.output / file, audio, SAMPLE_RATE)
        rows.append({"file": file, "speaker": f"public_{split}", "type": kind, "text": text})

    def save(self) -> None:
        folder = self.output / "splits"
        folder.mkdir(exist_ok=True)
        for name, rows in self.rows.items():
            with (folder / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, FIELDS)
                writer.writeheader()
                writer.writerows(rows)


def old_format(source: Path, folder: Path) -> None:
    """Copy a Whisper that was saved by transformers 5, so that version 4 of the training reads it."""
    folder.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file():
            shutil.copy(path, folder)
    tokenizer = json.loads((source / "tokenizer_config.json").read_text(encoding="utf-8"))
    tokenizer.pop("extra_special_tokens", None)  # a list now; the tokens are in tokenizer.json too
    (folder / "tokenizer_config.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    processor = json.loads((source / "processor_config.json").read_text(encoding="utf-8"))
    (folder / "preprocessor_config.json").write_text(json.dumps(processor["feature_extractor"]))
    (folder / "ready").touch()


def prepare_base(folder: Path) -> None:
    """The model that the project uses now, in its original form."""
    from huggingface_hub import snapshot_download
    model = MODELS[BASELINE_MODEL]
    if not (folder / "ready").is_file():
        old_format(Path(snapshot_download(model.repo, revision=model.revision,
                                          allow_patterns=["*.json", "*.safetensors"])), folder)


def prepare(root: Path, output: Path) -> dict:
    (output / "audio").mkdir(parents=True, exist_ok=True)
    writer = Writer(output, NoiseMaker(root, "dev"), test_sentences())
    for clip in synthetic_rows("train"):
        writer.add("train", "mixed", *clip)
    for number, clip in enumerate(synthetic_rows("test")):
        if number < SYNTHETIC_VAL:
            writer.add("val", "mixed", *clip)
    for kind, config in data.FLEURS_SETS.items():
        val_sentences = set()
        for number, clip in enumerate(fleurs_train(root, config, FLEURS_TRAIN + FLEURS_VAL)):
            sentence = " ".join(normalize(clip[1]))
            if number < FLEURS_VAL:
                val_sentences.add(sentence)
            # several people read the same sentence: it stays on one side
            writer.add("val" if sentence in val_sentences else "train", kind, *clip)
    writer.save()
    return {**{name: len(rows) for name, rows in writer.rows.items()}, "skipped": writer.skipped}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=Path("outputs/asr_validation"))
    p.add_argument("--output", type=Path, default=Path("outputs/public_finetune"))
    p.add_argument("--base-only", action="store_true", help="only the model, no training speech")
    args = p.parse_args(argv)
    prepare_base(args.output / "base")
    if args.base_only:
        return
    if (args.output / "splits" / "test.csv").is_file():
        print(f"{args.output} is ready already")
        return
    print(prepare(args.root, args.output))


if __name__ == "__main__":
    main()
