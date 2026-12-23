"""Public training data, without downloads."""
import json

import numpy as np

from finetuning import public_data
from finetuning.train_lora import check_splits, load_split
from shared.audio import load_audio
from shared.contracts import SAMPLE_RATE


class FakeNoise:
    def noise(self, kind, samples, key):
        return np.random.default_rng(0).normal(0, 0.1, samples)


def test_test_sentences_and_long_clips_are_left_out(tmp_path, monkeypatch):
    tone = np.sin(np.arange(SAMPLE_RATE) / 5).astype(np.float32) * 0.1
    synthetic = {"train": [("a", "المهندس عمل design جديد", tone), ("b", "محاضرة طويلة", np.tile(tone, 30)),
                           ("c", "خلصت الـ task بتاعتي النهارده", tone)],
                 "test": [("d", "الحساب اتقفل", tone)]}
    monkeypatch.setattr(public_data, "NoiseMaker", lambda root, split: FakeNoise())
    monkeypatch.setattr(public_data, "test_sentences",
                        lambda: [frozenset("خلصت ال task بتاعتي".split())])
    monkeypatch.setattr(public_data, "synthetic_rows", lambda part: synthetic[part])
    # the first FLEURS clip is for val, and another voice reads the same sentence
    monkeypatch.setattr(public_data, "FLEURS_VAL", 1)
    monkeypatch.setattr(public_data, "fleurs_train", lambda root, config, count: [
        (f"{config}1", f"first {config}", tone), (f"{config}2", f"First {config}!", tone),
        (f"{config}3", f"second {config}", tone)])
    assert public_data.prepare(tmp_path, tmp_path / "out") == {
        "train": 3, "val": 5, "test": 0, "skipped": 2}
    splits = {name: load_split(tmp_path / "out", name) for name in ("train", "val", "test")}
    check_splits(splits)
    clean, noisy = (load_audio(str(tmp_path / "out" / r["file"])) for r in splits["train"][:2])
    assert noisy.std() > clean.std()  # every second training clip has noise


def test_the_base_model_is_written_for_the_older_package(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "tokenizer_config.json").write_text('{"extra_special_tokens": ["<|ar|>"], "a": 1}')
    (source / "processor_config.json").write_text('{"feature_extractor": {"feature_size": 128}}')
    (source / "model.safetensors").write_bytes(b"weights")
    public_data.old_format(source, tmp_path / "base")
    read = lambda name: json.loads((tmp_path / "base" / name).read_text())
    assert read("tokenizer_config.json") == {"a": 1}
    assert read("preprocessor_config.json") == {"feature_size": 128}
    assert (tmp_path / "base" / "model.safetensors").read_bytes() == b"weights"
