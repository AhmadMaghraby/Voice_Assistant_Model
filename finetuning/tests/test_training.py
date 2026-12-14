"""Data loading, split checks, scores and command lines. No GPU, no models."""
import ast
import csv
import json
import math
import shlex
from pathlib import Path

import numpy as np
import pytest

from finetuning import dataset, evaluate_wer, export_ctranslate2, train_lora

AUDIO = (0.3 * np.sin(np.linspace(0, 2000, 16000))).astype(np.float32)
NOTEBOOK = Path(train_lora.__file__).with_name("kaggle_train.ipynb")


def row(speaker, number, text, kind="mixed"):
    return {"file": dataset.file_name(speaker, number), "speaker": speaker, "type": kind, "text": text}


def write_split(folder, name, rows):
    (folder / "splits").mkdir(exist_ok=True)
    with (folder / "splits" / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=dataset.FIELDS)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def data(tmp_path):
    for name, speaker, number, text in (("train", "spk01", 1, "هات الـ clamp"),
                                        ("val", "spk03", 1, "هات الـ clamp"),
                                        ("test", "spk02", 1001, "محتاج clamp تاني")):
        dataset.save_recording(tmp_path, speaker, (number, "mixed", text), AUDIO)
        write_split(tmp_path, name, [row(speaker, number, text)])
    return tmp_path


# ---- splits

def test_load_split_reads_what_split_writes(data):
    assert train_lora.load_split(data, "train") == [row("spk01", 1, "هات الـ clamp")]


def test_load_split_refuses_broken_data(data):
    with pytest.raises(ValueError, match="finetuning.split"):
        train_lora.load_split(data / "nothing", "train")
    for bad, message in ((row("spk09", 1, "x"), "audio file is missing"),
                         (row("spk01", 1, " "), "empty text"),
                         (row("spk01", 1, "x", kind="french"), "bad type")):
        write_split(data, "train", [bad])
        with pytest.raises(ValueError, match=message):
            train_lora.load_split(data, "train")


def test_good_splits_pass(data):
    train_lora.check_splits({name: train_lora.load_split(data, name) for name in dataset.SPLITS})


@pytest.mark.parametrize("train,val,test,message", [
    ([row("a", 1, "x")], [row("a", 2, "y")], [], "speaker a is in both train and val"),
    ([row("a", 1, "x")], [row("b", 1, "x")], [row("a", 1001, "z")], "speaker a is in both"),
    ([row("a", 1, "Stop.")], [row("b", 1, "x")], [row("c", 1001, "stop")], "test sentence in train"),
    ([row("a", 1, "x")], [], [], "train and val both need recordings"),
])
def test_leaks_stop_the_training(train, val, test, message):
    with pytest.raises(ValueError, match=message):
        train_lora.check_splits({"train": train, "val": val, "test": test})


# ---- model input

class FakeTokenizer:
    def set_prefix_tokens(self, language, task):
        self.language = language

    def __call__(self, text):
        return type("Tokens", (), {"input_ids": [0, {"arabic": 1, "english": 2}[self.language], 9]})


def test_dataset_item_uses_the_language_of_the_sentence(data):
    def extractor(audio, sampling_rate):
        assert len(audio) == 16000 and sampling_rate == 16000
        return type("Features", (), {"input_features": [audio[:4]]})

    rows = [row("spk01", 1, "هات الـ clamp"), row("spk01", 1, "Stop", kind="english")]
    items = train_lora.SpeechDataset(data, rows, extractor, FakeTokenizer())
    assert len(items) == 2
    assert [items[i]["labels"][1] for i in (0, 1)] == [1, 2]  # mixed is taught as Arabic


def test_labels_are_padded_and_lose_the_start_token():
    assert train_lora.pad_labels([[0, 1, 2], [0, 3]]) == [[1, 2], [3, -100]]


# ---- scores

def test_wer_and_cer():
    assert evaluate_wer.word_error_rate([("هات الـ clamp", "هات clamp")]) == pytest.approx(1 / 3)
    assert evaluate_wer.word_error_rate([("Stop the alert", "stop the alert.")]) == 0
    assert evaluate_wer.character_error_rate([("abcd", "abxd")]) == 0.25


def test_wer_uses_the_asr_aliases():
    assert evaluate_wer.word_error_rate([("هات الـ clamp", "هات الكلامب")]) == 0


def test_critical_words_are_tools_numbers_and_negation():
    assert evaluate_wer.critical_words("مش عايز scalpel دلوقتي") == ["مش", "scalpel"]
    assert evaluate_wer.critical_words("Do not count five clamps") == ["do", "not", "five", "clamps"]
    assert evaluate_wer.critical_words("متشيلش المشرط") == ["متشيلش", "المشرط"]
    assert evaluate_wer.critical_words("أخد الدوا ولا لأ") == []  # "or not" is not a negation


def test_critical_wer_ignores_harmless_words_only():
    harmless = [("مش عايز scalpel دلوقتي", "مش عاوز scalpel")]
    dangerous = [("مش عايز scalpel دلوقتي", "عايز scalpel دلوقتي")]
    assert evaluate_wer.critical_error_rate(harmless) == 0
    assert evaluate_wer.critical_error_rate(dangerous) == 0.5
    assert math.isnan(evaluate_wer.critical_error_rate([("hello", "hello")]))


def test_evaluation_end_to_end_with_a_fake_model(data, monkeypatch, capsys):
    from model3_intent.eval_transcripts import load_transcripts
    write_split(data, "test", [row("spk02", 1001, "مش عايز scalpel دلوقتي"),
                               row("spk02", 1001, "جملة من غير نية")])
    monkeypatch.setattr(evaluate_wer, "transformers_model",
                        lambda base, adapter=None: lambda audio: ("عايز scalpel" if adapter is None
                                                                  else "مش عايز scalpel دلوقتي", False))
    evaluate_wer.main(["--data", str(data), "--adapter", "x", "--output", str(data / "wer")])
    output = capsys.readouterr().out
    assert "critical WER" in output and "1 without an intent label" in output
    rows = load_transcripts(data / "wer" / "base.csv")
    assert [(r["heard"], r["intent"], r["negated"]) for r in rows] == [("عايز scalpel", "request_tool", True)]


# ---- command lines

def test_export_refuses_before_loading_anything(tmp_path):
    with pytest.raises(SystemExit, match="no LoRA adapter"):
        export_ctranslate2.main(["--adapter", str(tmp_path)])
    (tmp_path / "adapter_config.json").write_text("{}")
    with pytest.raises(SystemExit, match="already exists"):
        export_ctranslate2.main(["--adapter", str(tmp_path), "--output", str(tmp_path)])


def test_notebook_is_valid_and_its_commands_exist():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    modules = {"finetuning.train_lora": train_lora, "finetuning.evaluate_wer": evaluate_wer,
               "finetuning.export_ctranslate2": export_ctranslate2}
    used = set()
    for cell in (c for c in cells if c["cell_type"] == "code"):
        lines = "".join(cell["source"]).splitlines()
        ast.parse("\n".join(line for line in lines if not line.startswith(("!", "%"))))
        for line in lines:
            if line.startswith("!python -m finetuning."):
                _, _, module, *arguments = shlex.split(line[1:])
                modules[module].parse_args(arguments)  # unknown options raise SystemExit
                used.add(module)
    assert used == set(modules)
