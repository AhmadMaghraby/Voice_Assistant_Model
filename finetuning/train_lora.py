"""LoRA fine-tuning of Whisper on the recorded commands. Needs a GPU (Kaggle or Colab).

    pip install "transformers==4.57.1" "peft==0.17.1" "accelerate==1.10.1" soundfile soxr
    python -m finetuning.train_lora --data data/finetune --output outputs/lora

Reads <data>/splits/{train,val,test}.csv written by finetuning.split (test only to
check that nothing leaks). Saves the best LoRA adapter in <output>/adapter.
torch, transformers and peft are imported only when training starts.
"""
import argparse
import csv
import json
import os
from pathlib import Path

from . import dataset

BASE_MODEL = "openai/whisper-large-v3-turbo"  # the original of the faster-whisper model we use
# Mixed Egyptian/English is taught as Arabic, because "auto" often takes it for English.
LANGUAGES = {"mixed": "arabic", "msa": "arabic", "english": "english"}


# ---------------- data

def load_split(folder: Path, name: str) -> list:
    """Rows of <folder>/splits/<name>.csv; every audio file must exist."""
    path = folder / "splits" / f"{name}.csv"
    if not path.is_file():
        raise ValueError(f"{path} not found, run: python -m finetuning.split")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row["type"] not in LANGUAGES or not row["text"].strip():
            raise ValueError(f"{path.name}: bad type or empty text: {row}")
        if not (folder / row["file"]).is_file():
            raise ValueError(f"{path.name}: audio file is missing: {row['file']}")
    return rows


def check_splits(splits: dict) -> None:
    """Training on a test voice or a test sentence would make the results meaningless."""
    if not splits["train"] or not splits["val"]:
        raise ValueError("train and val both need recordings")
    owner = {}
    for name, rows in splits.items():
        for speaker in {row["speaker"] for row in rows}:
            if speaker in owner:
                raise ValueError(f"speaker {speaker} is in both {owner[speaker]} and {name}")
            owner[speaker] = name
    test_texts = {dataset.same_text_key(row["text"]) for row in splits.get("test", [])}
    for name in ("train", "val"):
        leaked = [r["text"] for r in splits[name] if dataset.same_text_key(r["text"]) in test_texts]
        if leaked:
            raise ValueError(f"test sentence in {name}: {leaked[0]}")


class SpeechDataset:
    """One row -> log-mel features and label tokens (a torch map-style dataset)."""

    def __init__(self, folder: Path, rows: list, feature_extractor, tokenizer):
        self.folder, self.rows = folder, rows
        self.feature_extractor, self.tokenizer = feature_extractor, tokenizer

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        from shared.audio import load_audio
        row = self.rows[index]
        audio = load_audio(str(self.folder / row["file"]))
        features = self.feature_extractor(audio, sampling_rate=dataset.SAMPLE_RATE).input_features[0]
        self.tokenizer.set_prefix_tokens(language=LANGUAGES[row["type"]], task="transcribe")
        return {"input_features": features, "labels": self.tokenizer(row["text"]).input_ids}


def pad_labels(labels: list) -> list:
    """Same length for the batch; -100 is ignored by the loss.

    The first token (start of transcript) is dropped: the model adds it itself.
    """
    labels = [ids[1:] for ids in labels]
    longest = max(len(ids) for ids in labels)
    return [ids + [-100] * (longest - len(ids)) for ids in labels]


def collate(items: list) -> dict:
    import numpy as np
    import torch
    return {"input_features": torch.from_numpy(np.stack([i["input_features"] for i in items])),
            "labels": torch.tensor(pad_labels([i["labels"] for i in items]))}


# ---------------- training

def train(args, splits: dict) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Kaggle gives two GPUs; one is simpler and enough
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoTokenizer, EarlyStoppingCallback, Seq2SeqTrainer,
                              Seq2SeqTrainingArguments, WhisperFeatureExtractor,
                              WhisperForConditionalGeneration, set_seed)

    from .evaluate_wer import word_error_rate

    if not torch.cuda.is_available():
        raise SystemExit("no GPU: turn on a GPU accelerator in the Kaggle notebook settings")
    set_seed(args.seed)
    extractor = WhisperFeatureExtractor.from_pretrained(args.base)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = WhisperForConditionalGeneration.from_pretrained(args.base, torch_dtype=torch.float32)
    model.generation_config.language = None  # detect the language, like AsrConfig.language="auto"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    if args.augment:  # SpecAugment: hides random time and frequency bands
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = 0.05
        model.config.mask_feature_prob = 0.05
    else:
        model.config.apply_spec_augment = False
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank,
                                             lora_dropout=0.05, target_modules=["q_proj", "v_proj"]))
    model.print_trainable_parameters()

    def metrics(prediction):
        tokens, labels = prediction.predictions, prediction.label_ids
        tokens = [[t for t in ids if t >= 0] for ids in tokens]
        labels = [[t for t in ids if t >= 0] for ids in labels]
        heard = tokenizer.batch_decode(tokens, skip_special_tokens=True)
        said = tokenizer.batch_decode(labels, skip_special_tokens=True)
        return {"wer": word_error_rate(list(zip(said, heard)))}

    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=str(args.output / "checkpoints"),
            per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
            learning_rate=args.learning_rate, warmup_ratio=0.1, num_train_epochs=args.epochs,
            fp16=True, eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
            load_best_model_at_end=True, metric_for_best_model="wer", greater_is_better=False,
            predict_with_generate=True, generation_max_length=128, logging_steps=10,
            remove_unused_columns=False, label_names=["labels"],  # both needed with PEFT
            seed=args.seed, data_seed=args.seed, report_to="none"),
        train_dataset=SpeechDataset(args.data, splits["train"], extractor, tokenizer),
        eval_dataset=SpeechDataset(args.data, splits["val"], extractor, tokenizer),
        data_collator=collate, compute_metrics=metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)])
    trainer.train(resume_from_checkpoint=args.resume)

    model.save_pretrained(args.output / "adapter")  # the best epoch, already loaded back
    info = {"base": args.base, "seed": args.seed, "rank": args.rank, "augment": args.augment,
            "best_val_wer": trainer.state.best_metric,
            "recordings": {name: len(rows) for name, rows in splits.items()},
            "speakers": {name: sorted({r["speaker"] for r in rows}) for name, rows in splits.items()}}
    (args.output / "training.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"best val WER {trainer.state.best_metric:.1%}, adapter saved in {args.output / 'adapter'}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=dataset.DEFAULT_FOLDER)
    p.add_argument("--output", type=Path, default=Path("outputs/lora"))
    p.add_argument("--base", default=BASE_MODEL)
    p.add_argument("--epochs", type=int, default=20, help="most epochs; early stopping ends sooner")
    p.add_argument("--patience", type=int, default=3, help="epochs without a better val WER")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16, help="LoRA size")
    p.add_argument("--augment", action="store_true", help="light SpecAugment (off by default)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        splits = {name: load_split(args.data, name) for name in dataset.SPLITS}
        check_splits(splits)
    except ValueError as error:
        raise SystemExit(str(error))
    print({name: len(rows) for name, rows in splits.items()})
    train(args, splits)


if __name__ == "__main__":
    main()
