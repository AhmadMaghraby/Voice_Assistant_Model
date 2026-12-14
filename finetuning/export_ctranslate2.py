"""Merge the LoRA adapter into Whisper and convert it for faster-whisper (int8).

    pip install "transformers==4.57.1" "peft==0.17.1" "ctranslate2==4.9.1"
    python -m finetuning.export_ctranslate2 --adapter outputs/lora/adapter --output outputs/converted

Use the result with AsrConfig(model_path="outputs/converted").
"""
import argparse
import tempfile
from pathlib import Path

from .train_lora import BASE_MODEL

TOKENIZER_FILES = ["tokenizer.json", "preprocessor_config.json"]  # faster-whisper needs both


def merge(base: str, adapter: Path, folder: Path) -> None:
    """Write a normal Whisper model with the adapter inside it."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, WhisperFeatureExtractor, WhisperForConditionalGeneration

    model = WhisperForConditionalGeneration.from_pretrained(base, torch_dtype=torch.float16)
    PeftModel.from_pretrained(model, str(adapter)).merge_and_unload().save_pretrained(folder)
    AutoTokenizer.from_pretrained(base).save_pretrained(folder)
    WhisperFeatureExtractor.from_pretrained(base).save_pretrained(folder)


def convert(merged: Path, output: Path, quantization: str) -> None:
    from ctranslate2.converters import TransformersConverter
    TransformersConverter(str(merged), copy_files=TOKENIZER_FILES).convert(
        str(output), quantization=quantization)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("outputs/converted"))
    p.add_argument("--base", default=BASE_MODEL)
    p.add_argument("--quantization", default="int8")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not (args.adapter / "adapter_config.json").is_file():
        raise SystemExit(f"no LoRA adapter in {args.adapter}")
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists, choose another --output")
    with tempfile.TemporaryDirectory() as folder:
        merge(args.base, args.adapter, Path(folder))
        convert(Path(folder), args.output, args.quantization)
    from model2_asr import AsrConfig
    from model2_asr.whisper_asr import model_source
    model_source(AsrConfig(model_path=str(args.output)))  # every needed file is there
    print(f"converted model: {args.output}")


if __name__ == "__main__":
    main()
