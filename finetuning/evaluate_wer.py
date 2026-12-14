"""WER and CER on the test split: base model, fine-tuned adapter, converted model.

    python -m finetuning.evaluate_wer --data data/finetune --adapter outputs/lora/adapter
    python -m finetuning.evaluate_wer --data data/finetune --skip-base --converted outputs/converted

"critical WER" counts only the words that can change an action: tool names,
numbers and negation. The converted model runs through WhisperAsr, exactly as in
the project. Every model also gets <output>/<name>.csv for model3_intent.eval_transcripts.
"""
import argparse
import csv
import sys
from pathlib import Path

from model2_asr.aliases import apply_aliases, load_aliases
from model2_asr.evaluate import edit_distance, normalize
from model3_intent.evaluate import load_examples
from model3_intent.normalize import normalize_text
from model3_intent.rules import detect_negation, load_negation, load_tools

from . import dataset
from .train_lora import BASE_MODEL, load_split

ALIASES = load_aliases()
TOOL_WORDS = {word for spelling in load_tools() for word in spelling}
NEGATION = load_negation()
NUMBER_WORDS = set(normalize_text(
    "واحد واحدة اتنين اثنين اثنان تلاتة ثلاثة اربعة خمسة ستة سبعة تمانية ثمانية تسعة عشرة "
    "one two three four five six seven eight nine ten").split())


# ---------------- scores; pairs are (reference, heard)

def words(text: str) -> list:
    return normalize(apply_aliases(text, ALIASES))


def critical_words(text: str) -> list:
    """Tool names, numbers and negation words, in order."""
    tokens = normalize_text(text).split()
    negations = {word for cue in detect_negation(tokens, NEGATION)[0] for word in cue.split()}
    return [t for t in tokens
            if t in TOOL_WORDS or t in NUMBER_WORDS or t.isdigit() or t in negations]


def error_rate(pairs: list, split) -> float:
    """Edits / reference length; nan when the references have nothing to count."""
    parts = [(split(reference), split(heard)) for reference, heard in pairs]
    total = sum(len(reference) for reference, _ in parts)
    return sum(edit_distance(r, h) for r, h in parts) / total if total else float("nan")


def word_error_rate(pairs: list) -> float:
    return error_rate(pairs, words)


def character_error_rate(pairs: list) -> float:
    return error_rate(pairs, lambda text: list(" ".join(words(text))))


def critical_error_rate(pairs: list) -> float:
    return error_rate(pairs, critical_words)


def format_table(results: dict) -> str:
    """results: {model name: pairs}"""
    lines = [f"{'model':12} {'sentences':>9} {'WER':>7} {'CER':>7} {'critical WER':>13} {'exact':>7}"]
    for name, pairs in results.items():
        exact = sum(words(r) == words(h) for r, h in pairs)
        lines.append(f"{name:12} {len(pairs):9} {word_error_rate(pairs):7.1%} "
                     f"{character_error_rate(pairs):7.1%} {critical_error_rate(pairs):13.1%} "
                     f"{exact:3}/{len(pairs)}")
    return "\n".join(lines)


def write_transcripts(path: Path, pairs: list, uncertain: list) -> int:
    """CSV for model3_intent.eval_transcripts; returns how many sentences have no intent label."""
    labels = {normalize_text(text): (intent, tool or "-", "yes" if negated else "no")
              for text, intent, tool, negated in load_examples()}
    path.parent.mkdir(parents=True, exist_ok=True)
    unlabeled = 0
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["reference_text", "whisper_text", "intent", "tool", "negated", "uncertain"])
        for (reference, heard), unsure in zip(pairs, uncertain):
            label = labels.get(normalize_text(reference))
            if label is None:
                unlabeled += 1
                continue
            writer.writerow([reference, heard, *label, "yes" if unsure else "no"])
    return unlabeled


# ---------------- models: each returns a function audio -> (text, uncertain)

def transformers_model(base: str, adapter=None):
    """The model before export. It has no "uncertain" flag, so that is always False."""
    import torch
    from transformers import AutoTokenizer, WhisperFeatureExtractor, WhisperForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    extractor = WhisperFeatureExtractor.from_pretrained(base)
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = WhisperForConditionalGeneration.from_pretrained(base, torch_dtype=dtype)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    model.to(device).eval()

    def transcribe(audio):
        features = extractor(audio, sampling_rate=dataset.SAMPLE_RATE, return_tensors="pt").input_features
        with torch.no_grad():
            tokens = model.generate(features.to(device, dtype), task="transcribe", num_beams=5,
                                    max_new_tokens=128)
        return tokenizer.batch_decode(tokens, skip_special_tokens=True)[0].strip(), False
    return transcribe


def converted_model(folder: str):
    """The exported int8 model with the project's own settings (CPU)."""
    from model2_asr import AsrConfig, WhisperAsr
    from shared.contracts import SpeechSegment

    asr = WhisperAsr(AsrConfig(model_path=folder))

    def transcribe(audio):
        end_ms = len(audio) * 1000 // dataset.SAMPLE_RATE
        transcript = asr.transcribe(SpeechSegment(id=0, start_ms=0, end_ms=end_ms, audio=audio))
        return transcript.text, transcript.uncertain
    return transcribe


def evaluate_model(transcribe, data: Path, rows: list) -> tuple:
    """([(reference, heard)], [uncertain])"""
    from shared.audio import load_audio
    heard = [transcribe(load_audio(str(data / row["file"]))) for row in rows]
    return [(row["text"], text) for row, (text, _) in zip(rows, heard)], [u for _, u in heard]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=dataset.DEFAULT_FOLDER)
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--base", default=BASE_MODEL)
    p.add_argument("--skip-base", action="store_true")
    p.add_argument("--adapter", type=Path, help="LoRA adapter folder from train_lora")
    p.add_argument("--converted", help="folder from export_ctranslate2")
    p.add_argument("--output", type=Path, default=Path("outputs/wer"))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        rows = load_split(args.data, args.split)
    except ValueError as error:
        raise SystemExit(str(error))
    if not rows:
        raise SystemExit(f"the {args.split} split has no recordings")
    models = {}
    if not args.skip_base:
        models["base"] = lambda: transformers_model(args.base)
    if args.adapter:
        models["fine-tuned"] = lambda: transformers_model(args.base, args.adapter)
    if args.converted:
        models["converted"] = lambda: converted_model(args.converted)
    if not models:
        raise SystemExit("nothing to evaluate: give --adapter or --converted, or drop --skip-base")

    results = {}
    for name, load in models.items():
        print(f"evaluating {name} on {len(rows)} recordings...", flush=True)
        results[name], uncertain = evaluate_model(load(), args.data, rows)
        path = args.output / f"{name}.csv"
        unlabeled = write_transcripts(path, results[name], uncertain)
        print(f"transcripts: {path}" + (f" ({unlabeled} without an intent label left out)"
                                        if unlabeled else ""))
    print("\n" + format_table(results))


if __name__ == "__main__":
    main()
