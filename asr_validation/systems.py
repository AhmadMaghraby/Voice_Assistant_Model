"""The things that are compared: ASR models, decoding, VAD settings and noise reduction."""
import json
import platform
import shutil
import stat
import subprocess
import tempfile
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from shared.audio import convert_audio, load_audio
from shared.contracts import SAMPLE_RATE, SpeechSegment

BASELINE_MODEL = "egyptian-turbo"  # the project default


@dataclass(frozen=True)
class Source:
    family: str  # whisper, cohere or qwen
    repo: str
    revision: str
    license: str
    convert: bool = False  # a transformers Whisper that faster-whisper cannot read as it is


MODELS = {
    BASELINE_MODEL: Source("whisper", "mohammedaly22/whisper-large-v3-turbo-egyptian-code-switching",
                           "2d9f6140a9a4e340541a3183e1700bafb336fd75", "MIT", convert=True),
    "large-v3-turbo": Source("whisper", "large-v3-turbo", "", "MIT"),
    "large-v3": Source("whisper", "large-v3", "", "MIT"),
    "dialectal-large-v3": Source("whisper", "oddadmix/whisper-large-v3-arabic-dialectal-v2",
                                 "540fc225947aae2c0e990f05374f5f18d0a95066", "Apache-2.0", convert=True),
    "cohere-2": Source("cohere", "CohereLabs/cohere-transcribe-2.0",
                       "e7a14c47621a0b2f905fe22e42f601ac0e218201", "Apache-2.0"),
    "cohere-2-nano": Source("cohere", "CohereLabs/cohere-transcribe-2.0-nano",
                            "d99838e261282b5198596c33d7a106ca66230ff0", "Apache-2.0"),
    "qwen3-asr-1.7b": Source("qwen", "Qwen/Qwen3-ASR-1.7B-hf",
                             "bcd2b5b7f32b480ab5790554cfa8347f246a14f3", "Apache-2.0"),
}
DECODING = {
    "whisper": [{"beam_size": 1}, {"beam_size": 10},
                {"repetition_penalty": 1.0, "no_repeat_ngram_size": 0}],
    "cohere": [{"language": "ar"}, {"num_beams": 5}],
    "qwen": [{"language": "ar"}, {"num_beams": 5}],
}
VAD = [{"threshold": 0.35}, {"pre_roll_ms": 500}, {"min_silence_ms": 1000},
       {"threshold": 0.35, "pre_roll_ms": 500, "min_silence_ms": 1000}]


@dataclass(frozen=True)
class System:
    model: str = BASELINE_MODEL  # a MODELS name, a folder of a converted Whisper, or "" for VAD only
    decoding: dict = field(default_factory=dict)
    vad: dict = field(default_factory=dict)
    denoise: str = "none"

    @property
    def name(self) -> str:
        parts = [Path(self.model).name or "vad-only"]
        parts += [f"{key}={value}" for part in (self.decoding, self.vad)
                  for key, value in sorted(part.items())]
        return " ".join(parts + ([self.denoise] if self.denoise != "none" else []))

    @property
    def family(self) -> str:
        return MODELS[self.model].family if self.model in MODELS else "whisper"

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


# ---------------- ASR: each returns a function audio -> text

def cuda() -> bool:
    import torch
    return torch.cuda.is_available()


def converted(root: Path, name: str, source: Source) -> str:
    """Folder that faster-whisper can read, made once."""
    folder = root / "models" / name
    if (folder / "done").is_file():
        return str(folder)
    from ctranslate2.converters import TransformersConverter
    from huggingface_hub import snapshot_download
    from transformers import WhisperTokenizerFast

    raw = Path(snapshot_download(source.repo, revision=source.revision,
                                 allow_patterns=["*.json", "*.txt", "*.safetensors"]))
    TransformersConverter(str(raw), load_as_float16=True, low_cpu_mem_usage=True).convert(
        str(folder), quantization="float16" if cuda() else "int8", force=True)
    if (raw / "tokenizer.json").is_file():
        shutil.copy(raw / "tokenizer.json", folder)
    else:
        WhisperTokenizerFast.from_pretrained(str(raw)).backend_tokenizer.save(
            str(folder / "tokenizer.json"))
    if (raw / "preprocessor_config.json").is_file():
        shutil.copy(raw / "preprocessor_config.json", folder)
    else:
        processor = json.loads((raw / "processor_config.json").read_text(encoding="utf-8"))
        (folder / "preprocessor_config.json").write_text(json.dumps(processor["feature_extractor"]))
    (folder / "done").touch()
    return str(folder)


def whisper(root: Path, system: System):
    """Through the project's own WhisperAsr, so its language rule and settings are tested too."""
    from model2_asr import AsrConfig, WhisperAsr
    source = MODELS.get(system.model)
    path = system.model if source is None else (
        converted(root, system.model, source) if source.convert else None)
    asr = WhisperAsr(AsrConfig(
        model=source.repo if source else system.model, model_path=path,
        device="cuda" if cuda() else "cpu", compute_type="float16" if cuda() else "int8",
        **system.decoding))

    def transcribe(audio: np.ndarray) -> str:
        end_ms = len(audio) * 1000 // SAMPLE_RATE
        return asr.transcribe(SpeechSegment(0, 0, end_ms, audio)).text
    return transcribe


def load_transformers(source: Source, loader):
    import torch
    from transformers import AutoProcessor
    # float32 on an older GPU: it has no real bfloat16, and float16 can overflow
    modern = cuda() and torch.cuda.is_bf16_supported(including_emulation=False)
    model = loader.from_pretrained(source.repo, revision=source.revision,
                                   dtype=torch.bfloat16 if modern else torch.float32)
    return (AutoProcessor.from_pretrained(source.repo, revision=source.revision),
            model.to("cuda" if cuda() else "cpu").eval())


def cohere(root: Path, system: System):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq
    processor, model = load_transformers(MODELS[system.model], AutoModelForSpeechSeq2Seq)
    options = dict(system.decoding)
    language = options.pop("language", None)  # None: the model decides

    def transcribe(audio: np.ndarray) -> str:
        inputs = processor.apply_transcription_request(audio, language=language)
        chunks = inputs["audio_chunk_index"]
        with torch.inference_mode():
            tokens = model.generate(**inputs.to(model.device, dtype=model.dtype), **options)
        return processor.decode(tokens, skip_special_tokens=True, audio_chunk_index=chunks)[0]
    return transcribe


def qwen(root: Path, system: System):
    import torch
    from transformers import AutoModelForMultimodalLM
    processor, model = load_transformers(MODELS[system.model], AutoModelForMultimodalLM)
    options = dict(system.decoding)
    language = options.pop("language", None)

    def transcribe(audio: np.ndarray) -> str:
        inputs = processor.apply_transcription_request(audio=audio, language=language)
        inputs = inputs.to(model.device, model.dtype)
        with torch.inference_mode():
            tokens = model.generate(**inputs, max_new_tokens=256, **options)
        tokens = tokens[:, inputs["input_ids"].shape[1]:]
        return processor.decode(tokens, return_format="transcription_only")[0]
    return transcribe


def load_asr(root: Path, system: System):
    if not system.model:
        return lambda audio: ""
    return {"whisper": whisper, "cohere": cohere, "qwen": qwen}[system.family](root, system)


# ---------------- noise reduction: list of audio -> list of audio

DEEP_FILTER_URL = ("https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/"
                   "deep-filter-0.5.6-x86_64-{}")  # MIT / Apache-2.0
DEEP_FILTER_RATE = 48000
DEEP_FILTER_PEAK = 0.5  # it erases quiet speech, so every recording gets the same level first


def noisereduce(stationary: bool):
    def apply(audios: list) -> list:
        from noisereduce import reduce_noise
        return [reduce_noise(y=a, sr=SAMPLE_RATE, stationary=stationary).astype(np.float32)
                for a in audios]
    return apply


def deep_filter_program(root: Path) -> Path:
    windows = platform.system() == "Windows"
    program = root / "tools" / ("deep-filter.exe" if windows else "deep-filter")
    if not program.is_file():
        program.parent.mkdir(parents=True, exist_ok=True)
        url = DEEP_FILTER_URL.format("pc-windows-msvc.exe" if windows else "unknown-linux-musl")
        temporary = program.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=120) as source, temporary.open("wb") as out:
            shutil.copyfileobj(source, out, 1 << 20)
        temporary.replace(program)
        program.chmod(program.stat().st_mode | stat.S_IEXEC)
    return program


def deep_filter(root: Path):
    def apply(audios: list) -> list:
        import soundfile as sf
        with tempfile.TemporaryDirectory() as folder:
            files = [Path(folder) / f"{i}.wav" for i in range(len(audios))]
            for path, audio in zip(files, audios):
                audio = audio * (DEEP_FILTER_PEAK / max(np.abs(audio).max(), 1e-6))
                sf.write(path, convert_audio(audio, SAMPLE_RATE, DEEP_FILTER_RATE), DEEP_FILTER_RATE)
            out = Path(folder) / "out"
            for start in range(0, len(files), 50):  # Windows limits the length of a command
                subprocess.run([str(deep_filter_program(root)), "-D", "-o", str(out),
                                *map(str, files[start:start + 50])], check=True, capture_output=True)
            return [fit(load_audio(str(out / path.name)), len(audio))
                    for path, audio in zip(files, audios)]
    return apply


def fit(audio: np.ndarray, length: int) -> np.ndarray:
    return np.pad(audio[:length], (0, max(0, length - len(audio))))


DENOISERS = ("noisereduce", "noisereduce-stationary", "deepfilternet")


def load_denoiser(root: Path, name: str):
    return {"none": lambda audios: audios, "noisereduce": noisereduce(False),
            "noisereduce-stationary": noisereduce(True), "deepfilternet": deep_filter(root)}[name]
