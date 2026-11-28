"""Model 2: speech to text (Whisper)."""
from .whisper_asr import AsrConfig, WhisperAsr, load_terms

__all__ = ["AsrConfig", "WhisperAsr", "load_terms"]
