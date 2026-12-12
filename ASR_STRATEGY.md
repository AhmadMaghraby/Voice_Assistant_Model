# Mixed-language ASR strategy

## Current behavior

The ASR wrapper now asks Faster-Whisper to transcribe, not translate. In automatic mode it enables Faster-Whisper's `multilingual` decoding and uses configurable 10-second decode windows. This gives the model more frequent language-token detection than one language selected for a whole VAD segment. Word timestamps are requested and retained where the backend supplies them. The raw decoder text is stored before exact terminology aliases are applied.

This is an experimental decoding strategy, not a verified accuracy improvement. The current interface still reports a single detected language and probability for the full `Transcript`; Faster-Whisper does not expose a reliable per-word language label. Fixed 10-second windows can split words or phrases, and short windows may make language detection less reliable. Set `AsrConfig.language_detection_window_s = None` to return to the backend's default windowing, or choose a supported fixed language with `language="ar"` or `language="en"`. Compare all settings on held-out Egyptian Arabic, English, and code-switched recordings before selecting a production default.

An actual two-second all-zero buffer produced the text `You` with a high no-speech probability and low word probability in the `small` model. The wrapper keeps that raw hypothesis but marks it uncertain and exposes the no-speech probability; consumers should not treat uncertain text as an action. This is a single silence smoke test, not a benchmark.

## Strategies considered

| Strategy | What it provides | Limitation for this engine |
|---|---|---|
| Force `ar` or `en` for a VAD segment | Predictable decode prompt; already supported | A single choice can bias the other language in a mixed sentence. |
| Faster-Whisper automatic multilingual decoding | Detects language for decode windows and supports word timestamps | It does not guarantee language switching at each word; window boundaries can affect recognition. |
| WhisperX alignment | Adds word-level timing/alignment for supported languages | Alignment does not fix recognition or identify the language of each word; Arabic aligner support and setup need separate verification. |
| SeamlessM4T ASR | Open multilingual speech recognition with additional translation tasks | Larger stack and source-language/task setup; translation modes are unsuitable when preserving the speaker's wording is required. The official project notes fairseq2 packaging constraints on Windows. |
| Omnilingual ASR | Broad language coverage with optional target-language guidance | Broad language coverage alone does not establish Egyptian Arabic-English code-switch quality, timing, or Windows integration. |

The implementation keeps Faster-Whisper because it is already integrated and provides transcription mode, language detection, configurable decode windows, and timestamps. Alternative engines remain evaluation candidates. No words are translated or paraphrased by this pipeline.

## References

- [Faster-Whisper transcription options and word timestamps](https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/transcribe.py)
- [OpenAI Whisper transcription and language/task options](https://github.com/openai/whisper/blob/main/whisper/transcribe.py)
- [WhisperX project and alignment scope](https://github.com/m-bain/whisperX)
- [Meta Seamless Communication project and platform notes](https://github.com/facebookresearch/seamless_communication)
- [Meta Omnilingual ASR project](https://github.com/facebookresearch/omnilingual-asr)
