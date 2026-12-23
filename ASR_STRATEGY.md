# Mixed-language ASR strategy

## Current behavior

The ASR wrapper now asks Faster-Whisper to transcribe, not translate. In automatic mode it detects the language once per VAD segment, keeps the more likely of Arabic and English, and transcribes with that language forced. Faster-Whisper's own `multilingual` decoding is not used: it can switch to any language, and it decoded 6 of 20 recorded commands as Icelandic, German, Kazakh, or Hebrew. Word timestamps are requested and retained where the backend supplies them. The raw decoder text is stored before exact terminology aliases are applied.

These measurements were made before the restriction to Arabic and English. On small samples (15 clips per set, Egyptian turbo model), 10-second windows were worse and slower than one 30-second window: WER 9.5% against 4.6% on English, 16.2% against 12.1% on Modern Standard Arabic, and 28.8% against 28.0% on Egyptian mixed with English. Forcing `language="ar"` raised the English WER to 58%, so the default stays `auto`.

`model2_asr/one_pass.py` reuses the encoder output of the language detection for the transcription. That halves the time in `auto` (about 72 s to 37 s per command) without changing the text. Encoding less than 30 s was faster still, but the WER on recorded commands rose from 51% to 60% (10 s of padding) and 99% (5 s), so it is not used.

The current interface still reports a single detected language and probability for the full `Transcript`; Faster-Whisper does not expose a reliable per-word language label. Fixed 10-second windows can split words or phrases. Keep `AsrConfig.language_detection_window_s = None` for the backend's default windowing, or choose a supported fixed language with `language="ar"` or `language="en"`. Compare all settings on held-out Egyptian Arabic, English, and code-switched recordings before selecting a production default.

An actual two-second all-zero buffer produced the text `You` with a high no-speech probability and low word probability in the `small` model. The wrapper keeps that raw hypothesis but marks it uncertain and exposes the no-speech probability; consumers should not treat uncertain text as an action. This is a single silence smoke test, not a benchmark.

## Strategies considered

| Strategy | What it provides | Limitation for this engine |
|---|---|---|
| Force `ar` or `en` for a VAD segment | Predictable decode prompt; already supported | A single choice can bias the other language in a mixed sentence. |
| Faster-Whisper automatic multilingual decoding | Detects language for decode windows and supports word timestamps | It cannot be limited to Arabic and English. It does not guarantee language switching at each word; window boundaries can affect recognition. |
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
