# Development environment

The checked and locked development environment is Windows x64 with CPython 3.13.3. The lock pins the complete dependency set in `requirements-lock-py313.txt`; the model packages may still download model weights on first inference.

From the repository root in PowerShell:

```powershell
py -3.13 --version
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-lock-py313.txt
.venv\Scripts\python.exe -m pytest -q
```

The suite also passes on Windows with CPython 3.12.6, installed from `model2_asr/requirements.txt` instead of the lock.

If `.venv` was created with another Python version, remove that generated directory and recreate it before installing packages. Do not copy `site-packages` between Python versions; packages with native extensions such as NumPy and CFFI are interpreter-specific.

For manual microphone smoke testing, run `python test_whisper_mic.py` from an interactive terminal. The script records for eight seconds and runs Silero VAD plus Faster-Whisper `small` on CPU through the full event pipeline. It is not part of the automated test suite.

The test suite uses fake VAD and ASR models for deterministic unit coverage. It does not download model weights, access a microphone, or measure recognition accuracy. For evaluation on actual recordings, follow `model2_asr/README.md` and retain verified reference transcripts.

The end-to-end Python API is `shared.pipeline.PerceptionPipeline`. Provide a VAD model and ASR implementation, then call `process_audio(...)` or `process_microphone(...)`; each returned `PerceptionEvent` is also sent to the optional `event_callback`. Reuse the same pipeline instance for a stable session ID; buffer-relative timestamps advance automatically, or can be set with `timestamp_offset_ms` to synchronize with an external clock. This is recording-buffer continuity; for live input use `process_stream(chunks)`, which keeps the VAD state between 512-sample chunks.

## Running the assistant

```powershell
python -m shared.assistant_pipeline --text
python -m shared.assistant_pipeline --wav recording.wav
python -m shared.assistant_pipeline --speaker tts --model-path outputs\converted
```

`--text` needs no models or microphone. The other two load Silero VAD and Whisper; a model that is not in the Hugging Face cache is downloaded on first use (about 1.6 GB), unless `--model-path` points to a local converted model. The default is the converted Egyptian model in `outputs/models/egyptian-turbo-int8`; without that folder a warning is shown and `large-v3-turbo` is used (see `model2_asr/README.md`). `--model large-v3-turbo` switches back. `Ctrl+C` stops, closes the microphone, and keeps the session log in `outputs/sessions/`. Spoken replies need the optional `pyttsx3` package; without it replies are printed.

`shared.microphone.EchoGuard` mutes the microphone while a spoken reply plays and for half a second after. Audio that was not listened to reaches `process_stream` as an `AudioGap`, which discards the unfinished sentence instead of joining its halves.

## Speech to intent as JSON

```powershell
python -m shared.intent_pipeline --wav recording.wav
```

Runs VAD, ASR and intent only, and prints one JSON object per sentence on stdout; messages go to stderr. Nothing is executed. Without `--wav` it listens to the microphone, and `--text` reads typed sentences from stdin. Act without asking only when `safe_to_act` is true.

## Checks before changing the intent rules

```powershell
python -m model3_intent.evaluate
python -m model3_intent.robustness
python -m model3_intent.eval_transcripts outputs\wer\converted.csv
```

The number to watch is WRONG ACTIONS: a confident wrong command. It must stay 0. The last command needs a CSV of real Whisper output, which `finetuning.evaluate_wer` writes.

## Latency

```powershell
python benchmark_latency.py --wav recording.wav
```

It never downloads anything: a stage whose model or voice is missing is printed as not measured.

Measured on 2026-12-12 on a Ryzen 7 PRO 2700U (`large-v3-turbo`, CPU int8, beam 5, language `auto`, synthetic English speech): about 67 s of ASR per 1-2 s command, 1.4 ms for intent and 0.01 ms for the assistant. Since 2026-12-23 `auto` encodes the audio once instead of twice, which takes about 36 s per command. Live use needs a GPU or a smaller model.

The current mixed-language decoding experiment and its tradeoffs are documented in `ASR_STRATEGY.md`.
