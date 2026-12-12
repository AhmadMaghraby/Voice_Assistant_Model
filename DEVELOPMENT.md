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

If `.venv` was created with another Python version, remove that generated directory and recreate it before installing packages. Do not copy `site-packages` between Python versions; packages with native extensions such as NumPy and CFFI are interpreter-specific.

For manual microphone smoke testing, run `python test_whisper_mic.py` from an interactive terminal. The script records for eight seconds and runs Silero VAD plus Faster-Whisper `small` on CPU through the full event pipeline. It is not part of the automated test suite.

The test suite uses fake VAD and ASR models for deterministic unit coverage. It does not download model weights, access a microphone, or measure recognition accuracy. For evaluation on actual recordings, follow `model2_asr/README.md` and retain verified reference transcripts.

The end-to-end Python API is `shared.pipeline.PerceptionPipeline`. Provide a VAD model and ASR implementation, then call `process_audio(...)` or `process_microphone(...)`; each returned `PerceptionEvent` is also sent to the optional `event_callback`. Reuse the same pipeline instance for a stable session ID; buffer-relative timestamps advance automatically, or can be set with `timestamp_offset_ms` to synchronize with an external clock. This is recording-buffer continuity; it does not yet retain VAD state across arbitrary streaming chunks.

The current mixed-language decoding experiment and its tradeoffs are documented in `ASR_STRATEGY.md`.
