"""Run the automated suite and/or a live microphone-to-transcript smoke test.

Examples (from the repository root)::

    .venv\\Scripts\\python.exe test_whisper_mic.py
    .venv\\Scripts\\python.exe test_whisper_mic.py --suite-only
    .venv\\Scripts\\python.exe test_whisper_mic.py --mic-only --duration 5 --model small

Importing this module does not load models, access a microphone, or run pytest.
"""

import argparse
import subprocess
import sys
import time


def run_suite():
    """Run all repository pytest tests using the current interpreter."""
    print("Running automated test suite: python -m pytest -q", flush=True)
    result = subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False)
    if result.returncode:
        print(f"Automated test suite failed (exit code {result.returncode}).")
        return False
    print("Automated test suite passed.")
    return True


def run_microphone(duration_s=4.0, model_name="small", device=None, compute_device="cpu",
                   vad_threshold=0.65):
    """Exercise microphone capture, VAD, ASR, and event formatting end to end."""
    from model1_vad.silero import SileroVad
    from model1_vad import VadConfig
    from model2_asr import AsrConfig, WhisperAsr
    from shared.pipeline import PerceptionPipeline

    print(f"Loading Silero VAD and Faster-Whisper ({model_name}, {compute_device})...", flush=True)
    asr = WhisperAsr(AsrConfig(model=model_name, device=compute_device,
                               compute_type="int8" if compute_device == "cpu" else "float16"))
    # A higher VAD threshold can reject quieter background speech. It cannot
    # separate two equally loud speakers; use headphones/close mic placement then.
    pipeline = PerceptionPipeline(SileroVad(), asr, vad_config=VadConfig(threshold=vad_threshold))

    print(f"\nSpeak naturally for {duration_s:g} seconds.")
    print("Try Egyptian Arabic, English, or a mix of both.")
    started = time.perf_counter()
    events = pipeline.process_microphone(duration_s, device=device)
    elapsed = time.perf_counter() - started

    print("\n--- PERCEPTION EVENTS ---")
    for event in events:
        print(f"[{event.timestamp_start:.2f}s - {event.timestamp_end:.2f}s] "
              f"language={event.detected_language} uncertain={event.uncertain}")
        print(f"  raw:        {event.raw_transcript}")
        print(f"  normalized: {event.normalized_transcript}")
        if event.uncertainty_reasons:
            print(f"  reasons:    {', '.join(event.uncertainty_reasons)}")
    if not events:
        print("No speech segments detected. Check the selected microphone and try again.")
    print(f"\nProcessed {len(events)} event(s) in {elapsed:.1f}s.")
    print("--- END ---")
    return events


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--suite-only", action="store_true",
                      help="run automated tests without opening the microphone")
    mode.add_argument("--mic-only", action="store_true",
                      help="run the live microphone test without pytest")
    parser.add_argument("--duration", type=float, default=8.0,
                        help="microphone recording length in seconds (default: 8)")
    parser.add_argument("--model", default="small",
                        help="Faster-Whisper model name or local model path (default: small)")
    parser.add_argument("--device", default=None,
                        help="input microphone device index/name; default selects system input")
    parser.add_argument("--compute-device", choices=("cpu", "cuda"), default="cpu",
                        help="ASR compute device (default: cpu)")
    parser.add_argument("--vad-threshold", type=float, default=0.65,
                        help="speech detection threshold 0-1; raise to reject quieter voices (default: 0.65)")
    args = parser.parse_args(argv)
    if args.duration <= 0:
        parser.error("--duration must be greater than zero")
    if not 0 <= args.vad_threshold <= 1:
        parser.error("--vad-threshold must be between 0 and 1")
    return args


def main(argv=None):
    args = parse_args(argv)
    if not args.mic_only and not run_suite():
        return 1
    if not args.suite_only:
        run_microphone(args.duration, args.model, args.device, args.compute_device,
                       args.vad_threshold)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
