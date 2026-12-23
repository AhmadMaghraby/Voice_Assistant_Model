"""Time of every stage: VAD, ASR, intent, assistant, TTS.

    python benchmark_latency.py --wav recording.wav     # real speech: the useful numbers
    python benchmark_latency.py                         # generated sound, only shows that it runs

Nothing is downloaded: a stage whose model or voice is not on this computer is
reported as "not measured" with the reason.
"""
import argparse
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from model3_intent import classify
from model3_intent.evaluate import load_examples
from module4_assistant import Assistant
from shared.assistant_pipeline import text_event
from shared.audio import load_audio
from shared.contracts import SAMPLE_RATE, SpeechSegment

TTS_SENTENCE = "OK, logged a request for the clamp."


def generated_audio(seconds: float = 3.0) -> np.ndarray:
    """A buzzing tone that comes and goes like syllables. Not speech."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    voice = sum(np.sin(2 * np.pi * 120 * k * t) / k for k in range(1, 20))
    return (0.15 * voice * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def time_calls(function, inputs, runs: int = 1) -> list:
    """Milliseconds of every function(item) call."""
    times = []
    for _ in range(runs):
        for item in inputs:
            started = time.perf_counter()
            function(item)
            times.append((time.perf_counter() - started) * 1000)
    return times


def summary_row(stage: str, times: list, per: str) -> dict:
    ordered = sorted(times)
    return {"stage": stage, "per": per, "median": statistics.median(ordered),
            "p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
            "max": ordered[-1], "calls": len(ordered)}


def skipped_row(stage: str, reason) -> dict:
    return {"stage": stage, "skipped": " ".join(str(reason).split())[:150]}


def measure_logic() -> list:
    """Intent and assistant on the labeled examples, each measured alone."""
    events = [text_event(text) for text, *_ in load_examples()]
    classify(events[0])  # the first call also loads the rule files
    intents = [(classify(event), event) for event in events]
    assistant = Assistant()
    return [summary_row("intent", time_calls(classify, events, runs=3), "sentence"),
            summary_row("assistant", time_calls(lambda pair: assistant.handle(*pair), intents, runs=3),
                        "sentence")]


def measure_speech(audio: np.ndarray, config, runs: int) -> list:
    """VAD on the whole audio, then ASR per sentence."""
    whole = SpeechSegment(id=0, start_ms=0, end_ms=len(audio) * 1000 // SAMPLE_RATE, audio=audio)
    segments, rows = [whole], []
    try:
        from model1_vad import Segmenter
        from model1_vad.silero import SileroVad
        segmenter = Segmenter(SileroVad())
        rows.append(summary_row("VAD", time_calls(lambda a: list(segmenter.segments(a)), [audio], runs),
                                "whole audio"))
        segments = list(segmenter.segments(audio))
        if not segments:
            print("VAD found no speech: the ASR is timed on the whole audio instead.")
            segments = [whole]
    except Exception as error:
        rows.append(skipped_row("VAD", error))
    try:
        from faster_whisper.utils import download_model
        from model2_asr import WhisperAsr
        from model2_asr.whisper_asr import model_source
        source = model_source(config)
        if not Path(source).is_dir():
            config.model_path = download_model(source, local_files_only=True)
        asr = WhisperAsr(config)
        asr.transcribe(segments[0])  # warm up
        times = time_calls(asr.transcribe, segments, runs)
        rows.append(summary_row("ASR", times, "VAD sentence"))
        speech_s = sum(len(s.audio) for s in segments) / SAMPLE_RATE
        total_s = sum(times) / 1000 / runs
        print(f"ASR speed: {total_s:.1f} s for {speech_s:.1f} s of speech "
              f"({total_s / speech_s:.1f} x the speech length)")
    except Exception as error:
        rows.append(skipped_row("ASR", error))
    return rows


def measure_tts(runs: int) -> dict:
    from module4_assistant.speaker import TtsSpeaker
    try:
        speaker = TtsSpeaker()
        if speaker.voices["en"] is None:
            raise RuntimeError("no English voice on this computer")
    except Exception as error:
        return skipped_row("TTS", error)
    return summary_row("TTS", time_calls(lambda t: speaker.say(t, "en"), [TTS_SENTENCE], runs),
                       "reply, until it ends")


def format_table(rows: list) -> str:
    lines = [f"{'stage':10} {'median ms':>10} {'p95 ms':>10} {'max ms':>10} {'calls':>6}  per"]
    for row in rows:
        if "skipped" in row:
            lines.append(f"{row['stage']:10} not measured: {row['skipped']}")
        else:
            lines.append(f"{row['stage']:10} {row['median']:10.2f} {row['p95']:10.2f} "
                         f"{row['max']:10.2f} {row['calls']:6}  {row['per']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    from model2_asr import AsrConfig

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--model", default=AsrConfig.model)
    parser.add_argument("--model-path", help="folder of a converted fine-tuned model")
    parser.add_argument("--beam", type=int, default=AsrConfig.beam_size)
    parser.add_argument("--language", choices=("auto", "ar", "en"), default=AsrConfig.language)
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    audio = load_audio(str(args.wav)) if args.wav else generated_audio()
    config = AsrConfig(model=args.model, model_path=args.model_path, beam_size=args.beam,
                       language=args.language)
    print(f"audio: {args.wav or 'generated tone, NOT speech'} ({len(audio) / SAMPLE_RATE:.1f} s)")
    print(f"ASR settings: {config.model_path or config.model}, {config.device} {config.compute_type}, "
          f"beam {config.beam_size}, language {config.language}, {os.cpu_count()} CPU threads")
    rows = measure_speech(audio, config, args.runs) + measure_logic() + [measure_tts(args.runs)]
    print("\n" + format_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
