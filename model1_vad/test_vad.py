"""Usage: python -m model1_vad.test_vad audio.wav [--threshold 0.5] [--min-silence-ms 700]"""
import argparse
from pathlib import Path

import soundfile as sf

from shared.audio import load_audio
from shared.contracts import SAMPLE_RATE
from model1_vad import Segmenter, VadConfig
from model1_vad.silero import SileroVad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audio")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--min-silence-ms", type=int, default=700)
    p.add_argument("--out", default="outputs/vad")
    args = p.parse_args()

    config = VadConfig(threshold=args.threshold, min_silence_ms=args.min_silence_ms)
    audio = load_audio(args.audio)
    out = Path(args.out) / Path(args.audio).stem
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("segment_*.wav"):
        old.unlink()

    count = 0
    for s in Segmenter(SileroVad(), config).segments(audio):
        print(f"#{s.id:03d}  {s.start_ms / 1000:7.2f}s -> {s.end_ms / 1000:7.2f}s")
        sf.write(out / f"segment_{s.id:03d}.wav", s.audio, SAMPLE_RATE)
        count += 1
    print(f"{count} segments from {len(audio) / SAMPLE_RATE:.1f}s of audio, saved in {out}")


if __name__ == "__main__":
    main()
