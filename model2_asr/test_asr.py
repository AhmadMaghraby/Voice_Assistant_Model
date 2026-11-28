"""Usage: python -m model2_asr.test_asr audio.ogg [--limit 3] [--beam 1] [--terms] [--language auto] [--model large-v3-turbo]"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from itertools import islice
from pathlib import Path

from model1_vad import Segmenter
from model1_vad.silero import SileroVad
from shared.audio import load_audio

from . import AsrConfig, WhisperAsr, load_terms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audio")
    p.add_argument("--limit", type=int, help="only the first N sentences")
    p.add_argument("--model", default=AsrConfig.model)
    p.add_argument("--beam", type=int, default=AsrConfig.beam_size, help="1 is fastest")
    p.add_argument("--no-aliases", action="store_true", help="keep Arabic spellings of terms")
    p.add_argument("--terms", action="store_true", help="send terms.txt as a hint")
    p.add_argument("--language", choices=["auto", "ar", "en"], default=AsrConfig.language)
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    audio = load_audio(args.audio)
    segments = list(islice(Segmenter(SileroVad()).segments(audio), args.limit))
    print(f"{len(segments)} sentences. Loading {args.model} (first run downloads it)...", flush=True)
    config = AsrConfig(model=args.model, beam_size=args.beam, language=args.language)
    asr = WhisperAsr(config, load_terms() if args.terms else "",
                     aliases={} if args.no_aliases else None)

    out = Path("outputs/asr")
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{Path(args.model).name} beam{args.beam}" + (" terms" if args.terms else "") + f" {args.language}" + (" no-aliases" if args.no_aliases else "")
    name = f"{Path(args.audio).stem} [{tag}]"
    results, speech, started = [], 0.0, time.time()
    for s in segments:
        t = asr.transcribe(s)
        speech += len(s.audio) / 16000
        results.append(asdict(t))
        mark = " [uncertain]" if t.uncertain else ""
        print(f"#{t.segment_id:03d} {t.language} ({t.confidence:.2f}){mark} {t.text}", flush=True)
        # saved after every sentence, so stopping early keeps the finished ones
        (out / f"{name}.txt").write_text(
            "".join(f"#{r['segment_id']:03d} [{r['start_ms'] / 1000:.2f}s] "
                    f"({r['confidence']:.2f}){' [uncertain]' if r['uncertain'] else ''} {r['text']}\n" for r in results),
            encoding="utf-8-sig")
        (out / f"{name}.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    took = time.time() - started
    print(f"\n{speech:.1f}s of speech took {took:.1f}s. Saved in {out / name}.txt")


if __name__ == "__main__":
    main()
