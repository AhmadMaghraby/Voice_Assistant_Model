"""Record training sentences in a small window.

Usage: python -m finetuning.record --speaker spk01 [--limit 5]
Keys: Space = start / stop, Enter = keep, P = play, S = skip. Space again = redo.
"""
import argparse
import random
import tkinter as tk
from pathlib import Path

import numpy as np

from . import dataset

TAIL_S = 0.5  # keeps recording this long after the stop key, so the last word is not cut
TYPE_NAMES = {"mixed": "مصري", "msa": "فصحى", "english": "English"}


class Recorder:
    def __init__(self, root, audio_device, prompts, folder, speaker):
        self.sd, self.root = audio_device, root
        self.prompts, self.folder, self.speaker = list(prompts), folder, speaker
        self.total, self.saved = len(prompts), 0
        self.stream, self.chunks, self.audio = None, [], None
        self.stopping = False  # stop was pressed, the tail is still being recorded

        root.title(f"Recording - {speaker}")
        root.geometry("760x420")
        self.info = tk.Label(root, font=("Segoe UI", 12))
        self.text = tk.Label(root, font=("Segoe UI", 32), wraplength=720)
        self.status = tk.Label(root, font=("Segoe UI", 13))
        self.info.pack(pady=15)
        self.text.pack(expand=True)
        self.status.pack(pady=10)
        bar = tk.Frame(root)
        bar.pack(pady=15)
        for label, command in (("Record / Stop (Space)", self.toggle), ("Keep (Enter)", self.keep),
                               ("Play (P)", self.play), ("Skip (S)", self.skip)):
            tk.Button(bar, text=label, command=command, takefocus=0,
                      font=("Segoe UI", 11)).pack(side="left", padx=6)
        for key, command in (("<space>", self.toggle), ("<Return>", self.keep),
                             ("<KeyPress-p>", self.play), ("<KeyPress-s>", self.skip)):
            root.bind(key, lambda event, c=command: c())
        self.show()

    def show(self):
        self.audio = None
        if not self.prompts:
            self.info.config(text="")
            self.text.config(text="خلصت، شكرا")
            self.status.config(text=f"{self.saved} saved in {self.folder}")
            return
        _, kind, text = self.prompts[0]
        self.info.config(text=f"{TYPE_NAMES.get(kind, kind)}   |   {self.saved}/{self.total} saved")
        self.text.config(text=text)
        self.status.config(text="دوس Space وابدأ الكلام", fg="black")

    def toggle(self):
        if not self.prompts or self.stopping:
            return
        if self.stream is None:
            self.chunks, self.audio = [], None
            try:
                self.stream = self.sd.InputStream(
                    samplerate=dataset.SAMPLE_RATE, channels=1, dtype="float32",
                    callback=lambda data, *_: self.chunks.append(data[:, 0].copy()))
                self.stream.start()
            except Exception as error:  # no microphone, or it is blocked
                self.stream = None
                self.status.config(text=f"Microphone error: {error}", fg="red")
                return
            self.status.config(text="● بيسجل... دوس Space لما تخلص", fg="red")
        else:
            self.stopping = True
            self.status.config(text="ثانية واحدة...", fg="red")
            self.root.after(int(TAIL_S * 1000), self.finish)

    def finish(self):
        """Runs TAIL_S after the stop key."""
        self.stream.stop()
        self.stream.close()
        self.stream, self.stopping = None, False
        self.audio = np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.float32)
        # the tail must not make a too-short recording look long enough
        spoken = self.audio[:max(0, len(self.audio) - int(TAIL_S * dataset.SAMPLE_RATE))]
        problem = dataset.audio_problem(spoken)
        if problem:
            self.status.config(text=f"{problem} - دوس Space وعيد", fg="red")
            self.audio = None
        else:
            self.status.config(text="Enter يحفظ  |  P يسمعك  |  Space يعيد", fg="green")

    def keep(self):
        if self.audio is not None and self.stream is None:
            dataset.save_recording(self.folder, self.speaker, self.prompts.pop(0), self.audio)
            self.saved += 1
            self.show()

    def play(self):
        if self.audio is not None and self.stream is None:
            self.sd.play(self.audio, dataset.SAMPLE_RATE)

    def skip(self):
        if self.prompts and self.stream is None:
            self.prompts.pop(0)
            self.total -= 1
            self.show()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--speaker", required=True, type=dataset.check_speaker, help="for example spk01")
    p.add_argument("--limit", type=int, help="only N sentences this session")
    p.add_argument("--folder", type=Path, default=dataset.DEFAULT_FOLDER)
    args = p.parse_args()

    try:
        source = dataset.prompts_file(args.speaker, dataset.load_speakers())
    except ValueError as error:
        raise SystemExit(str(error))
    prompts = dataset.pending(dataset.load_prompts(source), args.folder, args.speaker)
    if not prompts:
        raise SystemExit(f"{args.speaker} has recorded every sentence.")
    random.shuffle(prompts)  # mixes the three types in every session
    import sounddevice

    root = tk.Tk()
    Recorder(root, sounddevice, prompts[:args.limit], args.folder, args.speaker)
    root.mainloop()


if __name__ == "__main__":
    main()
