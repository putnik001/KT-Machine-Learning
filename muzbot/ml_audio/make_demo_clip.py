"""Делает демо-видео с «музыкой» из демо-каталога, чтобы попробовать распознавание без своего ролика.

  python -m ml_audio.make_demo_clip --index 40 --start 12 --seconds 10 --noise 0.1 --out demo.mp4
Затем загрузите demo.mp4 на сайт (вкладка «Из видео») или отправьте боту.
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from core.audio import SR
from ml_audio.synth import synth_track, write_wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="artifacts/tracks.csv")
    ap.add_argument("--index", type=int, default=40, help="номер строки каталога (должен быть в индексе)")
    ap.add_argument("--start", type=int, default=12)
    ap.add_argument("--seconds", type=int, default=10)
    ap.add_argument("--noise", type=float, default=0.0, help="шум, доля от громкости звука (0.1 — слабый)")
    ap.add_argument("--out", default="demo.mp4")
    args = ap.parse_args()

    row = pd.read_csv(args.catalog, dtype=str).iloc[args.index]
    wav = synth_track(row.track_id, 40.0)[args.start * SR:(args.start + args.seconds) * SR]
    if args.noise:
        wav = wav + args.noise * np.random.default_rng(0).standard_normal(len(wav)).astype(np.float32) * wav.std()
    with tempfile.TemporaryDirectory() as d:
        write_wav(Path(d) / "a.wav", np.clip(wav, -1, 1))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc=s=320x240:d={args.seconds}",
                        "-i", str(Path(d) / "a.wav"), "-c:v", "libx264", "-c:a", "aac", "-shortest", args.out], check=True)
    print(f"{args.out}: в нём играет «{row.artist} — {row.title}» (с {args.start}-й секунды трека)")


if __name__ == "__main__":
    main()
