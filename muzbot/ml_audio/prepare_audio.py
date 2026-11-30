"""Этап 1 (аудио). Датасет для обучения: у каждого трека берём ~60 секунд звука и сохраняем log-mel признаки.

  python -m ml_audio.prepare_audio --catalog artifacts/tracks.csv --out artifacts/mels --limit 3000 --workers 8
  python -m ml_audio.prepare_audio --synthetic 150 --out artifacts/mels      # демо без интернета

Аудио читается по ссылке из каталога (Jamendo) через ffmpeg. Скрипт можно прерывать и запускать снова —
готовые треки пропускаются.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from core.audio import MediaError, SR, decode_media, logmel

SKIP_SEC = 5      # пропускаем начало (часто тишина/интро)
TAKE_SEC = 60


def _one(args):
    tid, url, out_dir = args
    path = out_dir / f"{tid}.npy"
    if path.exists():
        return tid, "skip"
    try:
        wav = decode_media(url, start=SKIP_SEC, duration=TAKE_SEC, timeout=90)
        if len(wav) < 10 * SR:  # трек короче 15 секунд — не годится
            return tid, "short"
        np.save(path, logmel(wav).astype(np.float16))
        return tid, "ok"
    except MediaError as exc:
        return tid, f"error: {exc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="artifacts/tracks.csv")
    ap.add_argument("--out", default="artifacts/mels")
    ap.add_argument("--limit", type=int, default=3000, help="сколько треков брать для обучения")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--synthetic", type=int, default=0, help="N синтетических треков вместо скачивания")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        from ml_audio.synth import synth_track
        for i in range(args.synthetic):
            tid = f"s{i}"
            if not (out / f"{tid}.npy").exists():
                np.save(out / f"{tid}.npy", logmel(synth_track(tid, 40.0)).astype(np.float16))
        print(f"синтетических треков: {args.synthetic} -> {out}")
        return

    df = pd.read_csv(args.catalog, dtype=str).fillna("")
    df = df[df.audio_url != ""].sample(frac=1.0, random_state=0).head(args.limit)
    if df.empty:
        raise SystemExit("В каталоге нет ссылок на аудио (audio_url). Соберите каталог: ml/collect_dataset.py")
    jobs = [(r.track_id, r.audio_url, out) for r in df.itertuples()]
    stats = {}
    with ThreadPoolExecutor(args.workers) as pool:
        for n, (tid, status) in enumerate(pool.map(_one, jobs), 1):
            key = status.split(":")[0]
            stats[key] = stats.get(key, 0) + 1
            if status.startswith("error") and stats[key] <= 5:
                print(f"  {tid}: {status}")
            if n % 100 == 0:
                print(f"{n}/{len(jobs)}  {stats}")
    print("итог:", stats, "->", out)


if __name__ == "__main__":
    main()
