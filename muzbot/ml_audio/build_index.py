"""Строим аудио-индекс каталога: каждый трек целиком -> окна по 3 с (шаг 1 с) -> нейросеть -> векторы.
Backend ищет по этому индексу фрагмент, вырезанный из видео.

  python -m ml_audio.build_index --catalog artifacts/tracks.csv --encoder keras --workers 6
  python -m ml_audio.build_index --synthetic --limit 150 --encoder baseline        # демо

ВАЖНО: индекс привязан к весам, которыми он построен. Переобучили модель — пересоберите индекс
(backend сам заметит несовпадение и скажет об этом).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from backend.audio_encoders import SpectralBaselineEncoder, load_audio_encoder
from core.audio import MediaError, SR, decode_media, track_windows
from core.matching import AudioIndex


def _windows_for(row, audio_dir, synthetic, max_sec):
    tid, url = row
    local = next((p for p in Path(audio_dir).glob(f"{tid}.*")), None) if audio_dir else None
    try:
        if local:
            wav = decode_media(local, duration=max_sec, local_only=True)
        elif url:
            wav = decode_media(url, duration=max_sec, timeout=120)
        elif synthetic:
            from ml_audio.synth import synth_track
            wav = synth_track(tid, 40.0)
        else:
            return tid, None
        if len(wav) < 10 * SR:
            return tid, None
        segs, times = track_windows(wav)
        return tid, (segs, times) if len(segs) else None
    except MediaError:
        return tid, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="artifacts/tracks.csv")
    ap.add_argument("--out", default="artifacts/audio_index.npz")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--encoder", choices=["keras", "baseline"], default="keras")
    ap.add_argument("--audio-dir", default=None, help="папка с локальными файлами <track_id>.mp3 (если нет — по ссылке)")
    ap.add_argument("--synthetic", action="store_true", help="для треков без аудио сгенерировать синтетическое (демо)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-sec", type=int, default=300, help="сколько секунд каждого трека индексировать")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    if args.encoder == "baseline":
        enc = SpectralBaselineEncoder()
    else:
        enc = load_audio_encoder(args.artifacts)
        if enc.name == SpectralBaselineEncoder.name:
            raise SystemExit("Файлы нейросети не найдены в artifacts/. Обучите модель (ml_audio/train_colab_audio.ipynb) "
                             "или используйте --encoder baseline")

    df = pd.read_csv(args.catalog, dtype=str).fillna("")
    if not args.synthetic:
        df = df[df.audio_url != ""]
    if args.limit:
        df = df.head(args.limit)
    rows = list(zip(df.track_id, df.audio_url))
    print(f"треков: {len(rows)}, энкодер: {enc.name}")

    embs, trk, tim, ids = [], [], [], []
    with ThreadPoolExecutor(args.workers) as pool:
        for n, (tid, res) in enumerate(pool.map(lambda r: _windows_for(r, args.audio_dir, args.synthetic, args.max_sec), rows), 1):
            if res is not None:
                segs, times = res
                embs.append(enc.encode(segs).astype(np.float16))
                trk.append(np.full(len(segs), len(ids), np.int32))
                tim.append(times)
                ids.append(tid)
            if n % 50 == 0:
                print(f"  {n}/{len(rows)}, в индексе {len(ids)} треков")
    if not ids:
        raise SystemExit("Ни один трек не удалось прочитать")
    index = AudioIndex(np.concatenate(embs), np.concatenate(trk), np.concatenate(tim), np.array(ids), enc.name)
    index.save(args.out)
    print(f"индекс: {len(ids)} треков, {len(index)} окон -> {args.out}")


if __name__ == "__main__":
    main()
