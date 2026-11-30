"""Распознавание музыки в видео/аудио: файл -> звук -> окна -> нейросеть (predict) -> поиск по индексу -> трек."""
import os
from pathlib import Path

import numpy as np

from backend.audio_encoders import load_audio_encoder, read_audio_config
from core.audio import (MAX_DECODE_SEC, MAX_QUERY_WINDOWS, MIN_CLIP_SEC, SR, decode_bytes, track_windows)
from core.matching import AudioIndex, match_clip


class AudioRecognizer:
    def __init__(self, encoder, index: AudioIndex, search_engine, min_votes=6, min_sim=0.75):
        self.encoder, self.index, self.engine = encoder, index, search_engine
        self.min_votes, self.min_sim = int(min_votes), float(min_sim)

    def recognize_wav(self, wav, top=3):
        seconds = len(wav) / SR
        if seconds < MIN_CLIP_SEC:
            return {"status": "too_short", "duration": round(seconds, 1), "min_seconds": MIN_CLIP_SEC, "matches": []}
        segs, times = track_windows(wav)
        if len(segs) == 0:
            return {"status": "no_audio", "duration": round(seconds, 1), "matches": []}
        if len(segs) > MAX_QUERY_WINDOWS:  # длинное видео: равномерно по всей длине (время окон сохраняется)
            keep = np.linspace(0, len(segs) - 1, MAX_QUERY_WINDOWS).round().astype(int)
            segs, times = segs[keep], times[keep]

        cands = match_clip(self.encoder.encode(segs), times, self.index)
        matches = []
        for c in cands:
            if c["votes"] < self.min_votes or c["mean_sim"] < self.min_sim:
                continue
            track = self.engine.get_track(self.index.track_ids[c["track"]])
            if track is None:  # трека уже нет в каталоге
                continue
            matches.append({"track": track, "votes": c["votes"], "windows": len(segs),
                            "similarity": round(c["mean_sim"], 3), "offset_sec": max(0, c["offset"])})
            if len(matches) >= top:
                break
        return {"status": "ok" if matches else "not_found", "duration": round(seconds, 1),
                "windows": len(segs), "matches": matches}

    def recognize_bytes(self, data: bytes, top=3):
        """Загруженный файл (видео/аудио в любом формате, который понимает ffmpeg). MediaError — если не прочитать."""
        return self.recognize_wav(decode_bytes(data, duration=MAX_DECODE_SEC), top)


def load_recognizer(engine):
    """None, если индекса нет (тогда /api/recognize отвечает 503, а остальное работает как раньше)."""
    root = Path(os.environ.get("ARTIFACTS_DIR", "artifacts"))
    index_path = Path(os.environ.get("AUDIO_INDEX_PATH", root / "audio_index.npz"))
    if os.environ.get("USE_AUDIO", "1") == "0" or not index_path.exists():
        print("[audio] индекса нет — распознавание видео выключено "
              "(python -m ml_audio.build_index ...)")
        return None
    index = AudioIndex.load(index_path)
    encoder = load_audio_encoder(root, want=index.encoder_name)
    if encoder is None:
        print(f"[audio] индекс построен энкодером «{index.encoder_name}», которого сейчас нет — выключено")
        return None
    cfg = read_audio_config(root)
    if cfg.get("encoder") not in (None, encoder.name):
        cfg = {}  # пороги относятся к другой модели — не доверяем им
    rec = AudioRecognizer(encoder, index, engine,
                          min_votes=float(os.environ.get("AUDIO_MIN_VOTES", cfg.get("min_votes", 6))),
                          min_sim=float(os.environ.get("AUDIO_MIN_SIM", cfg.get("min_sim", 0.75))))
    print(f"[audio] включено: энкодер={encoder.name}, треков в индексе={len(index.track_ids)}, "
          f"окон={len(index)}, пороги: голосов>={rec.min_votes}, сходство>={rec.min_sim}")
    return rec
