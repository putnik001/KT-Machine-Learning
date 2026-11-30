"""Оценка распознавания: как будет работать бот на «звуке из видео».

Схема эксперимента (на треках, которых нейросеть не видела при обучении):
  * половина треков ("известные") лежит в индексе, половина ("неизвестные") — нет;
  * запросы — фрагменты по 8-12 секунд из случайных мест, испорченные аугментациями;
  * запрос из известного трека должен найти его, из неизвестного — получить отказ.

Метрики:  top1  — верный трек оказался лучшим кандидатом (без порога),
          TAR   — доля известных, которые бот узнал И принял,
          FAR   — доля неизвестных, которые бот ошибочно «узнал» (должна быть маленькой).
Пороги (min_votes, min_sim) подбираются так, чтобы FAR <= 1% при максимальном TAR.

CLI:  python -m ml_audio.evaluate --mels artifacts/mels --encoder baseline|keras [--save-config]
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.audio import FRAMES_PER_SEC, segments_from_mel
from core.matching import AudioIndex, match_clip
from ml_audio.augment import augment_clip, need_frames
from ml_audio.dataset import load_mels, split_ids


@dataclass
class EvalSet:
    known_ids: list
    ref_segs: np.ndarray      # (M, 150, 64) float16 — окна известных треков
    ref_track: np.ndarray
    ref_time: np.ndarray
    queries: list             # [(segs, times, label)] label = номер известного трека или -1


def build_eval_set(mels, ids, seed=0, queries_per_track=2, max_tracks=120, strength=1.0):
    rng = np.random.default_rng(seed)
    ids = list(ids)[:max_tracks]
    known, unknown = ids[0::2], ids[1::2]

    segs, trk, tim = [], [], []
    for k, tid in enumerate(known):
        s, t = segments_from_mel(mels[tid].astype(np.float32))
        segs.append(s.astype(np.float16)); trk.append(np.full(len(s), k, np.int32)); tim.append(t)

    queries = []
    for group, offset in ((known, 0), (unknown, 1)):
        for k, tid in enumerate(group):
            mel = mels[tid]
            for _ in range(queries_per_track):
                sec = int(rng.integers(8, 13))
                n = sec * FRAMES_PER_SEC
                need = need_frames(n)
                start = int(rng.integers(0, max(1, len(mel) - need)))
                bg_mel = mels[ids[int(rng.integers(len(ids)))]]
                bg_start = int(rng.integers(0, max(1, len(bg_mel) - n)))
                clip = augment_clip(mel[start:start + need].astype(np.float32), n, rng,
                                    bg_mel[bg_start:bg_start + n].astype(np.float32), strength)
                q, qt = segments_from_mel(clip)
                if len(q):
                    queries.append((q, qt, k if offset == 0 else -1))
    return EvalSet(known, np.concatenate(segs), np.concatenate(trk), np.concatenate(tim), queries)


def run_queries(embed, es: EvalSet):
    """-> список записей {label, track, votes, sim} для каждого запроса (лучший кандидат)."""
    index = AudioIndex(embed(es.ref_segs), es.ref_track, es.ref_time, np.array(es.known_ids))
    rows = []
    for segs, times, label in es.queries:
        cands = match_clip(embed(segs), times, index)
        best = cands[0] if cands else {"track": -2, "votes": 0, "mean_sim": 0.0}
        rows.append({"label": label, "track": best["track"], "votes": best["votes"], "sim": best["mean_sim"]})
    return rows


def calibrate(rows, max_far=0.01):
    pos = [r for r in rows if r["label"] >= 0]
    neg = [r for r in rows if r["label"] < 0]
    best = {"min_votes": 99, "min_sim": 1.0, "tar": 0.0, "far": 0.0}
    for mv in range(1, 9):
        for ms in np.arange(0.3, 0.99, 0.02):
            ok = lambda r: r["votes"] >= mv and r["sim"] >= ms
            far = sum(ok(r) for r in neg) / max(1, len(neg))
            tar = sum(ok(r) and r["track"] == r["label"] for r in pos) / max(1, len(pos))
            if far <= max_far and (tar > best["tar"] or (tar == best["tar"] and far < best["far"])):
                best = {"min_votes": mv, "min_sim": round(float(ms), 2), "tar": tar, "far": far}
    return best


def report(rows, th):
    pos = [r for r in rows if r["label"] >= 0]
    neg = [r for r in rows if r["label"] < 0]
    ok = lambda r: r["votes"] >= th["min_votes"] and r["sim"] >= th["min_sim"]
    return {
        "top1_no_threshold": round(sum(r["track"] == r["label"] for r in pos) / max(1, len(pos)), 4),
        "TAR": round(sum(ok(r) and r["track"] == r["label"] for r in pos) / max(1, len(pos)), 4),
        "FAR": round(sum(ok(r) for r in neg) / max(1, len(neg)), 4),
        "n_known_queries": len(pos), "n_unknown_queries": len(neg),
    }


def evaluate_encoder(embed, mels, ids_val, ids_test, seed=0):
    """Пороги подбираем на val, итоговые цифры считаем на test."""
    val_rows = run_queries(embed, build_eval_set(mels, ids_val, seed + 1))
    th = calibrate(val_rows)
    test_rows = run_queries(embed, build_eval_set(mels, ids_test, seed + 2))
    return {"thresholds": {"min_votes": th["min_votes"], "min_sim": th["min_sim"]},
            "val": report(val_rows, th), "test": report(test_rows, th)}


def main():
    from backend.audio_encoders import (AUDIO_CONFIG_FILE, SpectralBaselineEncoder, load_audio_encoder)

    ap = argparse.ArgumentParser()
    ap.add_argument("--mels", default="artifacts/mels")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--encoder", choices=["baseline", "keras"], default="keras")
    ap.add_argument("--save-config", action="store_true", help="записать пороги в audio_config.json")
    args = ap.parse_args()

    mels = load_mels(args.mels)
    _, val, test = split_ids(mels.keys())
    enc = SpectralBaselineEncoder() if args.encoder == "baseline" else load_audio_encoder(args.artifacts)
    print(f"треков: {len(mels)} (val {len(val)}, test {len(test)}), энкодер: {enc.name}")
    res = evaluate_encoder(lambda s: enc.encode(s.astype(np.float32)), mels, val, test)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.save_config:
        cfg = {"encoder": enc.name, **res["thresholds"], "metrics": {"val": res["val"], "test": res["test"]}}
        Path(args.artifacts).mkdir(exist_ok=True)
        (Path(args.artifacts) / AUDIO_CONFIG_FILE).write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        print("пороги сохранены в", Path(args.artifacts) / AUDIO_CONFIG_FILE)


if __name__ == "__main__":
    main()
