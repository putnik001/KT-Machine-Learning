"""Сопоставление фрагмента видео с каталогом: поиск ближайших окон + проверка по времени.

Одного совпадения окна мало (случайно похожих окон много). Настоящий трек выдают окна,
которые совпадают ПОДРЯД: если запрос начинается на 0-й секунде, то 1-е окно запроса должно
совпасть с окном трека на секунде T, 2-е — на секунде T+1, 3-е — на T+2 ... То есть разность
«время в треке − время в запросе» у настоящего трека почти одинакова. Считаем голоса по этой разности.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class AudioIndex:
    emb: np.ndarray        # (M, d) float16/32 — векторы окон всех треков
    track: np.ndarray      # (M,) int32 — номер трека в track_ids
    time: np.ndarray       # (M,) int32 — секунда начала окна в треке
    track_ids: np.ndarray  # (K,) str — id треков каталога
    encoder_name: str = ""

    def __len__(self):
        return len(self.emb)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, emb=self.emb.astype(np.float16), track=self.track.astype(np.int32),
                            time=self.time.astype(np.int32), track_ids=self.track_ids.astype(str),
                            encoder_name=np.array(self.encoder_name))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        return cls(z["emb"], z["track"], z["time"], z["track_ids"], str(z["encoder_name"]))


def topk_blocks(q, idx_emb, k, block=200_000):
    """k ближайших окон индекса для каждого запроса (скалярное произведение; векторы L2-нормированы).
    Индекс обрабатывается блоками — большой каталог не требует гигабайтов памяти."""
    q = np.asarray(q, dtype=np.float32)
    best_s = np.full((len(q), k), -2.0, dtype=np.float32)
    best_i = np.zeros((len(q), k), dtype=np.int64)
    for j in range(0, len(idx_emb), block):
        sims = q @ np.asarray(idx_emb[j:j + block], dtype=np.float32).T
        kk = min(k, sims.shape[1])
        part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
        cand_s = np.concatenate([best_s, np.take_along_axis(sims, part, 1)], axis=1)
        cand_i = np.concatenate([best_i, part + j], axis=1)
        sel = np.argpartition(-cand_s, k - 1, axis=1)[:, :k]
        best_s = np.take_along_axis(cand_s, sel, 1)
        best_i = np.take_along_axis(cand_i, sel, 1)
    return best_s, best_i


def match_clip(q_emb, q_times, index: AudioIndex, k=10, min_sim=0.3):
    """Окна запроса -> список кандидатов (лучший первым):
    {'track': номер в index.track_ids, 'votes': сколько окон подтвердили, 'score': доля окон запроса,
     'offset': с какой секунды трека начинается фрагмент, 'mean_sim': средняя близость}."""
    n = len(q_emb)
    if n == 0 or len(index) == 0:
        return []
    sims, ids = topk_blocks(q_emb, index.emb, k)
    qi = np.repeat(np.arange(n), sims.shape[1])
    s, ii = sims.ravel(), ids.ravel()
    ok = s >= min_sim
    qi, s, ii = qi[ok], s[ok], ii[ok]
    if not len(s):
        return []

    trk = index.track[ii].astype(np.int64)
    diff = index.time[ii].astype(np.int64) - np.asarray(q_times, dtype=np.int64)[qi]

    # от одного окна запроса — не больше одного голоса за трек (самое похожее его окно)
    order = np.argsort(-s, kind="stable")
    qi, s, trk, diff = qi[order], s[order], trk[order], diff[order]
    _, first = np.unique(qi * (int(trk.max()) + 1) + trk, return_index=True)
    s, trk, diff = s[first], trk[first], diff[first]

    results = []
    for t in np.unique(trk):
        m = trk == t
        d, ss = diff[m], s[m]
        lo = int(d.min())
        counts = np.bincount(d - lo).astype(np.float64)
        sums = np.bincount(d - lo, weights=ss)
        pc, ps = np.pad(counts, 1), np.pad(sums, 1)
        merged = pc[:-2] + pc[1:-1] + pc[2:]       # соседние секунды считаем за одну (небольшой дрейф темпа)
        merged_sim = ps[:-2] + ps[1:-1] + ps[2:]
        j = int(np.argmax(merged))
        results.append({
            "track": int(t), "votes": int(merged[j]), "score": float(merged[j]) / n,
            "offset": lo + j, "mean_sim": float(merged_sim[j] / merged[j]),
        })
    results.sort(key=lambda r: (r["votes"], r["mean_sim"]), reverse=True)
    return results
