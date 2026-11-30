"""Этап 2 (аудио). Загрузчик: треки -> train/val/test и генератор обучающих пар.

Обучающий пример = ДВЕ испорченные версии одного и того же места трека (со сдвигом до ±0.5 с):
   a = augment(фрагмент трека),  b = augment(тот же фрагмент, сдвинутый)
Нейросеть учится ставить a и b рядом, а фрагменты ДРУГИХ треков батча — далеко.
В батче все треки разные, поэтому «чужих» среди «своих» не бывает.

Деление на train/val/test идёт по ТРЕКАМ: val/test-треки нейросеть при обучении не видела.
"""
import queue
import threading
from pathlib import Path

import numpy as np

from core.audio import MIN_CLIP_SEC, FRAMES_PER_SEC, SEG_FRAMES, normalize_segments
from ml_audio.augment import augment_clip, need_frames

MAX_SHIFT = FRAMES_PER_SEC // 2      # ±0.5 с между двумя «видами» одного места
MIN_FRAMES = 10 * FRAMES_PER_SEC     # треки короче 10 секунд не берём


def load_mels(mel_dir, limit=None):
    """{track_id: log-mel (кадры, 64) float16}"""
    mels = {}
    for p in sorted(Path(mel_dir).glob("*.npy")):
        x = np.load(p)
        if len(x) >= MIN_FRAMES:
            mels[p.stem] = x
        if limit and len(mels) >= limit:
            break
    if not mels:
        raise SystemExit(f"В {mel_dir} нет подходящих треков. Запустите ml_audio.prepare_audio")
    return mels


def split_ids(ids, seed=42, val=0.1, test=0.1):
    ids = sorted(ids)
    perm = np.random.default_rng(seed).permutation(len(ids))
    n_val, n_test = max(1, int(len(ids) * val)), max(1, int(len(ids) * test))
    pick = lambda sl: [ids[i] for i in perm[sl]]
    return pick(slice(n_val + n_test, None)), pick(slice(0, n_val)), pick(slice(n_val, n_val + n_test))


class PairSampler:
    def __init__(self, mels, ids, batch=128, seed=0):
        self.mels, self.ids = mels, list(ids)
        self.batch = min(batch, len(self.ids))
        self.rng = np.random.default_rng(seed)

    def _crop(self, mel, start, length):
        return mel[start:start + length].astype(np.float32)

    def _background(self, n):
        mel = self.mels[self.ids[self.rng.integers(len(self.ids))]]
        s = int(self.rng.integers(0, max(1, len(mel) - n)))
        return self._crop(mel, s, n)

    def sample_batch(self):
        rng, L = self.rng, SEG_FRAMES
        need = need_frames(L)
        a, b = [], []
        for t in rng.choice(len(self.ids), self.batch, replace=False):
            mel = self.mels[self.ids[t]]
            hi = len(mel) - need - 1
            s = int(rng.integers(MAX_SHIFT, max(MAX_SHIFT + 1, hi - MAX_SHIFT)))
            s2 = int(np.clip(s + rng.integers(-MAX_SHIFT, MAX_SHIFT + 1), 0, hi))
            a.append(augment_clip(self._crop(mel, s, need), L, rng, self._background(L)))
            b.append(augment_clip(self._crop(mel, s2, need), L, rng, self._background(L)))
        f = lambda xs: normalize_segments(np.stack(xs))[..., None].astype(np.float32)
        return f(a), f(b)


class Prefetcher:
    """Готовит батчи в фоновом потоке, пока GPU считает предыдущий."""

    def __init__(self, sampler, depth=4):
        self.sampler, self.q = sampler, queue.Queue(depth)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            self.q.put(self.sampler.sample_batch())

    def next(self):
        return self.q.get()
