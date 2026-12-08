"""Аудио-энкодеры: окна спектрограммы (n, 150, 64) -> векторы (n, d), длина каждого = 1.

KerasAudioEncoder       — наша нейросеть (структура json + веса h5), этапы 4-5 для аудио.
SpectralBaselineEncoder — запасной вариант БЕЗ обучения: случайная проекция сжатой спектрограммы.
                          Нужен, чтобы всё работало до обучения, и как точка сравнения в отчёте.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from core.audio import N_MELS, SEG_FRAMES

AUDIO_STRUCTURE_FILE = "audio_model_structure.json"
AUDIO_WEIGHTS_FILE = "audio_model_weights.weights.h5"
AUDIO_CONFIG_FILE = "audio_config.json"


def _l2(v):
    return (v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)).astype(np.float32)


class SpectralBaselineEncoder:
    name = "spectral-baseline"

    T_GROUPS, F_GROUPS = 6, 16  # грубое усреднение даёт хоть какую-то устойчивость к сдвигу по времени

    def __init__(self, dim=128, seed=7):
        self.proj = np.random.default_rng(seed).standard_normal(
            (self.T_GROUPS * self.F_GROUPS, dim)).astype(np.float32)

    def encode(self, segs):
        segs = np.asarray(segs, dtype=np.float32)
        n, tg, fg = len(segs), self.T_GROUPS, self.F_GROUPS
        small = segs.reshape(n, tg, SEG_FRAMES // tg, fg, N_MELS // fg).mean(axis=(2, 4)).reshape(n, -1)
        small -= small.mean(axis=1, keepdims=True)
        return _l2(small @ self.proj)


def file_fingerprint(path):
    """Короткий отпечаток файла весов: индекс помнит, какой моделью он построен."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read(4_000_000))
    return h.hexdigest()[:8]


class KerasAudioEncoder:
    def __init__(self, structure_path, weights_path):
        from tensorflow import keras

        self.model = keras.models.model_from_json(Path(structure_path).read_text(encoding="utf-8"))
        self.model.load_weights(str(weights_path))
        self.name = f"keras-audio:{file_fingerprint(weights_path)}"

    def encode(self, segs, batch=256):
        x = np.asarray(segs, dtype=np.float32)[..., None]
        if len(x) == 0:
            return np.zeros((0, self.model.output_shape[-1]), np.float32)
        return self.model.predict(x, batch_size=batch, verbose=0)


def load_audio_encoder(root, want=None):
    """Нейросеть, если её файлы лежат в root, иначе baseline. want — имя энкодера, которым построен индекс."""
    root = Path(root)
    s, w = root / AUDIO_STRUCTURE_FILE, root / AUDIO_WEIGHTS_FILE
    if s.exists() and w.exists():
        try:
            enc = KerasAudioEncoder(s, w)
            if want is None or want == enc.name:
                return enc
            print(f"[audio] индекс построен другим энкодером ({want}), а в папке {enc.name} — "
                  f"перестройте индекс: python -m ml_audio.build_index")
        except Exception as exc:
            print(f"[audio] не удалось загрузить нейросеть ({exc!r})")
    enc = SpectralBaselineEncoder()
    return enc if want in (None, enc.name) else None


def read_audio_config(root):
    p = Path(root) / AUDIO_CONFIG_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
