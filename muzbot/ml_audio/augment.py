"""Аугментации: превращаем ЧИСТЫЙ фрагмент трека в «звук из реального видео».

Работаем прямо над log-mel спектрограммой (быстро, без повторного чтения аудио). Имитируем то, что бывает
в роликах: замедление/ускорение, эхо помещения, другой тембр динамиков (эквалайзер), обрезка высоких частот
сжатием, чужая музыка или голос поверх, шум, выпавшие кусочки звука.

Нейросеть учится, чтобы фрагмент и его испорченная версия получали ПОХОЖИЕ векторы.
"""
import numpy as np
from scipy.signal import lfilter

from core.audio import FRAMES_PER_SEC, N_MELS

MAX_STRETCH = 1.08


def need_frames(out_len):
    """Сколько кадров исходника нужно прочитать, чтобы получить out_len кадров при любом растяжении."""
    return int(np.ceil(out_len * MAX_STRETCH)) + 1


def _stretch(x, out_len, factor):
    """Замедление/ускорение темпа: берём round(out_len*factor) кадров и интерполируем до out_len."""
    need = int(round(out_len * factor))
    pos = np.linspace(0, need - 1, out_len)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, need - 1)
    w = (pos - i0)[:, None].astype(np.float32)
    return x[i0] * (1 - w) + x[i1] * w


def augment_clip(mel, out_len, rng, bg=None, strength=1.0):
    """mel: (>= need_frames(out_len), 64) log-power, начало = нужный фрагмент.
    bg: (>= out_len, 64) log-power ДРУГОЙ музыки/голоса, подмешивается тише основной. -> (out_len, 64)."""
    s = strength
    factor = rng.uniform(1 - 0.08 * s, 1 + 0.08 * s) if rng.random() < 0.7 else 1.0
    x = _stretch(mel, out_len, factor)
    p = np.exp(x.astype(np.float64))

    if rng.random() < 0.5:  # эхо помещения: размазываем энергию вперёд по времени
        tau = rng.uniform(0.05, 0.5)
        alpha = np.exp(-1.0 / (tau * FRAMES_PER_SEC))
        smear = lfilter([1 - alpha], [1, -alpha], p, axis=0)
        w = rng.uniform(0.2, 0.7)
        p = (1 - w) * p + w * smear

    if rng.random() < 0.6:  # динамики/микрофон: плавный перекос частот
        gains = np.interp(np.arange(N_MELS), np.linspace(0, N_MELS - 1, 5), rng.uniform(-1.0, 1.0, 5))
        p = p * np.exp(gains)

    if rng.random() < 0.25:  # сжатие/телефон: высоких частот почти нет
        p[:, rng.integers(28, 56):] *= 1e-3

    if bg is not None and rng.random() < 0.5:  # чужая музыка или голос поверх
        bgp = np.exp(bg[:out_len].astype(np.float64))
        snr = rng.uniform(0, 20)
        p = p + bgp * (p.mean() / (bgp.mean() + 1e-12)) * 10 ** (-snr / 10)

    if rng.random() < 0.8:  # шум (больше на низких частотах, как шум улицы/зала)
        snr = rng.uniform(25 - 22 * s, 25)
        profile = np.linspace(2.0, 0.3, N_MELS)
        noise = rng.exponential(1.0, p.shape) * profile / profile.mean()
        p = p + noise * p.mean() * 10 ** (-snr / 10)

    x = np.log(p + 1e-6).astype(np.float32)

    fill = x.mean()
    for _ in range(rng.integers(0, 3)):  # выпавшие куски звука
        w = int(rng.integers(5, 16))
        a = int(rng.integers(0, max(1, out_len - w)))
        x[a:a + w] = fill
    for _ in range(rng.integers(0, 3)):  # выпавшие полосы частот
        w = int(rng.integers(2, 7))
        a = int(rng.integers(0, N_MELS - w))
        x[:, a:a + w] = fill
    return x
