"""Синтетическая «музыка»: у каждого track_id своя детерминированная мелодия, бас и ударные.

Нужна для демо (без интернета и ключей) и для автотестов всего конвейера распознавания.
Настоящая музыка берётся из Jamendo (ml_audio/prepare_audio.py).
"""
import zlib

import numpy as np

from core.audio import SR

SCALES = [[0, 2, 4, 5, 7, 9, 11], [0, 2, 3, 5, 7, 8, 10], [0, 2, 4, 7, 9], [0, 3, 5, 7, 10]]


def _note(freq, dur, rng):
    t = np.arange(int(dur * SR)) / SR
    wave = sum(a * np.sin(2 * np.pi * freq * (k + 1) * t) for k, a in enumerate(rng.choice([[1, .5, .25, .12], [1, .1, .6, .05], [1, .8, .3, .2]])))
    env = np.minimum(1.0, t * 80) * np.exp(-t * rng.uniform(2.0, 5.0))
    return (wave * env).astype(np.float32)


def synth_track(track_id, seconds=40.0):
    """float32-звук длиной seconds, одинаковый при каждом вызове с одним track_id."""
    rng = np.random.default_rng(zlib.crc32(str(track_id).encode()))
    n = int(seconds * SR)
    out = np.zeros(n + SR, dtype=np.float32)
    scale = SCALES[rng.integers(len(SCALES))]
    root = 110.0 * 2 ** (rng.integers(0, 12) / 12)
    beat = 60.0 / rng.uniform(80, 150)

    # мелодия: случайные ноты шкалы, на каждую фразу из 8 нот — своя последовательность
    pos, phrase = 0.0, [(rng.choice(scale), rng.choice([0.5, 1, 1, 2])) for _ in range(16)]
    i = 0
    while pos < seconds:
        if i % 16 == 0 and rng.random() < 0.5:  # раз в фразу немного меняем мелодию
            phrase[rng.integers(16)] = (rng.choice(scale), rng.choice([0.5, 1, 2]))
        deg, ln = phrase[i % 16]
        note = _note(root * 2 ** ((deg + 12) / 12), ln * beat, rng)
        s = int(pos * SR)
        out[s:s + len(note)] += 0.35 * note[: len(out) - s]
        pos += ln * beat
        i += 1

    # бас
    pos = 0.0
    bass = [rng.choice(scale) for _ in range(8)]
    j = 0
    while pos < seconds:
        note = _note(root / 2 * 2 ** (bass[j % 8] / 12), 2 * beat, rng)
        s = int(pos * SR)
        out[s:s + len(note)] += 0.3 * note[: len(out) - s]
        pos += 2 * beat
        j += 1

    # ударные: «бочка» на каждую долю, «хэт» (шум) на восьмые
    kick_t = np.arange(int(0.12 * SR)) / SR
    kick = (np.sin(2 * np.pi * (140 * np.exp(-kick_t * 25)) * kick_t) * np.exp(-kick_t * 30)).astype(np.float32)
    hat = (rng.standard_normal(int(0.04 * SR)) * np.exp(-np.arange(int(0.04 * SR)) / SR * 90)).astype(np.float32)
    pos = 0.0
    while pos < seconds:
        s = int(pos * SR)
        out[s:s + len(kick)] += 0.5 * kick[: len(out) - s]
        h = int((pos + beat / 2) * SR)
        out[h:h + len(hat)] += 0.12 * hat[: max(0, len(out) - h)]
        pos += beat
    out = out[:n]
    return (out / (np.abs(out).max() + 1e-6) * 0.9).astype(np.float32)


def write_wav(path, wav):
    import wave
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes((np.clip(wav, -1, 1) * 32767).astype(np.int16).tobytes())
