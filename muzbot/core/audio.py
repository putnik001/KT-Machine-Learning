"""Аудио: чтение любого видео/аудио через ffmpeg, log-mel признаки, нарезка на окна.

Общий модуль: те же функции используются и при обучении (ml_audio/), и в backend,
поэтому нейросеть всегда «слышит» звук одинаково.

Схема:  видео -> ffmpeg -> 16 кГц моно -> log-mel спектрограмма (64 полосы, кадр 20 мс)
        -> окна по 3 секунды с шагом 1 секунда -> нейросеть -> вектор на каждое окно
"""
import os
import subprocess
import tempfile
from functools import lru_cache

import numpy as np

SR = 16000
N_FFT = 1024
HOP = 320                      # 20 мс
N_MELS = 64
FMIN, FMAX = 50.0, 7600.0
FRAMES_PER_SEC = SR // HOP     # 50
SEG_FRAMES = 150               # окно 3 секунды
INDEX_HOP_FRAMES = 50          # шаг окон 1 секунда
MIN_CLIP_SEC = 8.0             # короче — мало окон, чтобы уверенно что-то узнать
MAX_DECODE_SEC = 180           # дольше этого из видео не читаем
MAX_QUERY_WINDOWS = 40         # окон запроса не больше (равномерно по всему видео)


class MediaError(Exception):
    """Файл не удалось прочитать как аудио/видео (или в нём нет звука)."""


# ---------------------------------------------------------------- чтение медиа
def decode_media(src, start=0.0, duration=None, timeout=120, local_only=False):
    """Любой видео/аудиофайл или URL -> float32 моно 16 кГц в диапазоне [-1, 1]."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if local_only:
        cmd += ["-protocol_whitelist", "file"]  # файл от пользователя не должен «ходить» по сети
    if start:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(src), "-vn", "-ac", "1", "-ar", str(SR)]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-f", "s16le", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise MediaError("ffmpeg не успел обработать файл") from exc
    except FileNotFoundError as exc:
        raise MediaError("в системе не установлен ffmpeg") from exc
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", "ignore")
        if "Invalid data found" in err or "moov atom" in err or "No such file" in err:
            raise MediaError("не удалось прочитать файл как видео или аудио")
        raise MediaError("в файле нет звуковой дорожки")
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


_PLAYLIST_SIGNATURES = (b"#EXTM3U", b"#EXT-X", b"ffconcat", b"<?xml", b"<MPD", b"[playlist]")


def decode_bytes(data: bytes, duration=None):
    """Загруженный пользователем файл (байты) -> звук. Плейлисты/манифесты отклоняем (безопасность)."""
    head = data[:32].lstrip()
    if any(head.startswith(sig) for sig in _PLAYLIST_SIGNATURES):
        raise MediaError("это не медиафайл")
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        f.write(data)
        path = f.name
    try:
        return decode_media(path, duration=duration, local_only=True)
    finally:
        os.unlink(path)


# ---------------------------------------------------------------- log-mel
def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


@lru_cache(maxsize=1)
def mel_filterbank():
    bins = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    edges = _mel_to_hz(np.linspace(_hz_to_mel(FMIN), _hz_to_mel(FMAX), N_MELS + 2))
    fb = np.zeros((N_MELS, len(bins)), dtype=np.float32)
    for i in range(N_MELS):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        fb[i] = np.maximum(0.0, np.minimum((bins - lo) / (mid - lo), (hi - bins) / (hi - mid)))
    return fb


def logmel(wav) -> np.ndarray:
    """float-звук -> (кадры, 64) логарифм мощности в mel-полосах."""
    wav = np.asarray(wav, dtype=np.float32)
    if len(wav) < N_FFT:
        wav = np.pad(wav, (0, N_FFT - len(wav)))
    window = np.hanning(N_FFT).astype(np.float32)
    fb_t = mel_filterbank().T
    out = []
    step = 60 * SR  # длинные дорожки считаем кусками по минуте — экономим память
    for s in range(0, max(1, len(wav) - N_FFT + 1), step):
        chunk = wav[s:s + step + N_FFT - HOP]
        if len(chunk) < N_FFT:
            break
        frames = np.lib.stride_tricks.sliding_window_view(chunk, N_FFT)[::HOP]
        power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
        out.append(np.log(power.astype(np.float32) @ fb_t + 1e-6))
    return np.concatenate(out, axis=0).astype(np.float32)


def normalize_segments(x):
    """Каждое окно приводим к среднему 0 и разбросу 1 -> не важна громкость записи."""
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean(axis=(-2, -1), keepdims=True)
    std = x.std(axis=(-2, -1), keepdims=True)
    return (x - mean) / (std + 1e-5)


def windows(mel, seg=SEG_FRAMES, hop=INDEX_HOP_FRAMES):
    """(кадры, 64) -> (окна, seg, 64) и номера секунд начала окон."""
    if len(mel) < seg:
        return np.zeros((0, seg, mel.shape[1]), np.float32), np.zeros(0, np.int32)
    view = np.lib.stride_tricks.sliding_window_view(mel, seg, axis=0)[::hop]  # (n, 64, seg)
    starts = np.arange(len(view), dtype=np.int32) * hop // FRAMES_PER_SEC
    return np.ascontiguousarray(view.transpose(0, 2, 1)), starts


def is_silent(raw_segs, min_std=0.3):
    """Окна без звука (ровная тишина) не несут информации — пропускаем."""
    return raw_segs.std(axis=(-2, -1)) < min_std


def segments_from_mel(mel, hop=INDEX_HOP_FRAMES):
    """log-mel -> (нормализованные окна, секунды начала). Тишина отброшена."""
    segs, times = windows(mel, hop=hop)
    keep = ~is_silent(segs)
    return normalize_segments(segs[keep]), times[keep]


def track_windows(wav, hop=INDEX_HOP_FRAMES):
    """Звук целиком -> (нормализованные окна, секунды начала)."""
    return segments_from_mel(logmel(wav), hop)
