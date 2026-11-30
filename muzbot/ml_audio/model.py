"""Этап 3 (аудио). Нейросеть: окно звука 3 с (150 кадров x 64 mel-полосы) -> вектор из 128 чисел.

Свёрточная сеть (CNN) «смотрит» на спектрограмму как на картинку: 4 блока Conv -> BatchNorm -> ReLU -> MaxPool.
В конце НЕ усредняем всё в одно число (global pooling), а оставляем сетку 9x4 -> Flatten -> Dense:
так сеть помнит, ГДЕ во времени и по частоте были ноты, а это и есть «отпечаток» песни.
Выход нормирован по длине (L2), поэтому близость двух звуков = скалярное произведение векторов.
"""
from tensorflow import keras

from core.audio import N_MELS, SEG_FRAMES


def build_audio_encoder(seg_frames=SEG_FRAMES, n_mels=N_MELS, out_dim=128, width=32):
    inp = keras.Input(shape=(seg_frames, n_mels, 1), name="mel_window")
    x = inp
    for i, mult in enumerate([1, 2, 4, 8]):
        x = keras.layers.Conv2D(width * mult, 3, padding="same", use_bias=False, name=f"conv{i + 1}")(x)
        x = keras.layers.BatchNormalization(name=f"bn{i + 1}")(x)
        x = keras.layers.ReLU(name=f"relu{i + 1}")(x)
        x = keras.layers.MaxPooling2D(2, name=f"pool{i + 1}")(x)
    x = keras.layers.Flatten(name="flatten")(x)
    x = keras.layers.Dropout(0.2, name="dropout")(x)
    x = keras.layers.Dense(out_dim, name="projection")(x)
    out = keras.layers.UnitNormalization(axis=-1, name="embedding")(x)
    return keras.Model(inp, out, name="audio_encoder")
