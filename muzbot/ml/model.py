"""Этап 3. Архитектура нейросети.

Символьный энкодер: строка -> вектор из 128 чисел (длина 1, L2-нормировка).
Строки, которые «похожи по написанию / значению», получают близкие векторы, поэтому
  «imagine dra»  ≈  «imagine dragons»   (обрезано)
  «imgine dragns» ≈ «imagine dragons»   (опечатки)
  «кино» ≈ «kino»                       (транслит)
Работаем посимвольно, а не по словам: так не нужен словарь и устойчиво к опечаткам.

Слои:  Embedding -> BiGRU -> усреднение по символам (с учётом маски) -> Dense -> L2-нормировка
"""
from tensorflow import keras

from core.text import MAX_LEN, VOCAB_SIZE


def build_encoder(max_len=MAX_LEN, vocab_size=VOCAB_SIZE, emb_dim=64, units=128, out_dim=128):
    inp = keras.Input(shape=(max_len,), dtype="int32", name="chars")
    x = keras.layers.Embedding(vocab_size, emb_dim, mask_zero=True, name="char_embedding")(inp)
    x = keras.layers.Bidirectional(keras.layers.GRU(units, return_sequences=True), name="bigru")(x)
    x = keras.layers.GlobalAveragePooling1D(name="mean_pool")(x)  # паддинг (нули) не учитывается
    x = keras.layers.Dense(out_dim, name="projection")(x)
    out = keras.layers.UnitNormalization(axis=-1, name="embedding")(x)
    return keras.Model(inp, out, name="char_encoder")
