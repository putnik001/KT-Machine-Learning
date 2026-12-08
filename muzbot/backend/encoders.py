"""Энкодеры текста -> вектор. Поисковый движок работает с любым из них.

KerasEncoder — наша нейросеть: загружается из файла структуры (json) и файла весов (h5).
TfidfEncoder — запасной вариант без нейросети (и baseline для сравнения в отчёте).
"""
import json
from pathlib import Path

from core.text import ALPHABET, MAX_LEN, encode, normalize


class KerasEncoder:
    name = "keras"
    default_min_score = 0.45

    def __init__(self, structure_path, weights_path, config_path=None):
        from tensorflow import keras  # импорт здесь: без TensorFlow backend всё равно запустится

        self.min_score = self.default_min_score
        if config_path and Path(config_path).exists():
            cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
            if cfg.get("max_len") != MAX_LEN or cfg.get("alphabet") != ALPHABET:
                raise ValueError("Модель обучена с другим алфавитом/длиной — переобучите или обновите core/text.py")
            self.min_score = cfg.get("min_score", self.default_min_score)

        # Этапы 4-5 в обратную сторону: структура из файла + веса из файла
        self.model = keras.models.model_from_json(Path(structure_path).read_text(encoding="utf-8"))
        self.model.load_weights(str(weights_path))

    def encode(self, texts):
        x = encode(list(texts))
        if len(x) <= 8:  # для одиночных запросов прямой вызов быстрее predict()
            return self.model(x, training=False).numpy()
        return self.model.predict(x, batch_size=512, verbose=0)


class TfidfEncoder:
    name = "tfidf"
    default_min_score = 0.25
    # n-граммы легко цепляются за случайные кусочки слов, поэтому SearchEngine дополнительно проверяет,
    # что большая часть слов запроса есть в найденном названии
    min_coverage = 0.6

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.min_score = self.default_min_score
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, lowercase=False)

    def fit(self, texts):
        self.vec.fit([normalize(t) for t in texts])
        return self

    def encode(self, texts):
        return self.vec.transform([normalize(t) for t in texts])
