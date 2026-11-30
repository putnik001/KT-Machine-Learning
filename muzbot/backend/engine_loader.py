"""Этап 6 (начало): загрузка модели и весов + каталога. Если файлов модели нет — работает запасной TF-IDF."""
import os
from pathlib import Path

import pandas as pd

from backend.encoders import KerasEncoder, TfidfEncoder
from backend.search import SearchEngine


def load_engine() -> SearchEngine:
    root = Path(os.environ.get("ARTIFACTS_DIR", "artifacts"))
    catalog = Path(os.environ.get("CATALOG_PATH", root / "tracks.csv"))
    if catalog.exists():
        tracks = pd.read_csv(catalog, dtype=str)
    else:
        from ml.make_demo_data import make_demo_catalog
        print(f"[backend] каталог {catalog} не найден — использую ДЕМО-каталог (без аудио)")
        tracks = make_demo_catalog()

    structure, weights, config = root / "model_structure.json", root / "model_weights.weights.h5", root / "config.json"
    encoder = None
    if os.environ.get("USE_NN", "1") != "0" and structure.exists() and weights.exists():
        try:
            encoder = KerasEncoder(structure, weights, config)
            print("[backend] нейросеть загружена:", structure.name, "+", weights.name)
        except Exception as exc:  # нет TensorFlow, битые файлы и т.п.
            print(f"[backend] не удалось загрузить нейросеть ({exc!r}) — запасной TF-IDF")
    else:
        print("[backend] файлы модели не найдены — запасной поиск TF-IDF (обучите модель: ml/train_colab.ipynb)")
    encoder = encoder or TfidfEncoder()

    min_score = os.environ.get("MIN_SCORE")
    engine = SearchEngine(tracks, encoder, min_score=float(min_score) if min_score else None)
    print(f"[backend] энкодер={encoder.name}, треков={len(engine.tracks)}, артистов={len(engine.artists)}, "
          f"порог={engine.min_score}")
    return engine
