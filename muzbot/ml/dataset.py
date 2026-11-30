"""Этап 2. Загрузчик датасета: из каталога треков делаем xTrain / xVal / xTest.

Идея обучения («поиск по смыслу», а не по точному совпадению):
  * «Сущность» каталога = артист (текст: «imagine dragons») или трек (текст: «believer imagine dragons»).
  * Вход нейросети x  = «грязный» запрос пользователя (обрезанный, с опечатками), закодированный в числа.
  * Ответ y           = номер сущности каталога, которую человек имел в виду.
  * docs_x            = закодированные правильные тексты всех сущностей (с ними сравниваем запрос).

Разбиение train/val/test делается по сущностям: сущности из val/test сеть на обучении не видела,
поэтому метрики честно показывают, как она справится с новыми названиями.

Запуск: python -m ml.dataset --catalog artifacts/tracks.csv --out artifacts/dataset.npz
"""
import argparse
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from core.augment import make_query
from core.text import MAX_LEN, encode, normalize


@dataclass
class Dataset:
    docs: np.ndarray      # (E,) тексты сущностей каталога
    kinds: np.ndarray     # (E,) 'artist' | 'track'
    docs_x: np.ndarray    # (E, MAX_LEN) закодированные тексты
    xTrain: np.ndarray
    yTrain: np.ndarray
    xVal: np.ndarray
    yVal: np.ndarray
    xTest: np.ndarray
    yTest: np.ndarray


def build_entities(tracks: pd.DataFrame):
    """-> список (kind, doc, sources). sources — как человек может назвать это в запросе."""
    entities, seen = [], set()
    for artist in tracks["artist"].fillna("").astype(str).unique():
        a = normalize(artist)
        if a and a not in seen:
            seen.add(a)
            entities.append(("artist", a, [a]))
    for row in tracks.fillna("").itertuples():
        t, a = normalize(row.title), normalize(row.artist)
        doc = f"{t} {a}".strip()
        if not t or doc in seen:
            continue
        seen.add(doc)
        # запрос по треку: только название / «название исполнитель» / «исполнитель название»
        entities.append(("track", doc, [t, doc, f"{a} {t}"]))
    return entities


def make_queries(entities, idx, per_entity, seed, artist_boost=3):
    """Для каждой сущности из idx генерируем per_entity запросов (артистов больше: их ищут чаще)."""
    rng = random.Random(seed)
    texts, ys = [], []
    for i in idx:
        kind, _, sources = entities[i]
        n = per_entity * (artist_boost if kind == "artist" else 1)
        for _ in range(n):
            texts.append(make_query(sources, rng))
            ys.append(i)
    order = np.random.default_rng(seed).permutation(len(texts))
    x = encode(texts)[order]
    y = np.array(ys, dtype=np.int32)[order]
    return x, y


def build_dataset(catalog_path, per_entity_train=12, per_entity_eval=4, seed=42) -> Dataset:
    tracks = pd.read_csv(catalog_path, dtype=str)
    entities = build_entities(tracks)
    n = len(entities)

    perm = np.random.default_rng(seed).permutation(n)
    n_val = n_test = max(1, int(n * 0.1))
    val_idx, test_idx, train_idx = perm[:n_val], perm[n_val:n_val + n_test], perm[n_val + n_test:]

    xTrain, yTrain = make_queries(entities, train_idx, per_entity_train, seed + 1)
    xVal, yVal = make_queries(entities, val_idx, per_entity_eval, seed + 2)
    xTest, yTest = make_queries(entities, test_idx, per_entity_eval, seed + 3)

    docs = np.array([e[1] for e in entities])
    return Dataset(
        docs=docs,
        kinds=np.array([e[0] for e in entities]),
        docs_x=encode(list(docs)),
        xTrain=xTrain, yTrain=yTrain, xVal=xVal, yVal=yVal, xTest=xTest, yTest=yTest,
    )


def save_dataset(ds: Dataset, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **ds.__dict__)


def load_dataset(path) -> Dataset:
    z = np.load(path, allow_pickle=False)
    return Dataset(**{k: z[k] for k in Dataset.__dataclass_fields__})


def describe(ds: Dataset) -> str:
    return (
        f"сущностей в каталоге: {len(ds.docs)} "
        f"(артистов {int((ds.kinds == 'artist').sum())}, треков {int((ds.kinds == 'track').sum())})\n"
        f"xTrain {ds.xTrain.shape}, yTrain {ds.yTrain.shape}\n"
        f"xVal   {ds.xVal.shape}, yVal   {ds.yVal.shape}\n"
        f"xTest  {ds.xTest.shape}, yTest  {ds.yTest.shape}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="artifacts/tracks.csv")
    ap.add_argument("--out", default="artifacts/dataset.npz")
    args = ap.parse_args()
    dataset = build_dataset(args.catalog)
    save_dataset(dataset, args.out)
    print(describe(dataset))
    print("сохранено ->", args.out)
