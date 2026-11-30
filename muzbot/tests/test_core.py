import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.augment import make_query
from core.text import MAX_LEN, base_title, decode, encode, normalize, switch_layout, translit
from ml.dataset import build_dataset
from ml.make_demo_data import make_demo_catalog
from ml.metrics import recall_at_k, suggest_min_score


class TextTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize("  Ёлка,  Remix!! "), "елка remix")

    def test_layout(self):
        self.assertEqual(switch_layout("ghbdtn"), "привет")
        self.assertEqual(switch_layout("привет"), "ghbdtn")
        self.assertEqual(switch_layout("[jhjij"), "хорошо")  # буквы х, ш на клавишах-знаках препинания

    def test_translit(self):
        self.assertEqual(translit("Кино"), "kino")

    def test_base_title(self):
        self.assertEqual(base_title("Believer (Remix)"), "believer")
        self.assertEqual(base_title("Rain - Radio Edit"), "rain")
        self.assertEqual(base_title("Believer Acoustic"), "believer")
        self.assertEqual(base_title("Live Forever"), "live forever")  # название целиком не стираем

    def test_encode_decode(self):
        x = encode(["Imagine Dragons", "а" * 100])
        self.assertEqual(x.shape, (2, MAX_LEN))
        self.assertEqual(decode(x[0]), "imagine dragons")
        self.assertEqual(int((x[1] != 0).sum()), MAX_LEN)


class AugmentTests(unittest.TestCase):
    def test_queries_are_reproducible_and_nonempty(self):
        a = [make_query(["ночь и дорога"], random.Random(5)) for _ in range(3)]
        b = [make_query(["ночь и дорога"], random.Random(5)) for _ in range(3)]
        self.assertEqual(a, b)
        rng = random.Random(1)
        for _ in range(500):
            self.assertGreaterEqual(len(make_query(["ab", "imagine dragons believer"], rng)), 2)


class DatasetTests(unittest.TestCase):
    def test_dataset_and_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tracks.csv"
            make_demo_catalog(40).to_csv(p, index=False)
            ds = build_dataset(p, per_entity_train=3, per_entity_eval=2)
        self.assertEqual(ds.xTrain.shape[1], MAX_LEN)
        self.assertEqual(len(ds.xTrain), len(ds.yTrain))
        # сущности val/test не пересекаются с train
        train_ids, val_ids, test_ids = set(ds.yTrain), set(ds.yVal), set(ds.yTest)
        self.assertFalse(train_ids & val_ids or train_ids & test_ids or val_ids & test_ids)
        # идеальные эмбеддинги -> recall 1.0
        d_emb = np.eye(len(ds.docs), dtype=np.float32)
        self.assertEqual(recall_at_k(d_emb[ds.yVal], d_emb, ds.yVal)["R@1"], 1.0)
        self.assertEqual(suggest_min_score(d_emb[ds.yVal], d_emb, ds.yVal), 1.0)


if __name__ == "__main__":
    unittest.main()
