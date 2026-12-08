"""Базовая линия без нейросети (TF-IDF по символьным n-граммам) — для честного сравнения в отчёте."""
from sklearn.feature_extraction.text import TfidfVectorizer

from core.text import decode
from ml.dataset import Dataset
from ml.metrics import recall_at_k


def tfidf_baseline(ds: Dataset, ks=(1, 5, 10)):
    docs = [str(d) for d in ds.docs]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, lowercase=False)
    vec.fit(docs)
    D = vec.transform(docs)
    out = {}
    for name, x, y in (("val", ds.xVal, ds.yVal), ("test", ds.xTest, ds.yTest)):
        Q = vec.transform([decode(row) for row in x])
        out[name] = recall_at_k(Q, D, y, ks)
    return out
