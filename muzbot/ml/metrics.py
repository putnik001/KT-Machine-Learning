"""Метрики поиска. Чистый numpy: работает и с плотными векторами нейросети, и с разреженными TF-IDF."""
import numpy as np
from scipy import sparse


def _dense(m):
    return m.toarray() if sparse.issparse(m) else np.asarray(m)


def recall_at_k(q_emb, d_emb, y, ks=(1, 5, 10), chunk=1024):
    """Доля запросов, у которых правильная сущность попала в топ-k по косинусной близости.
    Векторы должны быть L2-нормированы (тогда скалярное произведение = косинус)."""
    n_docs = d_emb.shape[0]
    kmax = min(max(ks), n_docs)
    hits = {k: 0 for k in ks}
    for s in range(0, q_emb.shape[0], chunk):
        sims = _dense(q_emb[s:s + chunk] @ d_emb.T)
        top = np.argpartition(-sims, kmax - 1, axis=1)[:, :kmax]
        rows = np.arange(len(top))[:, None]
        top = top[rows, np.argsort(-sims[rows, top], axis=1)]
        truth = y[s:s + chunk, None]
        for k in ks:
            hits[k] += int((top[:, :min(k, kmax)] == truth).any(axis=1).sum())
    return {f"R@{k}": round(hits[k] / q_emb.shape[0], 4) for k in ks}


def suggest_min_score(q_emb, d_emb, y, percentile=5):
    """Порог уверенности для бота: 5-й процентиль косинуса между запросом и ПРАВИЛЬНОЙ сущностью.
    Ниже порога результат считается случайным и не показывается."""
    q = _dense(q_emb)
    d = _dense(d_emb)
    true_cos = np.einsum("ij,ij->i", q, d[y])
    return round(float(np.percentile(true_cos, percentile)), 3)
