"""Поисковый движок: запрос -> нейросеть (predict) -> ближайшие артисты и треки.

Идея: все артисты и треки каталога один раз превращаются в векторы. Запрос пользователя превращается
в вектор тем же энкодером, и ищем ближайшие по косинусной близости.
"""
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from scipy import sparse

from core.text import base_title, normalize, switch_layout

TRACK_FIELDS = ["track_id", "title", "artist_id", "artist", "album", "duration", "audio_url", "image_url", "link_url", "source"]


def token_coverage(query: str, doc: str) -> float:
    """Какая доля слов запроса есть в найденном названии (целиком, кусочком или с опечаткой).

    Защита запасного поиска по символьным n-граммам: «come as you are» похоже на «Cosmic Comets» только
    кусочком «come». Слов, которые нашлись, — треть, значит это случайность, а не то, что искал человек."""
    q = [t for t in normalize(query).split() if len(t) >= 3] or normalize(query).split()
    d = normalize(doc).split()
    if not q or not d:
        return 0.0

    def found(t):
        for w in d:
            if t in w or (len(w) >= 3 and w in t):
                return True
            if len(t) >= 4 and len(w) >= 4 and SequenceMatcher(None, t, w).ratio() >= 0.8:
                return True
        return False

    return sum(found(t) for t in q) / len(q)


def _scores(Q, D):
    S = Q @ D.T
    return S.toarray() if sparse.issparse(S) else np.asarray(S)


def _topk(scores, k):
    k = min(k, len(scores))
    if k <= 0:
        return np.array([], dtype=int)
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])]


class SearchEngine:
    def __init__(self, tracks: pd.DataFrame, encoder, min_score=None, version_sim=0.85):
        t = tracks.fillna("").copy().reset_index(drop=True)
        for col in ("link_url", "source"):  # каталоги, собранные раньше, этих колонок не имеют
            if col not in t.columns:
                t[col] = ""
        for col in ("track_id", "artist_id"):
            t[col] = t[col].astype(str)
        t["duration"] = pd.to_numeric(t["duration"], errors="coerce").fillna(0).astype(int)
        self.tracks = t
        self.records = t[TRACK_FIELDS].to_dict("records")
        self.track_idx = {tid: i for i, tid in enumerate(t["track_id"])}

        self.artists = (
            t.groupby("artist_id", sort=False)
            .agg(artist=("artist", "first"), n_tracks=("track_id", "size"))
            .reset_index()
        )
        self.artist_pos = {aid: i for i, aid in enumerate(self.artists["artist_id"])}
        self.artist_rows = {aid: np.asarray(rows) for aid, rows in t.groupby("artist_id", sort=False).indices.items()}

        artist_docs = [normalize(a) for a in self.artists["artist"]]
        track_docs = [f"{normalize(r.title)} {normalize(r.artist)}".strip() for r in t.itertuples()]
        title_docs = [base_title(x) for x in t["title"]]
        self.by_base = {}
        for i, key in enumerate(title_docs):
            if key:
                self.by_base.setdefault(key, []).append(i)

        self.encoder = encoder
        if hasattr(encoder, "fit"):
            encoder.fit(artist_docs + track_docs + title_docs)
        self.A = encoder.encode(artist_docs)
        self.T = encoder.encode(track_docs)
        self.V = encoder.encode(title_docs)  # названия без remix/live — для поиска версий

        self.min_score = min_score if min_score is not None else getattr(encoder, "min_score", 0.3)
        self.min_coverage = getattr(encoder, "min_coverage", 0.0)  # проверка слов — только у запасного TF-IDF
        self.version_sim = version_sim

    # ---------- predict ----------
    def search(self, query, k_tracks=10, k_artists=3):
        query = str(query).strip()[:100]
        empty = {"query": query, "query_fixed": None, "mode": "none", "artists": [], "tracks": []}
        if len(normalize(query)) < 2 and len(query) < 2:
            return empty

        # Вариант запроса, набранный в неверной раскладке ("ghbdtn" -> "привет")
        variants = [query]
        switched = switch_layout(query)
        if normalize(switched) and normalize(switched) != normalize(query):
            variants.append(switched)

        Q = self.encoder.encode(variants)
        sA, sT = _scores(Q, self.A), _scores(Q, self.T)
        best = np.maximum(sA.max(axis=1), sT.max(axis=1))
        v = 1 if len(variants) > 1 and best[1] > best[0] + 0.05 else 0

        text = variants[v]
        cov = self.min_coverage
        artists = [
            {**self._artist(j), "score": round(float(sA[v][j]), 3)}
            for j in _topk(sA[v], k_artists)
            if sA[v][j] >= self.min_score and (not cov or token_coverage(text, self.artists.iloc[j]["artist"]) >= cov)
        ]
        tracks = [
            {**self.records[j], "score": round(float(sT[v][j]), 3)}
            for j in _topk(sT[v], k_tracks)
            if sT[v][j] >= self.min_score
            and (not cov or token_coverage(text, f"{self.records[j]['title']} {self.records[j]['artist']}") >= cov)
        ]
        if not artists and not tracks:
            return empty
        # артист выигрывает, если он совпал с запросом не хуже лучшего трека
        mode = "artist" if artists and (not tracks or artists[0]["score"] >= tracks[0]["score"] - 0.03) else "track"
        return {
            "query": query,
            "query_fixed": normalize(variants[v]) if v == 1 else None,
            "mode": mode,
            "artists": artists,
            "tracks": tracks,
        }

    # ---------- каталог ----------
    def _artist(self, j):
        r = self.artists.iloc[j]
        return {"artist_id": r["artist_id"], "artist": r["artist"], "n_tracks": int(r["n_tracks"])}

    def get_track(self, track_id):
        i = self.track_idx.get(str(track_id))
        return None if i is None else self.records[i]

    def get_tracks(self, track_ids):
        return [self.records[self.track_idx[t]] for t in map(str, track_ids) if t in self.track_idx]

    def artist_tracks(self, artist_id, offset=0, limit=8):
        rows = self.artist_rows.get(str(artist_id))
        if rows is None:
            return None
        j = self.artist_pos[str(artist_id)]
        return {
            "artist": self._artist(j),
            "total": int(len(rows)),
            "offset": offset,
            "tracks": [self.records[i] for i in rows[offset:offset + limit]],
        }

    def similar_versions(self, track_id, k=8):
        """Другие версии той же песни: ремиксы, live, акустика, каверы других групп."""
        i = self.track_idx.get(str(track_id))
        if i is None:
            return None
        found = [j for j in self.by_base.get(base_title(self.records[i]["title"]), []) if j != i]
        sims = _scores(self.V[i:i + 1], self.V)[0]
        for j in _topk(sims, k * 3 + 1):
            if j != i and j not in found and sims[j] >= self.version_sim:
                found.append(int(j))
        return [self.records[j] for j in found[:k]]
