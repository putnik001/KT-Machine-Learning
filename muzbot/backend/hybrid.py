"""Единый поиск: ваша библиотека + наш каталог (нейросеть) + онлайн-поиск (любая музыка).

Порядок в выдаче:  1) ваши загруженные треки  2) каталог с аудиофайлами  3) онлайн-находки, отсортированные по
релевантности. Всё найденное онлайн запоминается: у такого трека есть id, его можно добавить в избранное и плейлист.

Как онлайн-поиск «попадает» в нужное (по шагам, каждый следующий — только если предыдущий ничего не дал):
  1. запрос как есть;  2. исправленная раскладка («ghbdtn» → «привет»);  3. обратный транслит («kino» → «кино»);
  4. поиск исполнителя (если песен не нашлось).
Найденное ранжируется: совпадение слов запроса, похожесть написания (опечатки), «начинается с», популярность
(порядок в ответе источника), наличие звука; ремиксы/live без просьбы в запросе опускаются ниже оригинала.
"""
import re
from collections import Counter
from difflib import SequenceMatcher

from backend.live import LiveError
from backend.search import token_coverage
from core.text import base_title, has_cyrillic, normalize, switch_layout, translit, untranslit

_VERSIONY = re.compile(r"\b(live|remix|acoustic|demo|remaster(?:ed)?|version|cover|edit|instrumental|karaoke|mix|"
                       r"ремикс|кавер|версия|акустика)\b")


def _cover(query, doc):
    """Доля слов запроса в названии; для кириллического запроса пробуем ещё и транслит («металлика» ≈ Metallica)."""
    return max(token_coverage(query, doc), token_coverage(translit(query), doc))


def _ratio(a, b):
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def _key(r):
    return normalize(r["artist"]) + "|" + normalize(r["title"])


def relevance(query, t, pos=0):
    """Насколько трек подходит запросу, 0..~1.2. pos — место в ответе источника (популярность)."""
    q, title, art = normalize(query), normalize(t["title"]), normalize(t["artist"])
    both, both2 = f"{title} {art}", f"{art} {title}"
    cover = max(_cover(query, both), _cover(query, title), _cover(query, art))
    fuzzy = max(_ratio(q, title), _ratio(q, art), _ratio(q, both), _ratio(q, both2))
    prefix = 0.1 if any(x.startswith(q) for x in (title, art, both, both2)) else 0.0
    pop = 0.12 / (1 + 0.15 * pos)
    play = 0.06 if t.get("audio_url") else 0.03 if t.get("preview_url") else 0.0
    penalty = 0.0
    wanted = set(_VERSIONY.findall(q))
    if set(_VERSIONY.findall(title)) - wanted:  # «(Live)», «Remix» без просьбы в запросе — ниже оригинала
        penalty = 0.08
    return 0.45 * cover + 0.35 * fuzzy + prefix + pop + play - penalty


class Hybrid:
    def __init__(self, engine, storage, itunes=None, jamendo=None):
        self.engine, self.storage, self.itunes, self.jamendo = engine, storage, itunes, jamendo
        self.live_on = bool(itunes or jamendo)
        sources = set(engine.tracks["source"].unique())
        # демо-каталог — вымышленные группы: при включённом онлайн-поиске он только мешает
        self.use_local = not (self.live_on and sources <= {"demo"})

    # ---------- доступ к трекам (каталог или кэш онлайн-находок/загрузок) ----------
    def get_track(self, track_id):
        t = self.engine.get_track(track_id)
        return t if t is not None else self.storage.cached_tracks([track_id]).get(str(track_id))

    def get_tracks(self, track_ids):
        ids = [str(t) for t in track_ids]
        local = {t: self.engine.get_track(t) for t in ids}
        missing = [t for t, v in local.items() if v is None]
        cached = self.storage.cached_tracks(missing) if missing else {}
        return [local[t] or cached[t] for t in ids if local[t] or t in cached]

    # ---------- поиск ----------
    def search(self, query, k_tracks=10, k_artists=3, uid=None):
        query = str(query).strip()[:100]
        local = (self.engine.search(query, k_tracks, k_artists) if self.use_local
                 else {"query": query, "query_fixed": None, "mode": "none", "artists": [], "tracks": []})
        library = self._library(uid, query)
        status, live_artists, live_tracks, fixed = ("disabled", [], [], None)
        if self.live_on and len(normalize(query)) >= 2:
            status, live_artists, live_tracks, fixed = self._live(query)

        if local["mode"] == "none":
            artists, tracks = live_artists[:k_artists], live_tracks
            mode = self._live_mode(fixed or query, artists, tracks)
            query_fixed, source = fixed, "live"
        else:
            tracks = local["tracks"] + live_tracks
            names = {normalize(a["artist"]) for a in local["artists"]}
            artists = local["artists"] + [a for a in live_artists if normalize(a["artist"]) not in names]
            artists = artists[:k_artists]
            mode, query_fixed = local["mode"], local["query_fixed"]
            source = "catalog+live" if (live_tracks or live_artists) else "catalog"

        seen, merged = set(), []
        for t in library + tracks:  # свои треки выше всех; повторы (каталог + онлайн) убираем
            if _key(t) not in seen:
                seen.add(_key(t))
                merged.append(t)
        merged = merged[:max(k_tracks, len(library))]

        if live_tracks:
            self.storage.cache_tracks(live_tracks)  # чтобы найденное можно было добавить в избранное и плейлист
        if library and mode == "none":
            mode, source = "track", "library"
        if not merged and not artists:
            mode = "none"
        return {"query": query, "query_fixed": query_fixed, "mode": mode, "artists": artists, "tracks": merged,
                "source": source if mode != "none" else None, "live_status": status}

    def _library(self, uid, query):
        if not uid:
            return []
        scored = []
        for r in self.storage.uploads(uid):
            c = _cover(query, f"{r['title']} {r['artist']}")
            if c >= 0.6:
                scored.append((c + 0.3 * _ratio(normalize(query), normalize(r["title"])), r))
        return [r for _, r in sorted(scored, key=lambda x: -x[0])]

    # ---------- онлайн ----------
    def _variants(self, query):
        out, seen = [], set()

        def add(term, fixed=None):
            n = normalize(term)
            if n and n not in seen:
                seen.add(n)
                out.append((term, fixed))
        add(query)
        add(switch_layout(query), normalize(switch_layout(query)))            # «ghbdtn» -> «привет»
        if not has_cyrillic(query):
            add(untranslit(query), normalize(untranslit(query)))               # «kino» -> «кино»
        return out

    def _live(self, query):
        """-> (status, artists, tracks, исправленный запрос). status: ok | unavailable | busy."""
        status = "ok"
        for term, fixed in self._variants(query):
            try:
                tracks = self._online_tracks(term)
                artists = self._artists_from(term, tracks)
                if not tracks and self.itunes:  # песен не нашлось — возможно, ищут исполнителя
                    artists = [a for a in self.itunes.artists(term) if _cover(term, a["artist"]) >= 0.5]
            except LiveError as exc:
                status = "busy" if exc.busy else "unavailable"
                continue
            if artists or tracks:
                return "ok", artists, tracks, fixed
        return status, [], [], None

    def _online_tracks(self, term):
        found = []
        if self.itunes:
            found += [(t, i) for i, t in enumerate(self.itunes.songs(term))]
        if self.jamendo:  # свободная музыка с mp3 — идёт с тем же приоритетом, но с бонусом за наличие аудио
            found += [(t, i) for i, t in enumerate(self.jamendo.songs(term))]
        scored = []
        for t, pos in found:
            cov = max(_cover(term, f"{t['title']} {t['artist']}"), _cover(term, t["artist"]), _cover(term, t["title"]))
            if cov >= 0.5:  # хотя бы половина слов запроса встречается (с учётом опечаток) в треке или исполнителе
                scored.append((relevance(term, t, pos), t))
        out, seen = [], set()
        for _, t in sorted(scored, key=lambda x: -x[0]):
            if _key(t) not in seen:
                seen.add(_key(t))
                out.append(t)
        return out

    @staticmethod
    def _artists_from(term, tracks):
        stats = {}
        for t in tracks:
            aid = t.get("artist_id")
            if not aid or aid in ("it", "u"):
                continue
            st = stats.setdefault(aid, {"artist_id": aid, "artist": t["artist"], "n_tracks": None, "n": 0,
                                        "c": _cover(term, t["artist"])})
            st["n"] += 1
        keep = [a for a in stats.values() if a["c"] >= 0.5]
        keep.sort(key=lambda a: (-a["c"], -a["n"]))
        return [{k: v for k, v in a.items() if k not in ("n", "c")} for a in keep]

    @staticmethod
    def _live_mode(query, artists, tracks):
        q = normalize(query)
        if artists and normalize(artists[0]["artist"]) == q:
            return "artist"
        if tracks and normalize(tracks[0]["title"]) == q:
            return "track"
        if artists and _cover(query, artists[0]["artist"]) >= 0.99:
            return "artist"
        if tracks:
            return "track"
        return "artist" if artists else "none"

    # ---------- страница исполнителя ----------
    def artist_tracks(self, artist_id, offset=0, limit=8):
        res = self.engine.artist_tracks(artist_id, offset, limit)
        if res is not None:
            return res
        aid = str(artist_id)
        if aid.startswith("u") and not aid.startswith("up"):  # исполнитель из ваших загрузок
            rows = self.storage.uploads_by_artist(aid)
        elif aid.startswith("it") and self.itunes:
            rows = self.itunes.artist_songs(aid)
        elif self.jamendo and not aid.startswith(("it", "u")):
            rows = self.jamendo.artist_tracks(aid)
        else:
            return None
        if not rows:
            return None
        self.storage.cache_tracks(rows)
        name = Counter(r["artist"] for r in rows).most_common(1)[0][0]
        return {"artist": {"artist_id": aid, "artist": name, "n_tracks": len(rows)},
                "total": len(rows), "offset": offset, "tracks": rows[offset:offset + limit]}

    # ---------- другие версии песни ----------
    def similar_versions(self, track_id, k=8):
        rec = self.get_track(track_id)
        if rec is None:
            return None
        found = self.engine.similar_versions(track_id, k) or []
        if self.itunes and rec.get("source") != "upload":
            base = base_title(rec["title"])
            for t in self.itunes.songs(f"{base} {rec['artist']}", limit=25):
                same_song = base_title(t["title"]) == base and normalize(rec["artist"]) in normalize(t["artist"])
                if same_song and t["track_id"] != str(track_id) and _key(t) != _key(rec):
                    found.append(t)
            self.storage.cache_tracks(found)
        seen, out = set(), []
        for t in found:
            if t["track_id"] not in seen:
                seen.add(t["track_id"])
                out.append(t)
        return out[:k]
