"""Онлайн-поиск: любая музыка, а не только то, что лежит в нашем каталоге.

* ITunesLive  — iTunes Search API (миллионы треков, без ключа): названия, исполнители, ссылка на трек.
                Аудио не даёт (условия Apple): бот присылает ссылку «послушать».
* JamendoLive — (по желанию, нужен JAMENDO_CLIENT_ID) свободная музыка с mp3: её бот присылает файлом.

Защита от блокировок и «падения» сети: не больше ~18 запросов в минуту (лимит iTunes ≈ 20), кэш ответов на час,
таймауты. Если онлайн-источник недоступен, бот продолжает работать по локальному каталогу.
"""
import os
import threading
import time
from collections import OrderedDict

import requests

from core.text import normalize
from ml.collect_itunes import is_junk, row_from_result


class LiveError(Exception):
    """Онлайн-источник сейчас недоступен или мы упёрлись в лимит запросов."""

    def __init__(self, msg, busy=False):
        super().__init__(msg)
        self.busy = busy


class Throttle:
    def __init__(self, per_minute=18):
        self.per_minute, self.calls, self.lock = per_minute, [], threading.Lock()

    def acquire(self, max_wait=6.0):
        deadline = time.monotonic() + max_wait
        while True:
            with self.lock:
                now = time.monotonic()
                self.calls = [t for t in self.calls if now - t < 60]
                if len(self.calls) < self.per_minute:
                    self.calls.append(now)
                    return True
                wait = 60 - (now - self.calls[0])
            if time.monotonic() + min(wait, 0.5) > deadline:
                return False
            time.sleep(min(wait, 0.5))


class TTLCache:
    def __init__(self, ttl=3600, maxsize=2000):
        self.ttl, self.maxsize, self.data, self.lock = ttl, maxsize, OrderedDict(), threading.Lock()

    def get(self, key):
        with self.lock:
            item = self.data.get(key)
            if item and item[0] > time.monotonic():
                self.data.move_to_end(key)
                return item[1]
            self.data.pop(key, None)
            return None

    def put(self, key, value):
        with self.lock:
            self.data[key] = (time.monotonic() + self.ttl, value)
            while len(self.data) > self.maxsize:
                self.data.popitem(last=False)


def default_fetch(url, params, timeout):
    r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": "MuzBot/1.0 (student project)"})
    r.raise_for_status()
    return r.json()


class _Source:
    def __init__(self, fetch=None, throttle=None, cache=None, timeout=8, max_wait=6.0):
        self.max_wait = max_wait
        self.fetch = fetch or default_fetch
        self.throttle = throttle or Throttle()
        self.cache = cache or TTLCache()
        self.timeout = timeout

    def _call(self, url, params):
        key = (url, tuple(sorted((k, str(v)) for k, v in params.items() if k != "client_id")))
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        if not self.throttle.acquire(self.max_wait):
            raise LiveError("слишком много запросов, попробуйте через минуту", busy=True)
        try:
            data = self.fetch(url, params, self.timeout)
        except (requests.RequestException, ValueError) as exc:
            raise LiveError(f"онлайн-источник недоступен: {exc}") from exc
        self.cache.put(key, data)
        return data


def dedupe(rows):
    """Одна и та же песня в сборниках/синглах/deluxe — оставляем одну, порядок сохраняем."""
    seen, out = set(), []
    for r in rows:
        k = normalize(r["artist"]) + "|" + normalize(r["title"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


class ITunesLive(_Source):
    API = "https://itunes.apple.com"

    def __init__(self, country=None, **kw):
        super().__init__(**kw)
        self.country = country or os.environ.get("ITUNES_COUNTRY", "us")

    def _country(self, term):
        from core.text import has_cyrillic
        return "ru" if has_cyrillic(term) else self.country

    def songs(self, term, limit=50):
        data = self._call(f"{self.API}/search", {"term": term, "media": "music", "entity": "song",
                                                  "limit": limit, "country": self._country(term)})
        return dedupe([row for r in data.get("results", []) if (row := row_from_result(r))])

    def artists(self, term, limit=5):
        data = self._call(f"{self.API}/search", {"term": term, "media": "music", "entity": "musicArtist",
                                                  "limit": limit, "country": self._country(term)})
        out = []
        for r in data.get("results", []):
            if r.get("artistName") and r.get("artistId") and not is_junk(r["artistName"]):
                out.append({"artist_id": f"it{r['artistId']}", "artist": r["artistName"].strip(), "n_tracks": None})
        return out

    def artist_songs(self, artist_id, limit=200):
        aid = artist_id[2:] if artist_id.startswith("it") else artist_id
        for country in dict.fromkeys([self.country, "ru"]):  # у российских исполнителей песни бывают только в ru-магазине
            data = self._call(f"{self.API}/lookup", {"id": aid, "entity": "song", "limit": limit, "country": country})
            rows = dedupe([row for r in data.get("results", []) if (row := row_from_result(r))])
            if rows:
                return rows
        return []


class JamendoLive(_Source):
    API = "https://api.jamendo.com/v3.0/tracks/"

    def __init__(self, client_id, **kw):
        super().__init__(**kw)
        self.client_id = client_id

    def _rows(self, params):
        from ml.collect_dataset import to_row
        base = {"client_id": self.client_id, "format": "json", "audioformat": "mp31", "imagesize": 200}
        data = self._call(self.API, {**base, **params})
        rows = []
        for r in data.get("results", []):
            row = to_row(r)
            if row["audio_url"] and row["title"] and row["artist"]:
                rows.append({**row, "link_url": ""})
        return dedupe(rows)

    def songs(self, term, limit=10):
        return self._rows({"search": term, "limit": limit, "order": "relevance"})

    def artist_tracks(self, artist_id, limit=200):
        return self._rows({"artist_id": artist_id, "limit": limit, "order": "popularity_total"})


def build_live():
    """(itunes, jamendo) по настройкам окружения. LIVE_SEARCH=0 выключает онлайн-поиск."""
    if os.environ.get("LIVE_SEARCH", "1") == "0":
        return None, None
    jam = os.environ.get("JAMENDO_CLIENT_ID")
    return ITunesLive(), (JamendoLive(jam) if jam else None)
