"""Каталог настоящих треков популярных исполнителей — из iTunes Search API (бесплатно, без ключа).

Берём ТОЛЬКО названия, исполнителей, альбомы, длительность, обложку и ссылку на страницу трека в Apple Music.
Аудио-превью НЕ используем: по условиям Apple превью можно только стримить на странице магазина, нельзя скачивать,
сохранять и пересылать. Поэтому бот присылает такие треки ссылкой (кнопка «Слушать»), а сами аудиофайлы отправляет
только для музыки со свободной лицензией (Jamendo, ml/collect_dataset.py) или вашей собственной.

  python -m ml.collect_itunes --artists ml/seed_artists.txt --out artifacts/tracks.csv --append

Лимит API — около 20 запросов в минуту, поэтому скрипт делает паузы (100 исполнителей ≈ 6 минут).
Источник и условия: https://performance-partners.apple.com/search-api
"""
import argparse
import re
import time
from pathlib import Path

import pandas as pd
import requests

from core.text import normalize

API = "https://itunes.apple.com/search"
COLUMNS = ["track_id", "title", "artist_id", "artist", "album", "duration", "audio_url", "image_url", "source", "link_url"]
# версии, которые засоряют каталог: караоке, трибьюты, «в стиле», кавер-группы
_JUNK = re.compile(r"karaoke|караоке|tribute|made famous|in the style of|originally performed|cover version|"
                   r"instrumental version|cover band|string quartet|vitamin string|rockabye|lullaby|backing track|8-bit",
                   re.I)


def parse_seed(path):
    """[(имя, страна или None)] из файла со списком исполнителей."""
    out, seen = [], set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, country = (p.strip() for p in line.partition("|"))
        if name.lower() not in seen:
            seen.add(name.lower())
            out.append((name, country or None))
    return out


def is_junk(text):
    """Караоке, трибьюты, кавер-группы, «в стиле» и т. п. — не настоящий исполнитель/трек."""
    return bool(_JUNK.search(text or ""))


def row_from_result(r):
    """Один элемент ответа iTunes -> строка каталога; None, если это не песня или это мусорная версия."""
    if r.get("kind") != "song" or not r.get("trackName") or not r.get("artistName") or not r.get("trackId"):
        return None
    if any(is_junk(r.get(k)) for k in ("trackName", "collectionName", "artistName")):
        return None
    return {
        "track_id": f"it{r['trackId']}",
        "title": r["trackName"].strip(),
        "artist_id": f"it{r.get('artistId', '')}",
        "artist": r["artistName"].strip(),
        "album": (r.get("collectionName") or "").strip(),
        "duration": int((r.get("trackTimeMillis") or 0) // 1000),
        "audio_url": "",  # осознанно пусто: см. описание модуля
        "image_url": (r.get("artworkUrl100") or "").replace("http://", "https://"),
        "source": "itunes",
        "link_url": r.get("trackViewUrl", ""),
        # 30-секундный фрагмент: условия Apple разрешают только СТРИМИТЬ его на сайте (без скачивания и пересылки),
        # поэтому он нужен только онлайн-поиску; в CSV-каталог (COLUMNS) он не попадает
        "preview_url": r.get("previewUrl", ""),
    }


def to_rows(results, wanted_artist):
    """Ответ API -> строки каталога. Оставляем только песни именно этого исполнителя."""
    want = normalize(wanted_artist)
    rows = []
    for r in results:
        row = row_from_result(r)
        if row is None:
            continue
        got = normalize(r["artistName"])
        if want in got or got in want:  # чужой исполнитель, «feat.» чужих и т. п. не берём
            rows.append(row)
    return rows


def fetch_artist(session, name, country, limit=200):
    params = {"term": name, "media": "music", "entity": "song", "attribute": "artistTerm",
              "limit": limit, "country": country}
    for attempt in range(3):
        resp = session.get(API, params=params, timeout=30)
        if resp.status_code in (403, 429):  # упёрлись в лимит — ждём дольше
            time.sleep(30 * (attempt + 1))
            continue
        resp.raise_for_status()
        return resp.json().get("results", [])
    return []


def clean(df):
    df = df.drop_duplicates("track_id")
    # одна и та же песня в разных альбомах (сингл, сборник, deluxe) — оставляем одну
    df = df.assign(_k=df.artist.map(normalize) + "|" + df.title.map(normalize)).drop_duplicates("_k").drop(columns="_k")
    return df.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artists", default="ml/seed_artists.txt")
    ap.add_argument("--out", default="artifacts/tracks.csv")
    ap.add_argument("--country", default="us", help="магазин iTunes по умолчанию")
    ap.add_argument("--per-artist", type=int, default=100, help="сколько треков оставлять у исполнителя")
    ap.add_argument("--append", action="store_true", help="добавить к существующему каталогу (например, Jamendo)")
    ap.add_argument("--pause", type=float, default=3.2, help="секунд между запросами (лимит ~20 в минуту)")
    args = ap.parse_args()

    session = requests.Session()
    rows = []
    for i, (name, country) in enumerate(parse_seed(args.artists), 1):
        try:
            got = to_rows(fetch_artist(session, name, country or args.country), name)[: args.per_artist * 2]
        except requests.RequestException as exc:
            print(f"  {name}: ошибка ({exc}), пропускаю")
            got = []
        print(f"[{i}] {name:28s} +{len(got)}")
        rows.extend(got)
        time.sleep(args.pause)

    new = clean(pd.DataFrame(rows, columns=COLUMNS))
    new = new.groupby("artist_id", sort=False).head(args.per_artist)
    out = Path(args.out)
    if args.append and out.exists():
        old = pd.read_csv(out, dtype=str).fillna("")
        for col in COLUMNS:
            if col not in old.columns:
                old[col] = ""
        new = clean(pd.concat([old[COLUMNS], new.astype(str)], ignore_index=True))
    out.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(out, index=False, encoding="utf-8")
    print(f"Готово: {len(new)} треков, {new.artist_id.nunique()} исполнителей -> {out}")


if __name__ == "__main__":
    main()
