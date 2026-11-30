"""Этап 1. Сбор датасета: каталог треков из Jamendo (легальная музыка под лицензиями Creative Commons).

Нужен бесплатный client_id: https://devportal.jamendo.com  (создать приложение -> скопировать Client ID).
Jamendo отдаёт прямую ссылку на mp3-поток (поле audio), поэтому бот сможет отправлять сами файлы.

Запуск:
    python -m ml.collect_dataset --client-id XXXX --per-tag 600 --out artifacts/tracks.csv
или   export JAMENDO_CLIENT_ID=XXXX
"""
import argparse
import os
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://api.jamendo.com/v3.0/tracks/"
# Разные жанры, чтобы каталог был разнообразным (по каждому тегу берём самые популярные треки)
TAGS = ["rock", "pop", "electronic", "hiphop", "jazz", "classical", "metal", "folk", "indie",
        "ambient", "lounge", "reggae", "blues", "punk", "soundtrack", "dance", "rnb", "country",
        "latin", "world", "chillout", "house", "techno", "funk", "soul", "acoustic"]
COLUMNS = ["track_id", "title", "artist_id", "artist", "album", "duration", "audio_url", "image_url", "source"]


def fetch_tag(session, client_id, tag, total, pause=0.3):
    results, offset = [], 0
    while offset < total:
        params = {
            "client_id": client_id, "format": "json", "limit": 200, "offset": offset,
            "order": "popularity_total", "imagesize": 200, "audioformat": "mp31",
        }
        if tag:
            params["tags"] = tag
        data = None
        for attempt in range(3):
            try:
                resp = session.get(API, params=params, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                break
            except (requests.RequestException, ValueError) as exc:
                print(f"  [{tag}] ошибка запроса ({exc}), повтор {attempt + 1}/3")
                time.sleep(2 * (attempt + 1))
        if data is None:
            break
        if data.get("headers", {}).get("status") != "success":
            print(f"  [{tag}] API вернул ошибку: {data.get('headers')}")
            break
        batch = data.get("results", [])
        if not batch:
            break
        results.extend(batch)
        offset += 200
        time.sleep(pause)
    return results


def to_row(r):
    return {
        "track_id": str(r.get("id", "")),
        "title": str(r.get("name", "")).strip(),
        "artist_id": str(r.get("artist_id", "")),
        "artist": str(r.get("artist_name", "")).strip(),
        "album": str(r.get("album_name", "") or "").strip(),
        "duration": int(r.get("duration") or 0),
        "audio_url": r.get("audio") or "",
        "image_url": r.get("image") or r.get("album_image") or "",
        "source": "jamendo",
    }


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates("track_id")
    df = df[(df.title != "") & (df.artist != "") & (df.audio_url != "")]
    df = df[(df.title.str.len() <= 80) & (df.artist.str.len() <= 60)]
    # один и тот же трек у одного артиста мог попасть дважды под разными id
    df = df.drop_duplicates(["artist_id", "title"])
    return df.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--client-id", default=os.environ.get("JAMENDO_CLIENT_ID"))
    ap.add_argument("--per-tag", type=int, default=600, help="сколько треков брать по каждому жанру")
    ap.add_argument("--out", default="artifacts/tracks.csv")
    args = ap.parse_args()
    if not args.client_id:
        raise SystemExit("Нужен client_id: --client-id XXXX или переменная JAMENDO_CLIENT_ID")

    session = requests.Session()
    rows = []
    for tag in TAGS:
        got = fetch_tag(session, args.client_id, tag, args.per_tag)
        print(f"{tag:12s} +{len(got)}")
        rows.extend(to_row(r) for r in got)

    df = clean(pd.DataFrame(rows, columns=COLUMNS))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"Готово: {len(df)} треков, {df.artist_id.nunique()} артистов -> {out}")


if __name__ == "__main__":
    main()
