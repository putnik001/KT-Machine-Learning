"""Демо-каталог с ВЫМЫШЛЕННЫМИ группами и песнями (без аудио).

Нужен, чтобы весь проект (обучение, backend, бот, сайт) запускался сразу,
без ключей и интернета. Для настоящего проекта используйте ml/collect_dataset.py.

Запуск: python -m ml.make_demo_data --out artifacts/tracks.csv
"""
import argparse
import random
from pathlib import Path

import pandas as pd

EN_ADJ = ["Silver", "Midnight", "Broken", "Electric", "Golden", "Lonely", "Crimson", "Frozen",
          "Wild", "Silent", "Burning", "Neon", "Hollow", "Velvet", "Rusty", "Paper", "Cosmic",
          "Savage", "Gentle", "Hidden", "Atomic", "Dusty", "Lucky", "Rapid"]
EN_NOUN = ["Foxes", "Wolves", "Engines", "Dreamers", "Ghosts", "Riders", "Pilots", "Giants",
           "Echoes", "Rebels", "Sparks", "Waves", "Tigers", "Shadows", "Hearts", "Machines",
           "Comets", "Pirates", "Monks", "Sailors", "Kings", "Bandits", "Lanterns", "Storms"]
RU_ADJ = ["Ночные", "Серебряные", "Холодные", "Северные", "Дикие", "Тихие", "Яркие", "Старые",
          "Железные", "Летние", "Пьяные", "Белые", "Чёрные", "Забытые", "Быстрые", "Цифровые",
          "Лесные", "Тёплые", "Весёлые", "Дальние", "Зимние", "Ржавые", "Золотые", "Бумажные"]
RU_NOUN = ["Волки", "Тени", "Звёзды", "Моряки", "Мосты", "Птицы", "Поезда", "Фонари", "Грозы",
           "Дороги", "Соседи", "Пилоты", "Туманы", "Медведи", "Сны", "Часы", "Огни", "Кошки",
           "Города", "Мечтатели", "Бродяги", "Ветры", "Маяки", "Гитары"]
EN_WORDS = ["Light", "Rain", "Road", "Fire", "Summer", "River", "Gravity", "Mirror", "Home",
            "Ocean", "Highway", "Moon", "Thunder", "Memory", "Paradise", "Silence", "Engine",
            "Garden", "Horizon", "Stranger", "Letters", "Window", "Satellite", "Midnight",
            "Carnival", "Daylight", "Skyline", "Whisper", "Fever", "Harbor"]
EN_VERB = ["Stop", "Forget", "Follow", "Chase", "Wake", "Leave", "Hold", "Break"]
RU_WORDS = ["Ночь", "Дорога", "Огонь", "Дождь", "Весна", "Память", "Город", "Любовь", "Небо",
            "Тишина", "Река", "Ветер", "Зима", "Окно", "Дом", "Мечта", "Море", "Звезда",
            "Осень", "Письмо", "Рассвет", "Метель", "Танцы", "Мост", "Горизонт", "Туман"]
RU_VERB = ["Вернись", "Танцуй", "Забудь", "Догоняй", "Не плачь", "Проснись", "Останься", "Беги"]
CONN = ["и", "без", "для", "над", "после"]
SUFFIX = ["(Remix)", "(Live)", "(Acoustic Version)", "- Radio Edit", "(Instrumental)"]


def _title(rng, ru):
    if ru:
        return rng.choice([
            lambda: rng.choice(RU_WORDS),
            lambda: f"{rng.choice(RU_WORDS)} {rng.choice(CONN)} {rng.choice(RU_WORDS).lower()}",
            lambda: f"{rng.choice(RU_VERB)} {rng.choice(RU_WORDS).lower()}",
        ])()
    return rng.choice([
        lambda: rng.choice(EN_WORDS),
        lambda: f"{rng.choice(EN_WORDS)} {rng.choice(EN_WORDS)}",
        lambda: f"{rng.choice(EN_WORDS)} of {rng.choice(EN_WORDS)}",
        lambda: f"Don't {rng.choice(EN_VERB)} the {rng.choice(EN_WORDS)}",
    ])()


def make_demo_catalog(n_artists: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    names, seen = [], set()
    while len(names) < n_artists:
        ru = rng.random() < 0.4
        if ru:
            name = f"{rng.choice(RU_ADJ)} {rng.choice(RU_NOUN)}"
        else:
            name = rng.choice(["", "The "]) + f"{rng.choice(EN_ADJ)} {rng.choice(EN_NOUN)}"
        if name not in seen:
            seen.add(name)
            names.append((name, ru))

    rows, tid = [], 1
    for aid, (name, ru) in enumerate(names, start=1):
        titles = set()
        for _ in range(rng.randint(5, 12)):
            titles.add(_title(rng, ru))
        for title in titles:
            rows.append((tid, title, aid, name))
            tid += 1
            r = rng.random()
            if r < 0.12:  # другая версия той же песни у того же артиста
                rows.append((tid, f"{title} {rng.choice(SUFFIX)}", aid, name))
                tid += 1
            elif r < 0.17:  # кавер другой группы
                other_aid = rng.randint(1, n_artists)
                if other_aid != aid:
                    rows.append((tid, f"{title} (Cover)", other_aid, names[other_aid - 1][0]))
                    tid += 1

    df = pd.DataFrame(rows, columns=["track_id", "title", "artist_id", "artist"])
    df["album"] = ""
    df["duration"] = [rng.randint(120, 330) for _ in range(len(df))]
    df["audio_url"] = ""  # в демо-данных аудио нет
    df["image_url"] = ""
    df["source"] = "demo"
    return df.sort_values(["artist_id", "track_id"]).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/tracks.csv")
    ap.add_argument("--artists", type=int, default=300)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    catalog = make_demo_catalog(args.artists)
    catalog.to_csv(out, index=False, encoding="utf-8")
    print(f"Демо-каталог: {len(catalog)} треков, {catalog.artist_id.nunique()} артистов -> {out}")
