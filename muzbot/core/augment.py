"""Имитация того, как реальные люди вводят запросы.

Из точного названия ("Imagine Dragons Believer") делаем «грязный» запрос:
обрезанный, с опечатками, только часть слов, транслитом. На таких парах
(грязный запрос -> точное название) нейросеть и учится.
"""
import random

from .text import ALPHABET, has_cyrillic, normalize, translit

_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm", "йцукенгшщзхъ", "фывапролджэ", "ячсмитьбю"]
NEIGHBORS = {}
for _row in _ROWS:
    for _i, _c in enumerate(_row):
        NEIGHBORS[_c] = [_row[j] for j in (_i - 1, _i + 1) if 0 <= j < len(_row)]

_LETTERS = [c for c in ALPHABET if c != " " and not c.isdigit()]


def cut_prefix(s: str, rng: random.Random) -> str:
    """Человек начал печатать и остановился: 'imagine dra'."""
    if len(s) <= 3:
        return s
    return s[: rng.randint(3, len(s))].strip()


def cut_words(s: str, rng: random.Random) -> str:
    """Помнит только часть слов: 'dragons' из 'believer imagine dragons'."""
    words = s.split()
    if len(words) < 2:
        return s
    i = rng.randrange(len(words))
    j = rng.randint(i + 1, len(words))
    return " ".join(words[i:j])


def cut_middle(s: str, rng: random.Random) -> str:
    """Кусок из середины: 'agine drag'."""
    if len(s) <= 6:
        return s
    n = rng.randint(4, len(s) - 1)
    i = rng.randint(0, len(s) - n)
    return s[i:i + n].strip()


def typo(s: str, rng: random.Random) -> str:
    """Одна опечатка: пропуск, перестановка, соседняя клавиша, повтор, лишняя буква."""
    if len(s) < 3:
        return s
    i = rng.randrange(len(s))
    c = s[i]
    op = rng.choice(["drop", "swap", "neighbor", "double", "insert"])
    if op == "drop":
        return s[:i] + s[i + 1:]
    if op == "swap" and i < len(s) - 1:
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]
    if op == "neighbor" and c in NEIGHBORS:
        return s[:i] + rng.choice(NEIGHBORS[c]) + s[i + 1:]
    if op == "double":
        return s[:i] + c + s[i:]
    if op == "insert":
        return s[:i] + rng.choice(_LETTERS) + s[i:]
    return s


def make_query(sources, rng: random.Random) -> str:
    """sources — варианты правильного текста (название, «исполнитель название», ...)."""
    base = normalize(rng.choice(sources))
    s = base

    r = rng.random()
    if r < 0.15:
        pass  # иногда вводят точно
    elif r < 0.55:
        s = cut_prefix(s, rng)
    elif r < 0.80:
        s = cut_words(s, rng)
    else:
        s = cut_middle(s, rng)

    r = rng.random()
    if r < 0.30:
        s = typo(s, rng)
    elif r < 0.40:
        s = typo(typo(s, rng), rng)

    if has_cyrillic(s) and rng.random() < 0.07:
        s = translit(s)  # "кино" -> "kino"

    s = normalize(s)
    return s if len(s) >= 2 else base
