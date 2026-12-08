"""Общая работа с текстом: нормализация, раскладка клавиатуры, транслит, кодирование в числа.

Этот модуль используется и при обучении (ml/), и при предсказании (backend/),
поэтому лежит отдельно: нейросеть всегда должна видеть текст в одном и том же виде.
"""
import re

import numpy as np

MAX_LEN = 48  # максимальная длина запроса/названия в символах
PAD, UNK = 0, 1
ALPHABET = " abcdefghijklmnopqrstuvwxyz0123456789абвгдежзийклмнопрстуфхцчшщъыьэюя"
CHAR2IDX = {c: i + 2 for i, c in enumerate(ALPHABET)}
IDX2CHAR = {i: c for c, i in CHAR2IDX.items()}
VOCAB_SIZE = len(ALPHABET) + 2  # + PAD и UNK

_RE_JUNK = re.compile(r"[^\w\s]|_", re.UNICODE)
_RE_SPACES = re.compile(r"\s+")
_RE_CYR = re.compile("[а-яё]")
_RE_LAT = re.compile("[a-z]")


def normalize(text) -> str:
    """нижний регистр, ё->е, без знаков препинания, одинарные пробелы."""
    text = str(text).lower().replace("ё", "е")
    text = _RE_JUNK.sub(" ", text)
    return _RE_SPACES.sub(" ", text).strip()


def has_cyrillic(text: str) -> bool:
    return bool(_RE_CYR.search(text))


# ---------- раскладка клавиатуры: "ghbdtn" -> "привет" ----------
_EN = "qwertyuiop[]asdfghjkl;'zxcvbnm,./`"
_RU = "йцукенгшщзхъфывапролджэячсмитьбю.ё"
_EN2RU = str.maketrans(_EN, _RU)
_RU2EN = str.maketrans(_RU, _EN)


def switch_layout(text: str, to: str = "auto") -> str:
    """Перевод набранного в неверной раскладке. to: 'ru' | 'en' | 'auto'."""
    t = str(text).lower()
    if to == "auto":
        to = "ru" if len(_RE_LAT.findall(t)) >= len(_RE_CYR.findall(t)) else "en"
    return t.translate(_EN2RU if to == "ru" else _RU2EN)


# ---------- транслит: "кино" -> "kino" ----------
_TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ж": "zh", "з": "z",
    "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p",
    "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch",
    "ш": "sh", "щ": "sch", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def translit(text: str) -> str:
    return "".join(_TRANSLIT.get(c, c) for c in normalize(text))


# ---------- "базовое" название песни (без remix/live/feat...) ----------
_RE_BRACKETS = re.compile(r"[\(\[\{].*?[\)\]\}]")
_RE_DASH_VERSION = re.compile(
    r"\s[-–—]\s.*(remix|live|acoustic|cover|version|edit|mix|remaster|ремикс|кавер|версия).*$"
)
_RE_TAIL = re.compile(
    r"\s(remix|live|acoustic|cover|radio edit|extended|remastered|remaster|instrumental|"
    r"version|edit|mix|feat|ft|ремикс|кавер|акустика|версия)(\s\w+){0,3}$"
)


def base_title(title: str) -> str:
    """'Believer (Remix)' / 'Believer - Live' / 'Believer Acoustic' -> 'believer'."""
    t = str(title).lower()
    t = _RE_BRACKETS.sub(" ", t)
    t = _RE_DASH_VERSION.sub("", t)
    t = normalize(t)
    stripped = _RE_TAIL.sub("", t).strip()
    return stripped or t


# ---------- кодирование в числа (вход нейросети) ----------
def encode(texts, max_len: int = MAX_LEN) -> np.ndarray:
    """Список строк -> int32 матрица (N, max_len), справа добитая нулями."""
    arr = np.zeros((len(texts), max_len), dtype=np.int32)
    for i, text in enumerate(texts):
        for j, ch in enumerate(normalize(text)[:max_len]):
            arr[i, j] = CHAR2IDX.get(ch, UNK)
    return arr


def decode(row) -> str:
    return "".join(IDX2CHAR.get(int(i), "?") for i in row if int(i) != PAD)


# ---------- обратный транслит: "kino" -> "кино", "zemfira" -> "земфира" ----------
_UNTRANSLIT_DIGRAPHS = [("shch", "щ"), ("sch", "щ"), ("zh", "ж"), ("kh", "х"), ("ts", "ц"), ("ch", "ч"), ("sh", "ш"),
                        ("yu", "ю"), ("ya", "я"), ("yo", "ё"), ("ye", "е")]
_UNTRANSLIT = {"a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "х", "i": "и", "j": "й",
               "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "к", "r": "р", "s": "с", "t": "т",
               "u": "у", "v": "в", "w": "в", "x": "кс", "z": "з"}
_RU_VOWELS = "аеёиоуыэюя"


def untranslit(text: str) -> str:
    t = normalize(text)
    out, i = [], 0
    while i < len(t):
        for lat, ru in _UNTRANSLIT_DIGRAPHS:
            if t.startswith(lat, i):
                out.append(ru)
                i += len(lat)
                break
        else:
            c = t[i]
            if c == "y":  # «mumiy» -> «мумий», но «yes» -> «ыес»: после гласной «й», иначе «ы»
                out.append("й" if out and out[-1] in _RU_VOWELS else "ы")
            else:
                out.append(_UNTRANSLIT.get(c, c))
            i += 1
    return "".join(out)
