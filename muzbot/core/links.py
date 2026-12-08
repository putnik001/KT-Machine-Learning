"""Ссылки «послушать» для треков без аудиофайла: страница в Apple Music (если известна) и поиск по трекам
в популярных сервисах. Это обычные ссылки на страницы поиска, ничего не скачивается и не пересылается."""
from urllib.parse import quote


def listen_links(artist, title, apple_url=""):
    q = quote(f"{artist} {title}".strip(), safe="")
    links = []
    if apple_url and apple_url.startswith(("http://", "https://")):
        links.append(("🍎 Apple Music", apple_url))
    links += [
        ("▶️ YouTube Music", f"https://music.youtube.com/search?q={q}"),
        ("🟡 Яндекс Музыка", f"https://music.yandex.ru/search?text={q}"),
        ("🟢 Spotify", f"https://open.spotify.com/search/{q}"),
    ]
    return links
