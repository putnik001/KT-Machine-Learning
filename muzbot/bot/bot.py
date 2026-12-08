"""Этап 7 (вариант 1). Telegram-бот — frontend: принимает текст, отправляет в backend, показывает результат.

Запуск (backend уже запущен):   BOT_TOKEN=... python -m bot.bot
Токен выдаёт @BotFather. Адрес backend: переменная BACKEND_URL (по умолчанию http://127.0.0.1:5000).

Логика:
  текст -> backend /api/predict ->
     * нашёлся артист  -> список его треков кнопками (с листанием)
     * нашёлся трек    -> список подходящих треков кнопками
  нажатие на трек -> бот присылает аудио + кнопки: ⭐ избранное, ➕ в плейлист, 🔁 версии, 🎤 все треки артиста
"""
import asyncio
import logging
import os
from io import BytesIO

import aiohttp
from aiogram import Bot, Dispatcher, F
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from aiogram.utils.keyboard import InlineKeyboardBuilder

from core.links import listen_links

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BACKEND = os.environ.get("BACKEND_URL", "http://127.0.0.1:5000").rstrip("/")
PAGE = 8
dp = Dispatcher()


# ---------------------------------------------------------------- клиент backend
class Api:
    def __init__(self):
        self.session: aiohttp.ClientSession | None = None

    async def call(self, method, path, **kw):
        if self.session is None:
            self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
        async with self.session.request(method, BACKEND + path, **kw) as resp:
            return resp.status, await resp.json()

    async def upload(self, path, data: bytes, filename: str):
        """Отправка файла (видео/аудио) в backend. Распознавание длится дольше обычных запросов."""
        if self.session is None:
            self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
        form = aiohttp.FormData()
        form.add_field("file", data, filename=filename)
        async with self.session.post(BACKEND + path, data=form, timeout=aiohttp.ClientTimeout(total=180)) as resp:
            return resp.status, await resp.json()


api = Api()


def uid(obj) -> str:
    return f"tg:{obj.from_user.id}"


def label(t, with_artist=True) -> str:
    mins, secs = divmod(int(t.get("duration") or 0), 60)
    dur = f" · {mins}:{secs:02d}" if t.get("duration") else ""
    text = f"{t['artist']} — {t['title']}" if with_artist else t["title"]
    return (text[:48] + "…" if len(text) > 48 else text) + dur


# ---------------------------------------------------------------- клавиатуры
def tracks_kb(tracks, with_artist=True, extra_rows=(), nav=None):
    kb = InlineKeyboardBuilder()
    for t in tracks:
        kb.row(InlineKeyboardButton(text="🎵 " + label(t, with_artist), callback_data=f"t:{t['track_id']}"))
    if nav:
        kb.row(*nav)
    for row in extra_rows:
        kb.row(*row)
    return kb.as_markup()


def nav_buttons(prefix, offset, total):
    """◀ 1/3 ▶ — prefix например 'ap:12' -> 'ap:12:8'."""
    row = []
    if offset > 0:
        row.append(InlineKeyboardButton(text="◀", callback_data=f"{prefix}:{max(0, offset - PAGE)}"))
    pages = max(1, -(-total // PAGE))
    row.append(InlineKeyboardButton(text=f"{offset // PAGE + 1}/{pages}", callback_data="noop"))
    if offset + PAGE < total:
        row.append(InlineKeyboardButton(text="▶", callback_data=f"{prefix}:{offset + PAGE}"))
    return row


def track_actions_kb(t, is_fav):
    tid = t["track_id"]
    rows = []
    if not t.get("audio_url"):  # файла нет (авторские права) — даём ссылки, где послушать
        links = [InlineKeyboardButton(text=name, url=url)
                 for name, url in listen_links(t["artist"], t["title"], t.get("link_url", ""))]
        rows += [links[i:i + 2] for i in range(0, len(links), 2)]
    rows += [
        [InlineKeyboardButton(text="💔 Убрать из избранного" if is_fav else "⭐ В избранное",
                              callback_data=f"{'unfav' if is_fav else 'fav'}:{tid}"),
         InlineKeyboardButton(text="➕ В плейлист", callback_data=f"pladd:{tid}")],
        [InlineKeyboardButton(text="🔁 Похожие версии", callback_data=f"v:{tid}"),
         InlineKeyboardButton(text="🎤 Все треки артиста", callback_data=f"ap:{t['artist_id']}:0")],
    ]
    return InlineKeyboardMarkup(inline_keyboard=rows)


def artist_label(a):
    n = a.get("n_tracks")
    return f"🎤 {a['artist']}" + (f" ({n})" if n else "")


async def show(cb_or_msg, text, kb):
    """Редактируем сообщение с кнопками (для callback) или отвечаем новым (для текста)."""
    if isinstance(cb_or_msg, CallbackQuery):
        try:
            await cb_or_msg.message.edit_text(text, reply_markup=kb)
        except TelegramBadRequest:  # например, сообщение было аудио — шлём новое
            await cb_or_msg.message.answer(text, reply_markup=kb)
    else:
        await cb_or_msg.answer(text, reply_markup=kb)


# ---------------------------------------------------------------- команды
HELP = (
    "🎧 Я ищу музыку по названию трека или группы — можно неполному и даже с опечатками.\n\n"
    "Просто напишите, например:\n• metallica\n• come as you are\n• ночные вол\n• ghbdtn (раскладка тоже не страшна)\n\n"
    "Ищу любую музыку и любые группы. Если трека нет у меня в каталоге с файлами — дам ссылки, где его послушать.\n\n"
    "🎬 Пришлите видео, голосовое или аудио (от 8 секунд) — я узнаю, какая музыка в нём играет.\n\n"
    "Нажмите на трек — пришлю аудио. Треки можно сохранять ⭐ и собирать в плейлисты.\n\n"
    "/favorites — избранное\n/playlists — плейлисты\n/newplaylist название — создать плейлист"
)


@dp.message(CommandStart())
@dp.message(Command("help"))
async def start(m: Message):
    await m.answer(HELP)


@dp.message(Command("favorites"))
async def cmd_favorites(m: Message):
    await favorites_view(m, uid(m), 0)


@dp.message(Command("playlists"))
async def cmd_playlists(m: Message):
    await playlists_view(m, uid(m))


@dp.message(Command("newplaylist"))
async def cmd_newplaylist(m: Message):
    name = (m.text or "").partition(" ")[2].strip()
    if not name:
        return await m.answer("Напишите название: /newplaylist Для дороги")
    await api.call("POST", f"/api/users/{uid(m)}/playlists", json={"name": name})
    await m.answer(f"✅ Плейлист «{name}» создан. Добавляйте треки кнопкой ➕ под любым треком.")
    await playlists_view(m, uid(m))


# ---------------------------------------------------------------- поиск
@dp.message(F.text & ~F.text.startswith("/"))
async def search(m: Message):
    try:
        _, res = await api.call("POST", "/api/predict", json={"query": m.text, "k": PAGE})
    except aiohttp.ClientError:
        return await m.answer("😵 Сервис поиска сейчас недоступен, попробуйте позже.")

    if res["mode"] == "none":
        if res.get("live_status") == "busy":
            return await m.answer("⏳ Сейчас слишком много запросов к онлайн-поиску. Попробуйте через минуту.")
        if res.get("live_status") == "unavailable":
            return await m.answer("😵 Онлайн-поиск сейчас недоступен, а в моём каталоге этого нет. Попробуйте позже.")
        return await m.answer("Ничего похожего не нашёл 🤷 Попробуйте написать название по-другому.")

    fixed = f"🔤 Исправил раскладку: «{res['query_fixed']}»\n" if res.get("query_fixed") else ""
    pick = res["artists"][1:3] if res["mode"] == "artist" else res["artists"][:2]
    others = [[InlineKeyboardButton(text=artist_label(a), callback_data=f"ap:{a['artist_id']}:0")] for a in pick]

    if res["mode"] == "artist":
        await artist_view(m, res["artists"][0]["artist_id"], 0, prefix=fixed, extra_rows=others)
    else:
        text = fixed + "🎵 Вот что нашёл:"
        await m.answer(text, reply_markup=tracks_kb(res["tracks"], extra_rows=others))


async def artist_view(target, artist_id, offset, prefix="", extra_rows=()):
    status, page = await api.call("GET", f"/api/artists/{artist_id}/tracks", params={"offset": offset, "limit": PAGE})
    if status != 200:
        text = "Онлайн-поиск сейчас недоступен, попробуйте позже." if status == 503 else "Артист не найден"
        return await (target.answer(text) if isinstance(target, Message) else target.message.answer(text))
    nav = nav_buttons(f"ap:{artist_id}", offset, page["total"])
    text = f"{prefix}🎤 {page['artist']['artist']} — треков: {page['total']}"
    kb = tracks_kb(page["tracks"], with_artist=False, nav=nav, extra_rows=extra_rows)
    await show(target, text, kb)


@dp.callback_query(F.data.startswith("ap:"))
async def cb_artist(cb: CallbackQuery):
    _, artist_id, offset = cb.data.split(":")
    await artist_view(cb, artist_id, int(offset))
    await cb.answer()


# ---------------------------------------------------------------- трек
@dp.callback_query(F.data.startswith("t:"))
async def cb_track(cb: CallbackQuery):
    tid = cb.data.split(":", 1)[1]
    status, t = await api.call("GET", f"/api/tracks/{tid}")
    if status != 200:
        return await cb.answer("Трек не найден", show_alert=True)
    _, fav = await api.call("GET", f"/api/users/{uid(cb)}/favorites/{tid}")
    kb = track_actions_kb(t, fav["favorite"])
    await cb.answer("Отправляю…")
    if t.get("audio_url"):
        try:
            await cb.message.answer_audio(audio=t["audio_url"], title=t["title"], performer=t["artist"],
                                          duration=t.get("duration") or None, reply_markup=kb)
            return
        except TelegramBadRequest as exc:
            logging.warning("audio не отправился (%s), шлю ссылку", exc)
        await cb.message.answer(f"🎵 {t['artist']} — {t['title']}\n{t['audio_url']}", reply_markup=kb)
    elif t.get("link_url"):
        # у популярных исполнителей файлов нет: авторские права. Даём название и ссылку на легальное прослушивание
        await cb.message.answer(f"🎵 {t['artist']} — {t['title']}\n"
                                "Это защищённая авторским правом запись, поэтому файл прислать не могу — "
                                "послушать можно по кнопкам ниже 👇", reply_markup=kb)
    else:
        await cb.message.answer(f"🎵 {t['artist']} — {t['title']}\n(в демо-каталоге нет аудиофайлов)", reply_markup=kb)


@dp.callback_query(F.data.startswith(("fav:", "unfav:")))
async def cb_fav(cb: CallbackQuery):
    action, tid = cb.data.split(":", 1)
    adding = action == "fav"
    await api.call("PUT" if adding else "DELETE", f"/api/users/{uid(cb)}/favorites/{tid}")
    _, t = await api.call("GET", f"/api/tracks/{tid}")
    try:
        await cb.message.edit_reply_markup(reply_markup=track_actions_kb(t, adding))
    except TelegramBadRequest:
        pass
    await cb.answer("⭐ Добавлено в избранное" if adding else "Убрано из избранного")


@dp.callback_query(F.data.startswith("v:"))
async def cb_versions(cb: CallbackQuery):
    tid = cb.data.split(":", 1)[1]
    _, res = await api.call("GET", f"/api/tracks/{tid}/versions")
    tracks = res.get("tracks") or []
    await cb.answer()
    if not tracks:
        return await cb.message.answer("Других версий этой песни в каталоге нет.")
    await cb.message.answer("🔁 Похожие версии (ремиксы, live, каверы):", reply_markup=tracks_kb(tracks))


# ---------------------------------------------------------------- избранное и плейлисты
async def favorites_view(target, user, offset):
    _, page = await api.call("GET", f"/api/users/{user}/favorites", params={"offset": offset, "limit": PAGE})
    if not page["total"]:
        return await show(target, "В избранном пока пусто. Нажмите ⭐ под любым треком.", None)
    extra = [[InlineKeyboardButton(text="📥 Собрать плейлист из избранного", callback_data="plfav")]]
    await show(target, f"⭐ Избранное: {page['total']}",
               tracks_kb(page["tracks"], nav=nav_buttons("favs", offset, page["total"]), extra_rows=extra))


@dp.callback_query(F.data.startswith("favs:"))
async def cb_favs(cb: CallbackQuery):
    await favorites_view(cb, uid(cb), int(cb.data.split(":")[1]))
    await cb.answer()


@dp.callback_query(F.data == "plfav")
async def cb_plfav(cb: CallbackQuery):
    from datetime import date
    name = f"Избранное {date.today():%d.%m.%Y}"
    await api.call("POST", f"/api/users/{uid(cb)}/playlists", json={"name": name, "from_favorites": True})
    await cb.answer(f"Создан плейлист «{name}»", show_alert=True)


async def playlists_view(target, user):
    _, res = await api.call("GET", f"/api/users/{user}/playlists")
    kb = InlineKeyboardBuilder()
    for p in res["playlists"]:
        kb.row(InlineKeyboardButton(text=f"📂 {p['name']} ({p['n_tracks']})", callback_data=f"pl:{p['id']}:0"))
    text = "📚 Ваши плейлисты:" if res["playlists"] else "Плейлистов пока нет. Создайте: /newplaylist название"
    await show(target, text, kb.as_markup() if res["playlists"] else None)


@dp.callback_query(F.data == "pls")
async def cb_pls(cb: CallbackQuery):
    await playlists_view(cb, uid(cb))
    await cb.answer()


@dp.callback_query(F.data.startswith("pl:"))
async def cb_playlist(cb: CallbackQuery):
    _, pid, offset = cb.data.split(":")
    status, page = await api.call("GET", f"/api/users/{uid(cb)}/playlists/{pid}",
                                  params={"offset": int(offset), "limit": PAGE})
    if status != 200:
        return await cb.answer("Плейлист не найден", show_alert=True)
    extra = [[InlineKeyboardButton(text="🗑 Удалить плейлист", callback_data=f"pldel:{pid}"),
              InlineKeyboardButton(text="⬅ К плейлистам", callback_data="pls")]]
    await show(cb, f"📂 {page['name']} — треков: {page['total']}",
               tracks_kb(page["tracks"], nav=nav_buttons(f"pl:{pid}", int(offset), page["total"]), extra_rows=extra))
    await cb.answer()


@dp.callback_query(F.data.startswith("pldel:"))
async def cb_pldel(cb: CallbackQuery):
    await api.call("DELETE", f"/api/users/{uid(cb)}/playlists/{cb.data.split(':')[1]}")
    await playlists_view(cb, uid(cb))
    await cb.answer("Плейлист удалён")


@dp.callback_query(F.data.startswith("pladd:"))
async def cb_pladd(cb: CallbackQuery):
    tid = cb.data.split(":", 1)[1]
    _, res = await api.call("GET", f"/api/users/{uid(cb)}/playlists")
    if not res["playlists"]:
        return await cb.answer("Сначала создайте плейлист: /newplaylist название", show_alert=True)
    kb = InlineKeyboardBuilder()
    for p in res["playlists"]:
        kb.row(InlineKeyboardButton(text=f"📂 {p['name']}", callback_data=f"pladd2:{p['id']}:{tid}"))
    await cb.message.answer("В какой плейлист добавить?", reply_markup=kb.as_markup())
    await cb.answer()


@dp.callback_query(F.data.startswith("pladd2:"))
async def cb_pladd2(cb: CallbackQuery):
    _, pid, tid = cb.data.split(":")
    status, _ = await api.call("PUT", f"/api/users/{uid(cb)}/playlists/{pid}/tracks/{tid}")
    await cb.answer("✅ Добавлено" if status == 200 else "Не получилось", show_alert=status != 200)
    await cb.message.delete()


# ---------------------------------------------------------------- музыка из видео
TG_DOWNLOAD_LIMIT = 20 * 1024 * 1024  # больше обычный Bot API скачать не даёт


def _media_of(m: Message):
    """(file_id, размер, имя) для видео / кружка / аудио / голосового / файла-видео; иначе None."""
    if m.video:
        return m.video.file_id, m.video.file_size, m.video.file_name or "video.mp4"
    if m.video_note:
        return m.video_note.file_id, m.video_note.file_size, "note.mp4"
    if m.audio:
        return m.audio.file_id, m.audio.file_size, m.audio.file_name or "audio.mp3"
    if m.voice:
        return m.voice.file_id, m.voice.file_size, "voice.ogg"
    d = m.document
    if d and (d.mime_type or "").startswith(("video/", "audio/")):
        return d.file_id, d.file_size, d.file_name or "file"
    return None


def _mmss(sec):
    return f"{int(sec) // 60}:{int(sec) % 60:02d}"


@dp.message(F.video | F.video_note | F.audio | F.voice | F.document)
async def recognize_media(m: Message, bot: Bot):
    media = _media_of(m)
    if media is None:
        return await m.answer("Пришлите видео или аудио — я узнаю музыку. Или напишите название текстом.")
    file_id, size, name = media
    if size and size > TG_DOWNLOAD_LIMIT:
        return await m.answer("Файл больше 20 МБ — Telegram не даёт боту его скачать. "
                              "Обрежьте видео до 20–30 секунд с музыкой и пришлите снова.")
    wait = await m.answer("🎧 Слушаю…")
    try:
        buf = BytesIO()
        await bot.download(file_id, destination=buf)
        status, res = await api.upload("/api/recognize", buf.getvalue(), name)
    except (aiohttp.ClientError, asyncio.TimeoutError):
        return await wait.edit_text("😵 Не получилось обработать файл, попробуйте ещё раз позже.")
    except TelegramBadRequest:
        return await wait.edit_text("Не смог скачать файл из Telegram. Попробуйте прислать его снова.")

    if status == 503:
        return await wait.edit_text("Распознавание музыки из видео пока не включено на сервере. "
                                    "Название можно написать текстом 🙂")
    if status == 422:
        return await wait.edit_text(f"Не смог прочитать звук из файла: {res.get('error', 'неизвестная ошибка')}.")
    if status != 200:
        return await wait.edit_text("Сервис распознавания сейчас недоступен.")

    if res["status"] == "too_short":
        return await wait.edit_text(f"Слишком короткий фрагмент ({res['duration']} с). Нужно хотя бы {int(res['min_seconds'])} секунд.")
    if res["status"] == "no_audio":
        return await wait.edit_text("В файле тишина — музыки не слышно 🔇")
    if res["status"] == "not_found":
        return await wait.edit_text("🤷 Не узнал эту музыку. Возможно, её нет в каталоге, она тихая или заглушена речью/шумом. "
                                    "Попробуйте фрагмент почище или напишите название текстом.")

    top = res["matches"][0]
    t = top["track"]
    text = (f"🎯 Узнал: {t['artist']} — {t['title']}\n"
            f"Фрагмент примерно с {_mmss(top['offset_sec'])} трека · совпало {top['votes']} из {top['windows']} кусочков")
    if len(res["matches"]) > 1:
        text += "\n\nИли это:"
    await wait.edit_text(text, reply_markup=tracks_kb([x["track"] for x in res["matches"]]))


@dp.callback_query(F.data == "noop")
async def cb_noop(cb: CallbackQuery):
    await cb.answer()


async def main():
    token = os.environ.get("BOT_TOKEN")
    if not token:
        raise SystemExit("Задайте токен бота: BOT_TOKEN=... (выдаёт @BotFather)")
    logging.basicConfig(level=logging.INFO)
    bot = Bot(token)
    try:
        await dp.start_polling(bot)
    finally:
        if api.session:
            await api.session.close()


if __name__ == "__main__":
    asyncio.run(main())
