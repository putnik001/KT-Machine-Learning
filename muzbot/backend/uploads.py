"""Свои треки пользователя: загрузка, проверка, перекодирование в MP3, хранение, раздача.

Безопасность (файл приходит от незнакомого человека):
* имя файла от пользователя НЕ используется на диске — только случайный id;
* файл обязан содержать аудиодорожку (ffprobe), плейлисты и манифесты отклоняются, сети ffmpeg не видит;
* всё перекодируется в MP3: на диске лежит только наш MP3, а не присланный контейнер, а метаданные удаляются;
* раздаётся всегда как audio/mpeg c nosniff: подделанный под музыку HTML в браузере не выполнится;
* есть квоты на число и размер треков и ограничение длительности.
"""
import hashlib
import json
import re
import subprocess
import tempfile
import uuid
from pathlib import Path

from core.audio import _PLAYLIST_SIGNATURES

_CTRL = re.compile(r"[\x00-\x1f\x7f]")


class UploadError(Exception):
    def __init__(self, msg, code=422):
        super().__init__(msg)
        self.code = code


def _clean(text, default, limit=120):
    text = _CTRL.sub(" ", str(text or "")).strip()
    text = re.sub(r"\s+", " ", text)[:limit].strip()
    return text or default


def user_hash(uid):
    return hashlib.sha256(str(uid).encode()).hexdigest()[:16]


def make_artist_id(uid, artist):
    return "u" + user_hash(uid) + hashlib.sha1(artist.lower().encode()).hexdigest()[:6]


class UploadStore:
    def __init__(self, storage, root, max_user_mb=300, max_tracks=300, max_minutes=45):
        self.storage, self.root = storage, Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_user_bytes, self.max_tracks, self.max_sec = max_user_mb * 1024 * 1024, max_tracks, max_minutes * 60

    # ---------- добавление ----------
    def add(self, uid, data: bytes, filename="", title=None, artist=None):
        n, used = self.storage.upload_usage(uid)
        if n >= self.max_tracks:
            raise UploadError(f"достигнут предел: {self.max_tracks} треков. Удалите ненужные.", 409)
        if used + len(data) > self.max_user_bytes * 1.2:  # перекодированный файл обычно меньше исходного
            raise UploadError("не хватает места в вашей библиотеке. Удалите ненужные треки.", 409)
        head = data[:32].lstrip()
        if any(head.startswith(sig) for sig in _PLAYLIST_SIGNATURES):
            raise UploadError("это не аудиофайл")

        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            src = Path(tmp) / "in.bin"
            src.write_bytes(data)
            info = self._probe(src)
            tid = "up" + uuid.uuid4().hex[:16]
            out_dir = self.root / user_hash(uid)
            out_dir.mkdir(exist_ok=True)
            out = out_dir / f"{tid}.mp3"
            self._transcode(src, out)

        tags = {k.lower(): v for k, v in (info["format"].get("tags") or {}).items()}
        stem = Path(str(filename).replace("\\", "/")).stem
        artist = _clean(artist or tags.get("artist") or tags.get("album_artist"), "Моя музыка", 80)
        record = {
            "track_id": tid,
            "title": _clean(title or tags.get("title") or stem, "Без названия"),
            "artist_id": make_artist_id(uid, artist),
            "artist": artist,
            "album": _clean(tags.get("album"), "", 80),
            "duration": int(float(info["format"]["duration"])),
            "audio_url": f"/media/{tid}",
            "image_url": "",
            "link_url": "",
            "source": "upload",
        }
        self.storage.add_upload(uid, record, out.stat().st_size)
        return record

    def _probe(self, path):
        cmd = ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-print_format", "json",
               "-show_format", "-show_streams", str(path)]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=40)
        except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
            raise UploadError("не удалось проверить файл (нужен установленный ffmpeg)", 500) from exc
        if proc.returncode != 0:
            raise UploadError("не удалось прочитать файл как аудио")
        try:
            info = json.loads(proc.stdout)
            duration = float(info["format"]["duration"])
        except (ValueError, KeyError, TypeError) as exc:
            raise UploadError("не удалось определить длительность") from exc
        if not any(s.get("codec_type") == "audio" for s in info.get("streams", [])):
            raise UploadError("в файле нет звуковой дорожки")
        if duration < 1:
            raise UploadError("слишком короткий файл")
        if duration > self.max_sec:
            raise UploadError(f"слишком длинный файл (максимум {self.max_sec // 60} минут)")
        return info

    @staticmethod
    def _transcode(src, out):
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-protocol_whitelist", "file", "-i", str(src),
               "-vn", "-map_metadata", "-1", "-ac", "2", "-c:a", "libmp3lame", "-q:a", "3", str(out)]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=300)
        except subprocess.TimeoutExpired as exc:
            raise UploadError("файл обрабатывается слишком долго") from exc
        if proc.returncode != 0 or not out.exists() or out.stat().st_size == 0:
            out.unlink(missing_ok=True)
            raise UploadError("не удалось обработать звук из файла")

    # ---------- остальное ----------
    def path(self, track_id):
        """Путь к mp3 или None. track_id берётся только из базы, поэтому подстановка путей невозможна."""
        uid = self.storage.upload_owner(str(track_id))
        if uid is None:
            return None
        p = self.root / user_hash(uid) / f"{track_id}.mp3"
        return p if p.is_file() else None

    def update(self, uid, track_id, title=None, artist=None):
        rec = next((r for r in self.storage.uploads(uid) if r["track_id"] == track_id), None)
        if rec is None:
            return None
        if title is not None:
            rec["title"] = _clean(title, rec["title"])
        if artist is not None:
            rec["artist"] = _clean(artist, rec["artist"], 80)
            rec["artist_id"] = make_artist_id(uid, rec["artist"])
        self.storage.update_upload(uid, track_id, rec)
        return rec

    def delete(self, uid, track_id):
        p = self.path(track_id) if self.storage.upload_owner(track_id) == uid else None
        if not self.storage.delete_upload(uid, track_id):
            return False
        if p:
            p.unlink(missing_ok=True)
        return True
