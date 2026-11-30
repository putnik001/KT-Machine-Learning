"""Избранное и плейлисты пользователей (SQLite). user_id — строка: id в Telegram или 'web:<uuid>' на сайте."""
import sqlite3
import threading
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS favorites (
    user_id TEXT NOT NULL, track_id TEXT NOT NULL, added_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (user_id, track_id));
CREATE TABLE IF NOT EXISTS playlists (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, name TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP, UNIQUE (user_id, name));
CREATE TABLE IF NOT EXISTS playlist_tracks (
    playlist_id INTEGER NOT NULL REFERENCES playlists(id) ON DELETE CASCADE,
    track_id TEXT NOT NULL, added_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (playlist_id, track_id));
"""


class Storage:
    def __init__(self, path=":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()

    def _run(self, sql, args=()):
        with self.lock:
            cur = self.db.execute(sql, args)
            self.db.commit()
            return cur

    def _all(self, sql, args=()):
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    # ----- избранное -----
    def add_favorite(self, user, track_id):
        self._run("INSERT OR IGNORE INTO favorites (user_id, track_id) VALUES (?, ?)", (user, str(track_id)))

    def remove_favorite(self, user, track_id):
        self._run("DELETE FROM favorites WHERE user_id = ? AND track_id = ?", (user, str(track_id)))

    def is_favorite(self, user, track_id):
        return bool(self._all("SELECT 1 FROM favorites WHERE user_id = ? AND track_id = ?", (user, str(track_id))))

    def favorites(self, user):
        return [r[0] for r in self._all(
            "SELECT track_id FROM favorites WHERE user_id = ? ORDER BY added_at DESC, rowid DESC", (user,))]

    # ----- плейлисты -----
    def create_playlist(self, user, name):
        """Возвращает id плейлиста (если с таким именем уже есть — вернёт существующий)."""
        name = name.strip()[:60]
        self._run("INSERT OR IGNORE INTO playlists (user_id, name) VALUES (?, ?)", (user, name))
        return self._all("SELECT id FROM playlists WHERE user_id = ? AND name = ?", (user, name))[0][0]

    def playlists(self, user):
        rows = self._all(
            "SELECT p.id, p.name, COUNT(t.track_id) FROM playlists p "
            "LEFT JOIN playlist_tracks t ON t.playlist_id = p.id "
            "WHERE p.user_id = ? GROUP BY p.id ORDER BY p.id", (user,))
        return [{"id": r[0], "name": r[1], "n_tracks": r[2]} for r in rows]

    def playlist(self, user, playlist_id):
        row = self._all("SELECT id, name FROM playlists WHERE id = ? AND user_id = ?", (playlist_id, user))
        if not row:
            return None
        ids = [r[0] for r in self._all(
            "SELECT track_id FROM playlist_tracks WHERE playlist_id = ? ORDER BY added_at, rowid", (playlist_id,))]
        return {"id": row[0][0], "name": row[0][1], "track_ids": ids}

    def add_to_playlist(self, user, playlist_id, track_id):
        if not self._all("SELECT 1 FROM playlists WHERE id = ? AND user_id = ?", (playlist_id, user)):
            return False
        self._run("INSERT OR IGNORE INTO playlist_tracks (playlist_id, track_id) VALUES (?, ?)",
                  (playlist_id, str(track_id)))
        return True

    def remove_from_playlist(self, user, playlist_id, track_id):
        if not self._all("SELECT 1 FROM playlists WHERE id = ? AND user_id = ?", (playlist_id, user)):
            return False
        self._run("DELETE FROM playlist_tracks WHERE playlist_id = ? AND track_id = ?", (playlist_id, str(track_id)))
        return True

    def delete_playlist(self, user, playlist_id):
        return self._run("DELETE FROM playlists WHERE id = ? AND user_id = ?", (playlist_id, user)).rowcount > 0
