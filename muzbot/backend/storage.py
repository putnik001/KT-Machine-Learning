"""Избранное и плейлисты пользователей (SQLite). user_id — строка: id в Telegram или 'web:<uuid>' на сайте."""
import json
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
CREATE TABLE IF NOT EXISTS track_cache (
    track_id TEXT PRIMARY KEY, data TEXT NOT NULL, cached_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS uploads (
    track_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, artist_id TEXT NOT NULL, data TEXT NOT NULL,
    bytes INTEGER NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS uploads_user ON uploads (user_id);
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

    # ----- кэш треков, найденных онлайн -----
    def cache_tracks(self, records):
        with self.lock:
            self.db.executemany("INSERT OR REPLACE INTO track_cache (track_id, data) VALUES (?, ?)",
                                [(str(r["track_id"]), json.dumps(r, ensure_ascii=False)) for r in records])
            self.db.commit()

    def cached_tracks(self, ids):
        ids = [str(i) for i in ids]
        if not ids:
            return {}
        rows = self._all(f"SELECT track_id, data FROM track_cache WHERE track_id IN ({','.join('?' * len(ids))})", ids)
        return {tid: json.loads(data) for tid, data in rows}

    # ----- загруженные пользователем треки -----
    def add_upload(self, uid, record, nbytes):
        self._run("INSERT INTO uploads (track_id, user_id, artist_id, data, bytes) VALUES (?, ?, ?, ?, ?)",
                  (record["track_id"], uid, record["artist_id"], json.dumps(record, ensure_ascii=False), nbytes))
        self.cache_tracks([record])

    def uploads(self, uid):
        rows = self._all("SELECT data FROM uploads WHERE user_id = ? ORDER BY created_at DESC, rowid DESC", (uid,))
        return [json.loads(r[0]) for r in rows]

    def uploads_by_artist(self, artist_id):
        rows = self._all("SELECT data FROM uploads WHERE artist_id = ? ORDER BY rowid", (artist_id,))
        return [json.loads(r[0]) for r in rows]

    def upload_owner(self, track_id):
        rows = self._all("SELECT user_id FROM uploads WHERE track_id = ?", (track_id,))
        return rows[0][0] if rows else None

    def upload_usage(self, uid):
        n, size = self._all("SELECT COUNT(*), COALESCE(SUM(bytes), 0) FROM uploads WHERE user_id = ?", (uid,))[0]
        return int(n), int(size)

    def update_upload(self, uid, track_id, record):
        cur = self._run("UPDATE uploads SET data = ?, artist_id = ? WHERE track_id = ? AND user_id = ?",
                        (json.dumps(record, ensure_ascii=False), record["artist_id"], track_id, uid))
        if cur.rowcount:
            self.cache_tracks([record])
        return bool(cur.rowcount)

    def delete_upload(self, uid, track_id):
        cur = self._run("DELETE FROM uploads WHERE track_id = ? AND user_id = ?", (track_id, uid))
        if cur.rowcount:
            self._run("DELETE FROM track_cache WHERE track_id = ?", (track_id,))
        return bool(cur.rowcount)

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
