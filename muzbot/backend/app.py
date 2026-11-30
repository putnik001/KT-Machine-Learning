"""Этап 6. Backend (Flask): получает запрос от frontend, делает predict нейросетью, возвращает результат.

Запуск: python -m backend.app      (http://127.0.0.1:5000, там же открывается сайт)
"""
import os
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from backend.audio_engine import load_recognizer
from backend.engine_loader import load_engine
from backend.storage import Storage
from core.audio import MediaError

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def create_app(engine=None, db_path=None, recognizer="auto"):
    app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="/static")
    app.json.ensure_ascii = False
    app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_MB", 60)) * 1024 * 1024
    engine = engine or load_engine()
    recognizer = load_recognizer(engine) if recognizer == "auto" else recognizer
    db = Storage(db_path or os.environ.get("DB_PATH", "artifacts/muzbot.db"))

    def err(msg, code=404):
        return jsonify({"error": msg}), code

    def page_args(default_limit=8):
        try:
            offset = max(0, int(request.args.get("offset", 0)))
            limit = min(100, max(1, int(request.args.get("limit", default_limit))))
        except ValueError:
            offset, limit = 0, default_limit
        return offset, limit

    @app.get("/")
    def index():
        return send_from_directory(WEB_DIR, "index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "encoder": engine.encoder.name,
                        "tracks": len(engine.tracks), "artists": len(engine.artists),
                        "audio_recognition": recognizer.encoder.name if recognizer else None})

    @app.errorhandler(413)
    def too_big(_):
        return err("файл слишком большой", 413)

    # ----- распознавание музыки из видео/аудио -----
    @app.post("/api/recognize")
    def recognize():
        if recognizer is None:
            return err("распознавание видео не включено: не построен аудио-индекс", 503)
        f = request.files.get("file")
        if f is None:
            return err("нужен файл в поле 'file'", 400)
        try:
            return jsonify(recognizer.recognize_bytes(f.read()))
        except MediaError as exc:
            return err(str(exc), 422)

    # ----- predict -----
    @app.route("/api/predict", methods=["GET", "POST"])
    def predict():
        data = request.get_json(silent=True) or {}
        query = data.get("query") or request.args.get("q") or ""
        k = int(data.get("k") or request.args.get("k") or 10)
        return jsonify(engine.search(query, k_tracks=min(k, 30)))

    # ----- каталог -----
    @app.get("/api/artists/<artist_id>/tracks")
    def artist_tracks(artist_id):
        offset, limit = page_args()
        res = engine.artist_tracks(artist_id, offset, limit)
        return jsonify(res) if res else err("artist not found")

    @app.get("/api/tracks/<track_id>")
    def track(track_id):
        t = engine.get_track(track_id)
        return jsonify(t) if t else err("track not found")

    @app.get("/api/tracks/<track_id>/versions")
    def versions(track_id):
        res = engine.similar_versions(track_id)
        return jsonify({"tracks": res}) if res is not None else err("track not found")

    # ----- избранное -----
    @app.get("/api/users/<uid>/favorites")
    def favorites(uid):
        offset, limit = page_args()
        ids = db.favorites(uid)
        return jsonify({"total": len(ids), "offset": offset, "tracks": engine.get_tracks(ids[offset:offset + limit])})

    @app.get("/api/users/<uid>/favorites/<track_id>")
    def favorite_status(uid, track_id):
        return jsonify({"favorite": db.is_favorite(uid, track_id)})

    @app.put("/api/users/<uid>/favorites/<track_id>")
    def favorite_add(uid, track_id):
        if not engine.get_track(track_id):
            return err("track not found")
        db.add_favorite(uid, track_id)
        return jsonify({"favorite": True})

    @app.delete("/api/users/<uid>/favorites/<track_id>")
    def favorite_remove(uid, track_id):
        db.remove_favorite(uid, track_id)
        return jsonify({"favorite": False})

    # ----- плейлисты -----
    @app.get("/api/users/<uid>/playlists")
    def playlists(uid):
        return jsonify({"playlists": db.playlists(uid)})

    @app.post("/api/users/<uid>/playlists")
    def playlist_create(uid):
        data = request.get_json(silent=True) or {}
        name = str(data.get("name") or "").strip()
        if not name:
            return err("name is required", 400)
        pid = db.create_playlist(uid, name)
        if data.get("from_favorites"):  # «собрать плейлист из избранного»
            for tid in db.favorites(uid):
                db.add_to_playlist(uid, pid, tid)
        return jsonify({"id": pid, "name": name}), 201

    @app.get("/api/users/<uid>/playlists/<int:pid>")
    def playlist_get(uid, pid):
        pl = db.playlist(uid, pid)
        if not pl:
            return err("playlist not found")
        offset, limit = page_args()
        ids = pl["track_ids"]
        return jsonify({"id": pl["id"], "name": pl["name"], "total": len(ids), "offset": offset,
                        "tracks": engine.get_tracks(ids[offset:offset + limit])})

    @app.delete("/api/users/<uid>/playlists/<int:pid>")
    def playlist_delete(uid, pid):
        return jsonify({"deleted": True}) if db.delete_playlist(uid, pid) else err("playlist not found")

    @app.put("/api/users/<uid>/playlists/<int:pid>/tracks/<track_id>")
    def playlist_add(uid, pid, track_id):
        if not engine.get_track(track_id):
            return err("track not found")
        return jsonify({"added": True}) if db.add_to_playlist(uid, pid, track_id) else err("playlist not found")

    @app.delete("/api/users/<uid>/playlists/<int:pid>/tracks/<track_id>")
    def playlist_remove(uid, pid, track_id):
        return jsonify({"removed": True}) if db.remove_from_playlist(uid, pid, track_id) else err("playlist not found")

    return app


if __name__ == "__main__":
    create_app().run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)))
