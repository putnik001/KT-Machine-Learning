"""Этап 6. Backend (Flask): получает запрос от frontend, делает predict нейросетью, возвращает результат.

Запуск: python -m backend.app      (http://127.0.0.1:5000, там же открывается сайт)
"""
import os
import re
from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory

from backend.audio_engine import load_recognizer
from backend.engine_loader import load_engine
from backend.hybrid import Hybrid
from backend.live import LiveError, build_live
from backend.storage import Storage
from backend.uploads import UploadError, UploadStore
from core.audio import MediaError

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def create_app(engine=None, db_path=None, recognizer="auto", live="auto"):
    app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="/static")
    app.json.ensure_ascii = False
    app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_MB", 60)) * 1024 * 1024
    engine = engine or load_engine()
    recognizer = load_recognizer(engine) if recognizer == "auto" else recognizer
    db = Storage(db_path or os.environ.get("DB_PATH", "artifacts/muzbot.db"))
    itunes, jamendo = build_live() if live == "auto" else (live or (None, None))
    hybrid = Hybrid(engine, db, itunes, jamendo)
    uploads = UploadStore(db, os.environ.get("UPLOADS_DIR", "artifacts/uploads"),
                          max_user_mb=int(os.environ.get("USER_QUOTA_MB", 300)))
    print(f"[backend] онлайн-поиск: iTunes={'да' if itunes else 'нет'}, Jamendo={'да' if jamendo else 'нет'}; "
          f"локальный каталог {'используется' if hybrid.use_local else 'пропущен (демо)'}")

    def err(msg, code=404):
        return jsonify({"error": msg}), code

    def page_args(default_limit=8):
        try:
            offset = max(0, int(request.args.get("offset", 0)))
            limit = min(100, max(1, int(request.args.get("limit", default_limit))))
        except ValueError:
            offset, limit = 0, default_limit
        return offset, limit

    uid_ok = re.compile(r"^[A-Za-z0-9:_\-]{1,64}$")

    @app.get("/")
    def index():
        return send_from_directory(WEB_DIR, "index.html")

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        return resp

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "encoder": engine.encoder.name,
                        "tracks": len(engine.tracks), "artists": len(engine.artists),
                        "audio_recognition": recognizer.encoder.name if recognizer else None,
                        "live_search": bool(hybrid.live_on)})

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
        try:
            k = int(data.get("k") or request.args.get("k") or 10)
        except (TypeError, ValueError):
            k = 10
        uid = str(data.get("uid") or request.args.get("uid") or "")
        return jsonify(hybrid.search(query, k_tracks=min(max(k, 1), 40), uid=uid if uid_ok.match(uid) else None))

    # ----- каталог -----
    @app.get("/api/artists/<artist_id>/tracks")
    def artist_tracks(artist_id):
        offset, limit = page_args()
        try:
            res = hybrid.artist_tracks(artist_id, offset, limit)
        except LiveError as exc:
            return err(str(exc), 503)
        return jsonify(res) if res else err("artist not found")

    @app.get("/api/tracks/<track_id>")
    def track(track_id):
        t = hybrid.get_track(track_id)
        return jsonify(t) if t else err("track not found")

    @app.get("/api/tracks/<track_id>/versions")
    def versions(track_id):
        try:
            res = hybrid.similar_versions(track_id)
        except LiveError:
            # онлайн недоступен — покажем только то, что есть в каталоге
            res = (engine.similar_versions(track_id) or []) if hybrid.get_track(track_id) else None
        return jsonify({"tracks": res}) if res is not None else err("track not found")

    # ----- свои треки -----
    @app.get("/media/<track_id>")
    def media(track_id):
        path = uploads.path(track_id)
        if path is None:
            return err("track not found")
        # conditional=True включает Range-запросы: перемотка в плеере работает без полной загрузки файла
        resp = send_file(path, mimetype="audio/mpeg", conditional=True, max_age=3600)
        resp.headers["Content-Disposition"] = "inline"
        return resp

    def check_uid(uid):
        return uid if uid_ok.match(uid) else None

    @app.get("/api/users/<uid>/uploads")
    def uploads_list(uid):
        if not check_uid(uid):
            return err("bad user id", 400)
        n, used = db.upload_usage(uid)
        return jsonify({"tracks": db.uploads(uid), "count": n, "bytes": used,
                        "quota_bytes": uploads.max_user_bytes, "max_tracks": uploads.max_tracks})

    @app.post("/api/users/<uid>/uploads")
    def uploads_add(uid):
        if not check_uid(uid):
            return err("bad user id", 400)
        f = request.files.get("file")
        if f is None:
            return err("нужен файл в поле 'file'", 400)
        try:
            rec = uploads.add(uid, f.read(), f.filename or "", request.form.get("title"), request.form.get("artist"))
        except UploadError as exc:
            return err(str(exc), exc.code)
        return jsonify(rec), 201

    @app.put("/api/users/<uid>/uploads/<track_id>")
    def uploads_edit(uid, track_id):
        data = request.get_json(silent=True) or {}
        rec = uploads.update(uid, track_id, data.get("title"), data.get("artist")) if check_uid(uid) else None
        return jsonify(rec) if rec else err("track not found")

    @app.delete("/api/users/<uid>/uploads/<track_id>")
    def uploads_delete(uid, track_id):
        ok = check_uid(uid) and uploads.delete(uid, track_id)
        return jsonify({"deleted": True}) if ok else err("track not found")

    # ----- избранное -----
    @app.get("/api/users/<uid>/favorites")
    def favorites(uid):
        offset, limit = page_args()
        ids = db.favorites(uid)
        return jsonify({"total": len(ids), "offset": offset, "tracks": hybrid.get_tracks(ids[offset:offset + limit])})

    @app.get("/api/users/<uid>/favorites/<track_id>")
    def favorite_status(uid, track_id):
        return jsonify({"favorite": db.is_favorite(uid, track_id)})

    @app.put("/api/users/<uid>/favorites/<track_id>")
    def favorite_add(uid, track_id):
        if not hybrid.get_track(track_id):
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
                        "tracks": hybrid.get_tracks(ids[offset:offset + limit])})

    @app.delete("/api/users/<uid>/playlists/<int:pid>")
    def playlist_delete(uid, pid):
        return jsonify({"deleted": True}) if db.delete_playlist(uid, pid) else err("playlist not found")

    @app.put("/api/users/<uid>/playlists/<int:pid>/tracks/<track_id>")
    def playlist_add(uid, pid, track_id):
        if not hybrid.get_track(track_id):
            return err("track not found")
        return jsonify({"added": True}) if db.add_to_playlist(uid, pid, track_id) else err("playlist not found")

    @app.delete("/api/users/<uid>/playlists/<int:pid>/tracks/<track_id>")
    def playlist_remove(uid, pid, track_id):
        return jsonify({"removed": True}) if db.remove_from_playlist(uid, pid, track_id) else err("playlist not found")

    return app


if __name__ == "__main__":
    create_app().run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)))
