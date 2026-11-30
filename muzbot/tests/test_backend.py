import unittest

from backend.app import create_app
from backend.encoders import TfidfEncoder
from backend.search import SearchEngine
from ml.make_demo_data import make_demo_catalog


class BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tracks = make_demo_catalog(120)
        cls.engine = SearchEngine(cls.tracks, TfidfEncoder())
        cls.app = create_app(engine=cls.engine, db_path=":memory:", recognizer=None)
        cls.client = cls.app.test_client()

    def predict(self, q):
        return self.client.post("/api/predict", json={"query": q}).get_json()

    def test_health(self):
        self.assertEqual(self.client.get("/api/health").get_json()["status"], "ok")

    def test_partial_artist_name(self):
        artist = self.tracks.artist.iloc[0]
        res = self.predict(artist[: max(4, len(artist) - 3)])
        self.assertEqual(res["mode"], "artist")
        self.assertEqual(res["artists"][0]["artist"], artist)

    def test_artist_with_typo(self):
        artist = next(a for a in self.tracks.artist.unique() if len(a) >= 10)
        typo = artist[:3] + artist[4:]  # пропущена буква
        res = self.predict(typo)
        self.assertIn(artist, [a["artist"] for a in res["artists"]])

    def test_wrong_layout(self):
        from core.text import switch_layout
        artist = next(a for a in self.tracks.artist.unique() if a.islower() or a[0] in "АБВГДЕЖЗИКЛМНОПРСТУФХЦЧШЩЭЮЯ")
        typed = switch_layout(artist)  # так выглядит запрос, набранный в другой раскладке
        res = self.predict(typed)
        if typed != artist.lower():
            self.assertEqual(res["artists"][0]["artist"], artist)

    def test_track_search_and_versions(self):
        row = self.tracks[self.tracks.title.str.contains(r"\(Remix\)", regex=True)].iloc[0]
        res = self.predict(f"{row.title} {row.artist}")
        self.assertEqual(res["tracks"][0]["track_id"], str(row.track_id))
        vers = self.client.get(f"/api/tracks/{row.track_id}/versions").get_json()["tracks"]
        self.assertTrue(vers)
        self.assertNotIn(str(row.track_id), [t["track_id"] for t in vers])

    def test_garbage_query_gives_nothing(self):
        self.assertEqual(self.predict("qzxwvjkq")["mode"], "none")
        self.assertEqual(self.predict("")["mode"], "none")

    def test_artist_pages(self):
        aid = self.engine.artists.artist_id.iloc[0]
        page = self.client.get(f"/api/artists/{aid}/tracks?offset=0&limit=3").get_json()
        self.assertLessEqual(len(page["tracks"]), 3)
        self.assertGreaterEqual(page["total"], len(page["tracks"]))
        self.assertEqual(self.client.get("/api/artists/nope/tracks").status_code, 404)

    def test_favorites_and_playlists(self):
        u, tids = "tg:1", list(self.tracks.track_id.astype(str)[:3])
        for t in tids:
            self.assertTrue(self.client.put(f"/api/users/{u}/favorites/{t}").get_json()["favorite"])
        self.assertEqual(self.client.get(f"/api/users/{u}/favorites").get_json()["total"], 3)
        self.assertTrue(self.client.get(f"/api/users/{u}/favorites/{tids[0]}").get_json()["favorite"])
        self.client.delete(f"/api/users/{u}/favorites/{tids[0]}")
        self.assertFalse(self.client.get(f"/api/users/{u}/favorites/{tids[0]}").get_json()["favorite"])

        pid = self.client.post(f"/api/users/{u}/playlists", json={"name": "Из избранного", "from_favorites": True}
                               ).get_json()["id"]
        pl = self.client.get(f"/api/users/{u}/playlists/{pid}").get_json()
        self.assertEqual(pl["total"], 2)
        # чужой пользователь не видит и не меняет плейлист
        self.assertEqual(self.client.get(f"/api/users/other/playlists/{pid}").status_code, 404)
        self.assertEqual(self.client.put(f"/api/users/other/playlists/{pid}/tracks/{tids[0]}").status_code, 404)
        self.client.delete(f"/api/users/{u}/playlists/{pid}/tracks/{tids[1]}")
        self.assertEqual(self.client.get(f"/api/users/{u}/playlists/{pid}").get_json()["total"], 1)
        self.assertEqual(self.client.get(f"/api/users/{u}/playlists").get_json()["playlists"][0]["n_tracks"], 1)
        self.client.delete(f"/api/users/{u}/playlists/{pid}")
        self.assertEqual(self.client.get(f"/api/users/{u}/playlists").get_json()["playlists"], [])


if __name__ == "__main__":
    unittest.main()
