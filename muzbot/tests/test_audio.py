import io
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend.app import create_app
from backend.audio_encoders import SpectralBaselineEncoder
from backend.audio_engine import AudioRecognizer
from backend.encoders import TfidfEncoder
from backend.search import SearchEngine
from core.audio import (FRAMES_PER_SEC, MediaError, SEG_FRAMES, SR, decode_bytes, logmel, normalize_segments,
                        track_windows, windows)
from core.matching import AudioIndex, match_clip
from ml.make_demo_data import make_demo_catalog
from ml_audio.augment import augment_clip, need_frames
from ml_audio.dataset import PairSampler, split_ids
from ml_audio.synth import synth_track, write_wav

N_TRACKS = 30
IDS = [f"s{i}" for i in range(N_TRACKS)]


def build_index(encoder):
    embs, trk, tim = [], [], []
    for k, tid in enumerate(IDS):
        segs, times = track_windows(synth_track(tid, 40.0))
        embs.append(encoder.encode(segs)); trk.append(np.full(len(segs), k, np.int32)); tim.append(times)
    return AudioIndex(np.concatenate(embs), np.concatenate(trk), np.concatenate(tim), np.array(IDS), encoder.name)


class CoreTests(unittest.TestCase):
    def test_logmel_and_windows(self):
        wav = synth_track("a", 20.0)
        mel = logmel(wav)
        self.assertEqual(mel.shape[1], 64)
        self.assertAlmostEqual(mel.shape[0], 20 * FRAMES_PER_SEC, delta=3)
        segs, times = windows(mel)
        self.assertEqual(segs.shape[1:], (SEG_FRAMES, 64))
        self.assertEqual(list(times[:3]), [0, 1, 2])
        norm = normalize_segments(segs)
        self.assertAlmostEqual(float(norm[0].mean()), 0.0, places=4)
        self.assertAlmostEqual(float(norm[0].std()), 1.0, places=3)

    def test_silence_is_dropped(self):
        segs, _ = track_windows(np.zeros(10 * SR, np.float32))
        self.assertEqual(len(segs), 0)

    def test_playlists_and_garbage_rejected(self):
        for bad in (b"#EXTM3U\nhttp://example.com/x", b"ffconcat version 1.0\nfile 'x'", b"hello" * 300):
            with self.assertRaises(MediaError):
                decode_bytes(bad)


class AugmentTests(unittest.TestCase):
    def setUp(self):
        self.mel = logmel(synth_track("aug", 30.0))

    def test_shape_finite_and_reproducible(self):
        n = SEG_FRAMES
        a = augment_clip(self.mel[100:100 + need_frames(n)], n, np.random.default_rng(1))
        b = augment_clip(self.mel[100:100 + need_frames(n)], n, np.random.default_rng(1))
        self.assertEqual(a.shape, (n, 64))
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_array_equal(a, b)

    def test_augmented_differs_but_stays_similar(self):
        n = SEG_FRAMES
        clean = normalize_segments(self.mel[100:100 + n][None])[0]
        aug = normalize_segments(augment_clip(self.mel[100:100 + need_frames(n)], n, np.random.default_rng(2))[None])[0]
        self.assertFalse(np.allclose(clean, aug))
        corr = np.corrcoef(clean.ravel(), aug.ravel())[0, 1]
        self.assertGreater(corr, 0.2)  # порча заметная, но музыка узнаваема


class DatasetTests(unittest.TestCase):
    def test_split_by_tracks_and_sampler(self):
        mels = {tid: logmel(synth_track(tid, 25.0)).astype(np.float16) for tid in IDS[:12]}
        train, val, test = split_ids(mels.keys())
        self.assertFalse(set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
        sampler = PairSampler(mels, train, batch=6, seed=0)
        a, b = sampler.sample_batch()
        self.assertEqual(a.shape, (6, SEG_FRAMES, 64, 1))
        self.assertEqual(a.shape, b.shape)
        self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())
        self.assertFalse(np.allclose(a, b))


class MatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enc = SpectralBaselineEncoder()
        cls.index = build_index(cls.enc)

    def test_clean_clip_finds_track_and_time(self):
        k = 7
        wav = synth_track(IDS[k], 40.0)[12 * SR:22 * SR]
        segs, times = track_windows(wav)
        best = match_clip(self.enc.encode(segs), times, self.index)[0]
        self.assertEqual(best["track"], k)
        self.assertAlmostEqual(best["offset"], 12, delta=1)
        self.assertGreaterEqual(best["votes"], len(segs) - 1)

    def test_empty_inputs(self):
        self.assertEqual(match_clip(np.zeros((0, 128), np.float32), [], self.index), [])

    def test_index_save_load(self):
        with tempfile.TemporaryDirectory() as d:
            self.index.save(Path(d) / "i.npz")
            back = AudioIndex.load(Path(d) / "i.npz")
        self.assertEqual(len(back), len(self.index))
        self.assertEqual(list(back.track_ids), IDS)
        self.assertEqual(back.encoder_name, self.enc.name)


class RecognizerAndApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enc = SpectralBaselineEncoder()
        cls.index = build_index(cls.enc)
        cls.catalog = make_demo_catalog(40)
        cls.catalog = cls.catalog.head(N_TRACKS).copy()
        cls.catalog["track_id"] = IDS  # id каталога = id треков индекса
        cls.engine = SearchEngine(cls.catalog, TfidfEncoder())
        cls.rec = AudioRecognizer(cls.enc, cls.index, cls.engine)  # пороги по умолчанию
        cls.client = create_app(engine=cls.engine, db_path=":memory:", recognizer=cls.rec).test_client()
        cls.tmp = Path(tempfile.mkdtemp())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def post(self, data, name="v.wav"):
        return self.client.post("/api/recognize", data={"file": (io.BytesIO(data), name)},
                                content_type="multipart/form-data")

    def wav_bytes(self, tid, start, seconds, noise=0.0):
        w = synth_track(tid, 40.0)[start * SR:(start + seconds) * SR]
        if noise:
            w = w + noise * np.random.default_rng(0).standard_normal(len(w)).astype(np.float32) * w.std()
        path = self.tmp / "clip.wav"
        write_wav(path, np.clip(w, -1, 1))
        return path.read_bytes()

    def test_known_track_recognized(self):
        res = self.post(self.wav_bytes(IDS[3], 10, 10)).get_json()
        self.assertEqual(res["status"], "ok")
        top = res["matches"][0]
        self.assertEqual(top["track"]["track_id"], IDS[3])
        self.assertAlmostEqual(top["offset_sec"], 10, delta=1)

    def test_unknown_track_is_rejected(self):
        """Главное требование безопасности: чужую музыку не выдавать за известную."""
        for k in range(5):
            res = self.post(self.wav_bytes(f"unknown{k}", 5, 10)).get_json()
            self.assertEqual(res["status"], "not_found", f"unknown{k} ошибочно принят: {res['matches']}")

    def test_too_short_and_silence(self):
        self.assertEqual(self.post(self.wav_bytes(IDS[3], 0, 3)).get_json()["status"], "too_short")
        path = self.tmp / "silence.wav"
        write_wav(path, np.zeros(10 * SR, np.float32))
        self.assertEqual(self.post(path.read_bytes()).get_json()["status"], "no_audio")

    def test_bad_requests(self):
        r = self.post(b"not a media file" * 100)
        self.assertEqual(r.status_code, 422)
        self.assertIn("error", r.get_json())
        self.assertEqual(self.client.post("/api/recognize").status_code, 400)

    def test_disabled_when_no_index(self):
        c = create_app(engine=self.engine, db_path=":memory:", recognizer=None).test_client()
        r = c.post("/api/recognize", data={"file": (io.BytesIO(b"x"), "a.wav")}, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 503)
        self.assertIsNone(c.get("/api/health").get_json()["audio_recognition"])


if __name__ == "__main__":
    unittest.main()
