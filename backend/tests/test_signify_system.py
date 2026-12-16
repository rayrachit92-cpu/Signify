"""
test_signify_system.py
======================
Comprehensive Automated Test Suite for SIGNIFY (Dataset Manager, CV Pipeline,
Models, Personalization, SQLite Isolation, Offline TTS/ASR, Sign-Video Library,
and FastAPI Endpoints).
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
for p in (str(BACKEND_DIR), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.cv_pipeline import (
    compute_motion_energy,
    count_active_hand_frames,
    extract_face_features,
    extract_from_mediapipe_results,
    extract_hand_features,
    extract_pose_features,
    get_feature_config,
    pad_or_truncate_sequence,
)
from app.database import SignifyDatabase
from app.decoding import ctc_greedy_decode
from app.isolated_model import IsolatedGeometricClassifier, IsolatedSignClassifier
from app.model import BiLSTMCTC, BiLSTMCTCV2
from app.personalization import PersonalizationManager
from app.sign_library import SignVideoLibrary, inspect_video_clip, normalize_phrase
from app.speech_asr import OfflineASREngine, format_asr_segments
from app.speech_tts import OfflineTTSEngine
from dataset_manager import DATASET_REGISTRY, DatasetManager
from validate_datasets import validate_npz_dataset


def _make_dummy_hand(offset_x: float = 0.0) -> list:
    pts = []
    for i in range(21):
        pts.append(SimpleNamespace(x=0.5 + offset_x + i * 0.01, y=0.5 - i * 0.005, z=0.01 * i))
    return pts


class TestSignifySystem(unittest.TestCase):
    def test_cv_pipeline_dimensions_and_normalization(self):
        left = _make_dummy_hand(0.0)
        right = _make_dummy_hand(0.2)
        h_res = SimpleNamespace(
            hand_landmarks=[right, left],
            handedness=[[SimpleNamespace(category_name="Right")], [SimpleNamespace(category_name="Left")]],
        )
        vec_v1, cnt = extract_from_mediapipe_results(h_res, config_name="hand_126_v1")
        self.assertEqual(cnt, 2)
        self.assertEqual(vec_v1.shape, (126,))
        self.assertTrue(np.isfinite(vec_v1).all())
        # Wrist landmark must be zero
        self.assertTrue(np.allclose(vec_v1[0:3], 0.0))
        self.assertTrue(np.allclose(vec_v1[63:66], 0.0))

        # Scale-normalized mode puts middle MCP (landmark 9) norm at ~1.0
        vec_v2, _ = extract_from_mediapipe_results(h_res, config_name="hand_126_scaled_v2")
        self.assertAlmostEqual(float(np.linalg.norm(vec_v2[27:30])), 1.0, places=4)

        # Holistic 210-d mode (hands 126 + pose 36 + face 48)
        pose = [SimpleNamespace(x=0.1 * i, y=0.2, z=0.0) for i in range(33)]
        face = [SimpleNamespace(x=0.01 * i, y=0.02 * i, z=0.0) for i in range(468)]
        p_res = SimpleNamespace(pose_landmarks=[pose])
        f_res = SimpleNamespace(face_landmarks=[face])
        vec_210, _ = extract_from_mediapipe_results(h_res, p_res, f_res, config_name="holistic_210_v1")
        self.assertEqual(vec_210.shape, (210,))
        self.assertEqual(extract_pose_features(None).shape, (36,))
        self.assertEqual(extract_face_features(None).shape, (48,))

    def test_sequence_padding_and_motion(self):
        seq = np.ones((10, 126), dtype=np.float32)
        padded, vlen = pad_or_truncate_sequence(seq, 25)
        self.assertEqual(padded.shape, (25, 126))
        self.assertEqual(vlen, 10)
        self.assertEqual(count_active_hand_frames(padded), 10)
        self.assertAlmostEqual(compute_motion_energy(seq), 0.0, places=5)

    def test_ctc_decoding_and_threshold_rejection(self):
        vocab = ["A", "B", "C"]
        # CTC blank=0 separates repeated 'A' (id 1) and collapses duplicates
        decoded = ctc_greedy_decode([0, 1, 1, 0, 1, 2, 2, 0, 3], vocab)
        self.assertEqual(decoded, ["A", "A", "B", "C"])

        model = IsolatedSignClassifier(input_size=126, hidden_size=32, num_classes=3)
        # Uniform-ish random weights -> max prob well below 0.99
        x = torch.zeros((1, 126), dtype=torch.float32)
        preds = model.predict_with_threshold(x, vocab, confidence_threshold=0.99)
        self.assertEqual(preds[0][0], "UNKNOWN")

    def test_database_profile_isolation_and_personalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = SignifyDatabase(db_path=Path(tmp) / "test.db")
            p1 = db.create_profile("Alice", consent_accepted=True)
            p2 = db.create_profile("Bob", consent_accepted=True)

            with self.assertRaises(ValueError):
                db.create_profile("NoConsent", consent_accepted=False)

            # Unconfirmed feedback must be rejected
            with self.assertRaises(ValueError):
                db.add_verified_example(
                    p1["profile_id"], "isolated", "WATER", [[0.1] * 126], confirmed_by_user=False
                )

            # Add 5 verified examples for Alice (only Alice!)
            vocab = ["HELLO", "WATER", "YES"]
            base_m = IsolatedSignClassifier(input_size=126, hidden_size=32, num_classes=3)
            for i in range(5):
                feat = [[0.2 if j % 2 == 0 else -0.1 for j in range(126)]]
                db.add_verified_example(
                    p1["profile_id"], "isolated", "WATER", feat, predicted_label="HELLO", confidence=0.35, confirmed_by_user=True
                )

            self.assertEqual(len(db.get_verified_examples(p1["profile_id"])), 5)
            self.assertEqual(len(db.get_verified_examples(p2["profile_id"])), 0)

            pm = PersonalizationManager(db, min_examples=3, max_regression=0.5)
            res = pm.train_and_validate_adapter(p1["profile_id"], base_m, vocab, task_type="isolated", epochs=15)
            self.assertTrue(res["updated"])
            self.assertEqual(res["active_version"], 1)

            # Bob still has zero adapters
            self.assertEqual(len(db.list_adapter_versions(p2["profile_id"])), 0)

            # Rollback to base (v0)
            self.assertTrue(db.set_active_adapter_version(p1["profile_id"], 0, task_type="isolated"))
            self.assertEqual(db.get_profile(p1["profile_id"])["active_adapter_version"], 0)

            # Delete Alice cleanly
            self.assertTrue(db.delete_profile(p1["profile_id"]))
            self.assertIsNone(db.get_profile(p1["profile_id"]))

    def test_dataset_manager_manifest_and_validators(self):
        mgr = DatasetManager()
        manifest = mgr.build_manifest()
        keys = {m["dataset_key"] for m in manifest}
        self.assertEqual(keys, set(DATASET_REGISTRY.keys()))

        frame_chk = validate_npz_dataset(
            BACKEND_DIR / "data" / "frame_sequences_v1.npz",
            BACKEND_DIR / "data" / "frame_vocab_v1.json",
            expected_dim=126,
            is_ctc=True,
        )
        if frame_chk["exists"]:
            self.assertTrue(frame_chk["valid"])
            self.assertEqual(frame_chk.get("sentence_overlap_count", 0), 0)

    def test_offline_tts_asr_and_sign_video_library(self):
        tts = OfflineTTSEngine()
        self.assertIn("engine", tts.status())

        asr = OfflineASREngine()
        st = asr.status()
        self.assertTrue(st["vosk_installed"])
        self.assertTrue(st["model_exists"])

        # Feed silent valid 16kHz WAV bytes offline through Vosk
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.zeros(8000, dtype=np.int16).tobytes())
        asr_out = asr.transcribe_wav_bytes(buf.getvalue())
        self.assertIn("text", asr_out)

        with tempfile.TemporaryDirectory() as tmp:
            db = SignifyDatabase(db_path=Path(tmp) / "lib.db")
            lib = SignVideoLibrary(db)
            stats = lib.index_local_corpus(validate_videos=False)
            self.assertGreater(stats["indexed"], 50)

            ok_match = lib.lookup("bring water for me")
            self.assertTrue(ok_match["matched"])
            self.assertEqual(ok_match["clip"]["gloss_label"], "BRING WATER ME")

            bad_match = lib.lookup("quantum electrodynamics lecture")
            self.assertFalse(bad_match["matched"])
            self.assertTrue(len(bad_match["unsupported_words"]) >= 1)

    def test_asr_formatting_and_v3_v2_architectures(self):
        formatted = format_asr_segments(["hi hi how are you", "bring water for me"])
        self.assertEqual(formatted, "Hi how are you? Bring water for me.")

        geo_m = IsolatedGeometricClassifier(input_size=126, hidden_size=64, num_classes=5)
        out_geo = geo_m(torch.randn(2, 10, 126))
        self.assertEqual(out_geo.shape, (2, 5))

        ctc_v2 = BiLSTMCTCV2(input_size=126, hidden_size=64, num_layers=1, num_classes=6)
        out_ctc = ctc_v2(torch.randn(2, 12, 126), torch.tensor([12, 10]))
        self.assertEqual(out_ctc.shape, (2, 12, 6))

    def test_fastapi_endpoints(self):
        from fastapi.testclient import TestClient
        from app.main import app

        with TestClient(app) as client:
            h = client.get("/health")
            self.assertEqual(h.status_code, 200)
            self.assertEqual(h.json()["app"], "SIGNIFY")
            self.assertTrue(h.json()["model_ready"])

            r = client.get("/api/system/offline-status")
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.json()["offline_asr"]["offline_asr_ready"])

            # Verify multi-task prediction endpoints accept 126-d sequences
            sample = np.zeros((10, 126), dtype=np.float32)
            sample[:, 10] = 0.5  # non-zero active hand
            for task_mode in ("isolated", "alphabet", "fingerspelling", "continuous"):
                pr = client.post(
                    "/predict-sequence",
                    json={"frames": sample.tolist(), "task_mode": task_mode},
                )
                self.assertEqual(pr.status_code, 200, f"Failed on mode={task_mode}: {pr.text}")

            # Verify speech-to-sign returns verified H.264 clip and Range request streams 206/200
            s2s = client.post("/api/speech-to-sign", json={"text": "are you free today"})
            self.assertEqual(s2s.status_code, 200)
            payload = s2s.json()
            self.assertTrue(payload["matched"])
            self.assertIsNotNone(payload["video_url"])
            vid_res = client.get(payload["video_url"], headers={"Range": "bytes=0-1023"})
            self.assertIn(vid_res.status_code, (200, 206))
            self.assertIn("video/mp4", vid_res.headers.get("content-type", ""))

            # Verify profile creation -> history -> deletion
            cp = client.post("/api/profiles", json={"display_name": "UnitTestUser", "consent_accepted": True})
            self.assertEqual(cp.status_code, 200)
            pid = cp.json()["profile"]["profile_id"]
            hr = client.get(f"/api/profiles/{pid}/history")
            self.assertEqual(hr.status_code, 200)
            vr = client.get(f"/api/profiles/{pid}/vocabulary")
            self.assertEqual(vr.status_code, 200)
            dp = client.delete(f"/api/profiles/{pid}")
            self.assertEqual(dp.status_code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
