"""
test_critical_requirements.py
=============================
Comprehensive offline test suite verifying:
1. Part 1 (No-Sign / Idle Gating & FPR): empty frames, no hands, resting holds,
   random noise, incomplete/short/occluded sequences, poor lighting dropouts,
   valid trained signs, multiple consecutive signs, and held-out FPR evaluation.
2. Part 2 (Multi-Stage Speech-to-Sign): exact dataset matches, new sentences with
   all glosses supported (sequential H.264 playlist), partial translations, completely
   unsupported vocabulary, punctuation/capitalization, and ASR contraction variants.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

from app.main import BACKEND_DIR, _load_isolated, app


class CriticalRequirementsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        cls.data = np.load(BACKEND_DIR / "data" / "isolated_signs_with_nosign_v4.npz", allow_pickle=True)
        cls.vocab = json.loads((BACKEND_DIR / "data" / "isolated_vocab_v4.json").read_text(encoding="utf-8"))
        cls.eval_v4 = json.loads((BACKEND_DIR / "models" / "isolated_evaluation_v4.json").read_text(encoding="utf-8"))

        # Pick 2 genuine held-out test sign examples that isolated_v4 classifies confidently
        m, v, _, _ = _load_isolated(prefer_best=True)
        cls.model = m
        cls.test_sign_samples = []
        test_m = (cls.data["splits"].astype(str) == "test") & (cls.data["sample_categories"].astype(str) == "valid_sign")
        X_te = cls.data["features"][test_m]
        y_te = cls.data["labels"][test_m]
        seen_labels = set()
        with torch.no_grad():
            probs = torch.softmax(m(torch.from_numpy(X_te)), dim=-1).numpy()
        for feat, yt, pr in zip(X_te, y_te, probs):
            pred = int(pr.argmax())
            if pred == int(yt) and pred != len(v) - 1 and float(pr[pred]) >= 0.45 and pred not in seen_labels:
                seen_labels.add(pred)
                cls.test_sign_samples.append((v[pred], feat))
                if len(cls.test_sign_samples) >= 2:
                    break

    # ------------------------------------------------------------------
    # PART 1: Sign-to-Speech No-Sign Rejection & Accuracy Tests
    # ------------------------------------------------------------------
    def test_01_empty_camera_frame_rejected(self) -> None:
        frames = np.zeros((20, 126), dtype=np.float32)
        res = self.client.post("/predict-sequence", json={"frames": frames.tolist(), "task_mode": "isolated"})
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertEqual(d["gloss_tokens"], [])
        self.assertEqual(d["text"], "")
        self.assertTrue(d["is_no_sign"])
        self.assertEqual(d["recognition_state"], "WAITING_FOR_SIGN")

    def test_02_no_hand_noise_rejected(self) -> None:
        rng = np.random.default_rng(1)
        frames = rng.normal(0.0, 0.0001, size=(16, 126)).astype(np.float32)
        res = self.client.post("/predict-sequence", json={"frames": frames.tolist(), "task_mode": "isolated"})
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertEqual(d["gloss_tokens"], [])
        self.assertTrue(d["is_no_sign"])

    def test_03_resting_hand_rejected(self) -> None:
        # Take actual held-out resting frame & repeat statically across continuous mode
        rest_m = (self.data["splits"].astype(str) == "test") & (self.data["sample_categories"].astype(str) == "resting")
        rest_vec = self.data["features"][rest_m][0]
        seq = np.tile(rest_vec[None, :], (16, 1))
        for mode in ("continuous", "fingerspelling"):
            res = self.client.post("/predict-sequence", json={"frames": seq.tolist(), "task_mode": mode})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["gloss_tokens"], [])
            self.assertTrue(res.json()["is_no_sign"])

        # In isolated mode too, resting frames with slight jitter should be rejected by NO_SIGN class or low conf
        rng = np.random.default_rng(7)
        jittered_rest = seq + rng.normal(0.0, 0.005, size=seq.shape).astype(np.float32)
        res_iso = self.client.post("/predict-sequence", json={"frames": jittered_rest.tolist(), "task_mode": "isolated"})
        self.assertEqual(res_iso.status_code, 200)
        self.assertEqual(res_iso.json()["gloss_tokens"], [])

    def test_04_random_chaotic_movement_rejected(self) -> None:
        rng = np.random.default_rng(12)
        frames = rng.uniform(-1.5, 1.5, size=(18, 126)).astype(np.float32)
        res = self.client.post("/predict-sequence", json={"frames": frames.tolist(), "task_mode": "isolated"})
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertEqual(d["gloss_tokens"], [])
        self.assertTrue(d["uncertain"])

    def test_05_incomplete_short_and_occluded_rejected(self) -> None:
        # Short 2-frame burst
        short_seq = np.ones((2, 126), dtype=np.float32) * 0.25
        r_short = self.client.post("/predict-sequence", json={"frames": short_seq.tolist(), "task_mode": "isolated"})
        self.assertEqual(r_short.status_code, 200)
        self.assertEqual(r_short.json()["gloss_tokens"], [])
        self.assertTrue(r_short.json()["is_no_sign"])

        # Partial occluded hand (only 4 joints present)
        inc_m = (self.data["splits"].astype(str) == "test") & (self.data["sample_categories"].astype(str) == "incomplete")
        inc_seq = np.tile(self.data["features"][inc_m][0][None, :], (12, 1))
        r_occ = self.client.post("/predict-sequence", json={"frames": inc_seq.tolist(), "task_mode": "isolated"})
        self.assertEqual(r_occ.status_code, 200)
        self.assertEqual(r_occ.json()["gloss_tokens"], [])
        self.assertTrue(r_occ.json()["is_no_sign"])

    def test_06_poor_lighting_dropout_rejected(self) -> None:
        # Only 2 active frames out of 16 due to low-light tracking loss
        frames = np.zeros((16, 126), dtype=np.float32)
        if self.test_sign_samples:
            frames[0] = self.test_sign_samples[0][1]
            frames[8] = self.test_sign_samples[0][1]
        res = self.client.post("/predict-sequence", json={"frames": frames.tolist(), "task_mode": "isolated"})
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertEqual(d["gloss_tokens"], [])
        self.assertTrue(d["is_no_sign"])

    def test_07_valid_signs_and_consecutive_distinct_signs(self) -> None:
        self.assertGreaterEqual(len(self.test_sign_samples), 2, "Need >=2 distinct held-out test signs")
        predicted = []
        rng = np.random.default_rng(99)
        for true_label, feat in self.test_sign_samples[:2]:
            # Build 12-frame sequence with slight natural micro-motion
            seq = np.tile(feat[None, :], (12, 1)) + rng.normal(0.0, 0.01, size=(12, 126)).astype(np.float32)
            res = self.client.post("/predict-sequence", json={"frames": seq.tolist(), "task_mode": "isolated"})
            self.assertEqual(res.status_code, 200)
            d = res.json()
            self.assertEqual(d["recognition_state"], "SIGN_RECOGNIZED", f"Expected recognition for {true_label}: {d}")
            self.assertFalse(d["is_no_sign"])
            self.assertEqual(d["gloss_tokens"], [true_label])
            predicted.append(d["gloss_tokens"][0])
        self.assertNotEqual(predicted[0], predicted[1])

    def test_08_held_out_nosign_fpr_bounds(self) -> None:
        self.assertLessEqual(self.eval_v4["nosign_gated_fpr_pct"], 3.0)
        self.assertGreaterEqual(self.eval_v4["nosign_gated_tnr_pct"], 97.0)
        self.assertGreater(self.eval_v4["valid_sign_top1_accuracy_pct"], 30.0)

    # ------------------------------------------------------------------
    # PART 2: Multi-Stage Speech-to-Sign Tests
    # ------------------------------------------------------------------
    def test_09_s2s_exact_dataset_match(self) -> None:
        res = self.client.post("/api/speech-to-sign", json={"text": "Hi, how are you?"})
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertTrue(d["matched"])
        self.assertEqual(d["translation_status"], "EXACT DATASET MATCH")
        self.assertEqual(d["translation_method"], "Exact Match")
        self.assertEqual(len(d["playlist"]), 1)
        vid = self.client.get(d["playlist"][0]["video_url"], headers={"Range": "bytes=0-1023"})
        self.assertIn(vid.status_code, (200, 206))

    def test_10_s2s_new_sentence_gloss_fallback_all_supported(self) -> None:
        res = self.client.post("/api/speech-to-sign", json={"text": "my friend is angry and tired"})
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertTrue(d["matched"])
        self.assertEqual(d["translation_status"], "GLOSS-BASED TRANSLATION")
        self.assertEqual(d["translation_method"], "Gloss-Based Fallback")
        self.assertEqual(d["gloss_sequence"], ["FRIEND", "ANGRY", "TIRED"])
        self.assertEqual(d["unsupported_words"], [])
        self.assertEqual(len(d["playlist"]), 3)
        for clip_item in d["playlist"]:
            v = self.client.get(clip_item["video_url"], headers={"Range": "bytes=0-511"})
            self.assertIn(v.status_code, (200, 206))

    def test_11_s2s_partial_translation_missing_words(self) -> None:
        res = self.client.post("/api/speech-to-sign", json={"text": "I feel cold and fever, need medicine"})
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertTrue(d["matched"])
        self.assertEqual(d["translation_status"], "PARTIAL TRANSLATION")
        self.assertEqual(len(d["playlist"]), 3)
        self.assertIn("need", d["unsupported_words"])

    def test_12_s2s_unsupported_vocabulary_never_fabricates(self) -> None:
        res = self.client.post("/api/speech-to-sign", json={"text": "quantum rocket telemetry"})
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertFalse(d["matched"])
        self.assertEqual(d["translation_status"], "UNSUPPORTED VOCABULARY")
        self.assertEqual(d["playlist"], [])
        self.assertIsNone(d["video_url"])

    def test_13_s2s_punctuation_case_and_contraction_variations(self) -> None:
        r1 = self.client.post("/api/speech-to-sign", json={"text": "My FRIEND, Help Today!!!"})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()["translation_status"], "GLOSS-BASED TRANSLATION")
        self.assertEqual(r1.json()["gloss_sequence"], ["FRIEND", "HELP", "TODAY"])

        r2 = self.client.post("/api/speech-to-sign", json={"text": "Don't abuse him!"})
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["translation_status"], "EXACT DATASET MATCH")

        r3 = self.client.post("/api/speech-to-sign", json={"text": "I'm very hungry"})
        self.assertEqual(r3.status_code, 200)
        self.assertEqual(r3.json()["translation_status"], "EXACT DATASET MATCH")

    def test_14_stick_figure_fallback_priority_and_hybrid(self) -> None:
        # Pure Priority 3 multi-word verified stick-figure fallback (no H.264 single-word clips for hello/want/water)
        r_sf = self.client.post("/api/speech-to-sign", json={"text": "hello want water"})
        self.assertEqual(r_sf.status_code, 200)
        d_sf = r_sf.json()
        self.assertTrue(d_sf["matched"])
        self.assertEqual(d_sf["fallback_priority"], 3)
        self.assertEqual(d_sf["translation_status"], "STICK-FIGURE FALLBACK")
        self.assertEqual(d_sf["playlist"], [])
        self.assertEqual(len(d_sf["stick_figure_sequence"]), 3)
        self.assertEqual(d_sf["unsupported_words"], [])

        # Hybrid: Priority 2 video ('friend') + Priority 3 stick figure ('hello', 'water')
        r_hyb = self.client.post("/api/speech-to-sign", json={"text": "hello friend water"})
        self.assertEqual(r_hyb.status_code, 200)
        d_hyb = r_hyb.json()
        self.assertTrue(d_hyb["matched"])
        self.assertEqual(d_hyb["translation_status"], "HYBRID VIDEO + STICK-FIGURE")
        self.assertEqual(len(d_hyb["playlist"]), 1)
        self.assertEqual(len(d_hyb["stick_figure_sequence"]), 3)
        self.assertEqual(d_hyb["unsupported_words"], [])

        # Partial with stick-figure fallback + genuine unsupported word
        r_part = self.client.post("/api/speech-to-sign", json={"text": "water astronaut"})
        self.assertEqual(r_part.status_code, 200)
        d_part = r_part.json()
        self.assertTrue(d_part["matched"])
        self.assertEqual(d_part["translation_status"], "PARTIAL TRANSLATION")
        self.assertEqual(len(d_part["stick_figure_sequence"]), 1)
        self.assertIn("astronaut", d_part["unsupported_words"])

    def test_15_gesture_library_endpoints_and_keyframe_integrity(self) -> None:
        r_list = self.client.get("/api/gestures?query=water")
        self.assertEqual(r_list.status_code, 200)
        lst = r_list.json()
        self.assertGreater(lst["total_gestures"], 200)
        self.assertGreaterEqual(len(lst["gestures"]), 1)

        r_water = self.client.get("/api/gestures/water")
        self.assertEqual(r_water.status_code, 200)
        g = r_water.json()
        self.assertEqual(g["verification_status"], "verified")
        self.assertIn("ISL-CSLRT Corpus", g["source"])
        self.assertGreaterEqual(len(g["keyframes"]), 3)
        kf = g["keyframes"][1]
        for key in ("head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"):
            self.assertIn(key, kf)

        r_missing = self.client.get("/api/gestures/quantumtelemetry")
        self.assertEqual(r_missing.status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
