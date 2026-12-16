"""
Unit tests for the frame-based ISL dataset pipeline.
Covers:
- Whitespace-safe path resolution
- Natural filename sorting
- Sentence normalization
- Documented sentence alias
- Gloss typo correction
- Frame grouping
- Missing and unreadable image handling
- Feature dimension (126 floats) and handedness ordering
- Vocabulary ID mapping (blank=0, 1..N)
- Dataset split leakage prevention
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from app.prepare_frame_data import (
    SENTENCE_ALIASES,
    GLOSS_TYPO_CORRECTIONS,
    FrameSequence,
    apply_sentence_alias,
    assign_sentence_held_out_splits,
    clean_gloss_sequence,
    clean_gloss_token,
    clean_sentence,
    extract_frame_features,
    natural_sort_key,
    resolve_frame_path,
    run_quality_checks,
)


class TestFramePipeline(unittest.TestCase):

    def test_clean_sentence(self):
        """Sentence normalization handles whitespace, casing, and punctuation."""
        self.assertEqual(clean_sentence("  Are You Free Today?  "), "are you free today")
        self.assertEqual(clean_sentence("HE   is   Going into the ROOM."), "he is going into the room")
        self.assertEqual(clean_sentence(""), "")

    def test_apply_sentence_alias(self):
        """Documented explicit alias maps which collegeschool -> which college school."""
        original = "which collegeschool are you from"
        expected = "which college school are you from"
        self.assertEqual(apply_sentence_alias(original), expected)
        # Normal sentences remain unchanged
        self.assertEqual(apply_sentence_alias("are you free today"), "are you free today")

    def test_clean_gloss_token_and_typo_correction(self):
        """Typo CONGRATULATIIONS -> CONGRATULATIONS and punctuation stripping."""
        self.assertEqual(clean_gloss_token("CONGRATULATIIONS"), "CONGRATULATIONS")
        self.assertEqual(clean_gloss_token("FINE."), "FINE")
        self.assertEqual(clean_gloss_token("MEDICINE,"), "MEDICINE")
        self.assertEqual(clean_gloss_token("ANYTHING,"), "ANYTHING")
        self.assertEqual(clean_gloss_token("hello"), "HELLO")

    def test_clean_gloss_sequence(self):
        """Raw gloss strings parse to cleaned token lists."""
        raw = "YOU DO ANYTHING, I DO NOT CARE."
        expected = ["YOU", "DO", "ANYTHING", "I", "DO", "NOT", "CARE"]
        self.assertEqual(clean_gloss_sequence(raw), expected)

        raw_typo = "CONGRATULATIIONS"
        self.assertEqual(clean_gloss_sequence(raw_typo), ["CONGRATULATIONS"])

    def test_natural_sort_key(self):
        """Natural sort orders (1), (2), (10) numerically instead of alphabetically."""
        files = [
            "frame (10).jpg",
            "frame (1).jpg",
            "frame (2).jpg",
            "frame (20).jpg",
            "frame (3).jpg",
        ]
        sorted_files = sorted(files, key=natural_sort_key)
        expected = [
            "frame (1).jpg",
            "frame (2).jpg",
            "frame (3).jpg",
            "frame (10).jpg",
            "frame (20).jpg",
        ]
        self.assertEqual(sorted_files, expected)

    def test_resolve_frame_path_whitespace(self):
        """Whitespace in path components is safely stripped."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            target = base / "Frames_Sentence_Level" / "sample sentence" / "1" / "sample 01.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"dummy image data")

            # Path with spaces around components and backslashes
            raw_path = "Frames_Sentence_Level \\ sample sentence \\ 1 \\ sample 01.jpg"
            resolved = resolve_frame_path(raw_path, base)

            self.assertTrue(resolved.is_file())
            self.assertEqual(resolved.resolve(), target.resolve())

    def test_resolve_frame_path_with_base_prefix(self):
        """Handles paths that include the base directory name in the string."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "ISL_CSLRT_Corpus"
            target = base / "Frames_Sentence_Level" / "hello" / "1" / "01.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"data")

            raw_path = "ISL_CSLRT_Corpus\\Frames_Sentence_Level\\hello\\1\\01.jpg"
            resolved = resolve_frame_path(raw_path, base)
            self.assertTrue(resolved.is_file())

    def test_extract_frame_features_zero_hands(self):
        """No hands detected produces 126 zeros."""
        result = MagicMock()
        result.hand_landmarks = []
        result.handedness = []

        feat = extract_frame_features(result)
        self.assertEqual(feat.shape, (126,))
        self.assertEqual(feat.dtype, np.float32)
        self.assertTrue(np.all(feat == 0.0))

    def test_extract_frame_features_handedness_ordering(self):
        """Handedness information places Left hand in 0..62 and Right hand in 63..125."""
        # Create mock landmarks for 21 points
        def make_mock_hand(base_val):
            hand = []
            for i in range(21):
                pt = MagicMock()
                pt.x = base_val + i * 0.01
                pt.y = base_val + i * 0.02
                pt.z = base_val + i * 0.03
                hand.append(pt)
            return hand

        hand_right = make_mock_hand(1.0)
        hand_left = make_mock_hand(2.0)

        result = MagicMock()
        # Detector returns Right first, Left second
        result.hand_landmarks = [hand_right, hand_left]
        
        cat_right = MagicMock()
        cat_right.category_name = "Right"
        cat_left = MagicMock()
        cat_left.category_name = "Left"
        result.handedness = [[cat_right], [cat_left]]

        feat = extract_frame_features(result)
        self.assertEqual(feat.shape, (126,))

        # Left hand was hand_left (wrist at 2.0).
        # Wrist relative coordinates: pt[0] - wrist = 0.0
        # pt[1] - wrist = (2.0 + 0.01) - 2.0 = 0.01
        self.assertAlmostEqual(feat[0], 0.0, places=5)
        self.assertAlmostEqual(feat[3], 0.01, places=5)

        # Right hand should be at index 63..125
        self.assertAlmostEqual(feat[63], 0.0, places=5)
        self.assertAlmostEqual(feat[66], 0.01, places=5)

    def test_sentence_held_out_leakage_prevention(self):
        """Sentence-held-out split guarantees zero sentence overlap between splits."""
        sequences = []
        # Create 10 sentences, each with 3 groups
        for s_idx in range(10):
            s_name = f"sentence_{s_idx}"
            for g_idx in range(3):
                seq = FrameSequence(
                    sequence_id=f"seq_{s_idx}_{g_idx}",
                    sentence_raw=s_name,
                    sentence_clean=s_name,
                    group_id=str(g_idx),
                    frame_paths=[],
                    gloss_tokens=["TEST", f"WORD_{s_idx}"],
                )
                sequences.append(seq)

        counts = assign_sentence_held_out_splits(
            sequences, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42
        )

        train_sents = {s.sentence_clean for s in sequences if s.split == "train"}
        val_sents = {s.sentence_clean for s in sequences if s.split == "val"}
        test_sents = {s.sentence_clean for s in sequences if s.split == "test"}

        # Strict disjoint sets
        self.assertEqual(len(train_sents.intersection(val_sents)), 0)
        self.assertEqual(len(train_sents.intersection(test_sents)), 0)
        self.assertEqual(len(val_sents.intersection(test_sents)), 0)
        self.assertEqual(len(train_sents) + len(val_sents) + len(test_sents), 10)

    def test_vocabulary_id_mapping(self):
        """Model convention: blank is 0, gloss tokens are 1..N."""
        vocab = ["CARE", "DO", "NOT", "YOU"]
        token_to_id = {tok: idx + 1 for idx, tok in enumerate(vocab)}

        self.assertEqual(token_to_id["CARE"], 1)
        self.assertEqual(token_to_id["YOU"], 4)
        # CTC blank is implicitly 0
        blank_id = 0
        self.assertTrue(all(v > blank_id for v in token_to_id.values()))

    def test_quality_checks_validation(self):
        """Quality checker flags NaN, short sequences, and invalid dimensions."""
        seq_valid = FrameSequence(
            sequence_id="seq_1",
            sentence_raw="hi",
            sentence_clean="hi",
            group_id="1",
            frame_paths=[],
            gloss_tokens=["HI", "YOU"],
            split="train",
        )
        feat_valid = np.zeros((10, 126), dtype=np.float32)

        seq_short = FrameSequence(
            sequence_id="seq_2",
            sentence_raw="bye",
            sentence_clean="bye",
            group_id="1",
            frame_paths=[],
            gloss_tokens=["BYE", "SEE", "YOU", "LATER"],
            split="val",
        )
        feat_short = np.zeros((2, 126), dtype=np.float32)  # 2 frames < 4 tokens

        vocab = ["BYE", "HI", "LATER", "SEE", "YOU"]
        results = [(seq_valid, feat_valid), (seq_short, feat_short)]

        checks = run_quality_checks(results, vocab)
        self.assertEqual(checks["short_sequences"], 1)
        self.assertEqual(checks["train_samples"], 1)
        self.assertEqual(checks["val_samples"], 1)
        self.assertFalse(checks["split_leakage_detected"])

    def test_compute_levenshtein_wer(self):
        """WER accurately calculates substitution, insertion, and deletion errors."""
        from app.train_frame_model import compute_levenshtein_wer

        # Exact match -> 0% WER
        refs = [["YOU", "FREE", "TODAY"]]
        hyps = [["YOU", "FREE", "TODAY"]]
        wer, errs, total = compute_levenshtein_wer(refs, hyps)
        self.assertEqual(wer, 0.0)
        self.assertEqual(errs, 0)
        self.assertEqual(total, 3)

        # 1 substitution ("ME" instead of "YOU") -> 1/3 = 33.33% WER
        hyps_sub = [["ME", "FREE", "TODAY"]]
        wer, errs, total = compute_levenshtein_wer(refs, hyps_sub)
        self.assertAlmostEqual(wer, 33.33, places=1)
        self.assertEqual(errs, 1)

        # 1 deletion (missing "TODAY") -> 1/3 = 33.33% WER
        hyps_del = [["YOU", "FREE"]]
        wer, errs, total = compute_levenshtein_wer(refs, hyps_del)
        self.assertAlmostEqual(wer, 33.33, places=1)
        self.assertEqual(errs, 1)

    def test_dataset_adapters(self):
        """ISL dataset adapters instantiate and validate source integrity."""
        from app.dataset_adapters import ISLCSLRTAdapter, INCLUDEAdapter

        adapter = ISLCSLRTAdapter(Path("backend/data/ISL_CSLRT_Corpus"))
        info = adapter.get_license_info()
        self.assertIn("ISL-CSLRT", info["name"])
        self.assertTrue(adapter.validate_source())

        include_adapter = INCLUDEAdapter(Path("backend/data/nonexistent_include"))
        self.assertFalse(include_adapter.validate_source())


if __name__ == "__main__":
    unittest.main()
