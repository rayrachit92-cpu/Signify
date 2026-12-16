# PREPROCESSING_REPORT.md — SIGNIFY Multi-Task Preprocessing Summary

**Pipeline Module:** `backend/app/cv_pipeline.py`  
**Legacy Baseline Preserved:** `backend/data/isl_ctc.npz`, `backend/data/vocab.json`, `backend/data/manifest.csv`, `backend/models/isl_bilstm_ctc.pt`

---

## 1. Static ISL Alphabet (`backend/app/prepare_alphabet_data.py`)
- **Output:** `datasets/processed/alphabet/alphabet_v1.npz`, `alphabet_vocab_v1.json`, `alphabet_manifest_v1.csv`
- **Feature Config:** `hand_126_scaled_v2` (126-d Left `[0..62]` / Right `[63..125]`, wrist-relative + palm-span scale normalized)
- **Images Scanned:** 12,637 (`0` corrupted)
- **Dropped Zero-Hand Images:** 4,727 (MediaPipe small-hand padded fallback with `min_hand_detection_confidence=0.25`)
- **Usable Samples:** **7,910** across **26** classes (`A`–`Z`)
- **Stratified Split (Seed 42):** Train = 5,536 | Val = 1,188 | Test = 1,186

## 2. Continuous Fingerspelling (`backend/app/prepare_fingerspelling_data.py`)
- **Output:** `datasets/processed/fingerspelling/fingerspelling_v1.npz`, `fingerspelling_vocab_v1.json`, `fingerspelling_manifest_v1.csv`
- **Feature Config:** `hand_126_scaled_v2` (frame stride 2, max frames 90)
- **Annotation Rows / Available Videos:** 1,308 rows / 499 MP4 clips (809 skipped as not downloaded)
- **Usable Sequences:** **499** across **26** uppercase letter classes (CTC class `0` = blank, `1..26` = `A..Z`)
- **Signer-Independent Split (`signer_split.csv` + deterministic train->val holdout):** Train = 268 | Val = 39 | Test = 192

## 3. Isolated ISL Signs (`backend/app/prepare_isolated_data.py`)
- **Output:** `backend/data/isolated_signs_v1.npz`, `isolated_vocab_v1.json`, `isolated_manifest_v1.csv`
- **Feature Config:** `hand_126_v1` (with `hand_126_scaled_v2` scaling applied in v2/v3 trainers)
- **Total Usable Samples:** **1,034** across **113** classes (classes with >= 3 samples; 49 zero-hand samples retained for negative robustness)
- **Stratified Split (Seed 42):** Train = 734 | Val = 131 | Test = 169

## 4. Continuous ISL Sentence Frames (`backend/app/prepare_frame_data.py`)
- **Output:** `backend/data/frame_sequences_v1.npz`, `frame_vocab_v1.json`, `frame_manifest_v1.csv`
- **Workbook Rows Resolved:** 18,863 / 18,863 (`0` missing, `0` corrupted, `0` duplicates)
- **Sentence Matching:** 97 / 97 sentences matched via exact normalization + single documented alias (`which collegeschool are you from` -> `which college school are you from`); typo fixed (`CONGRATULATIIONS` -> `CONGRATULATIONS`)
- **Sequence Groups Retained:** **662** (`(662, 147, 126)`, 1 zero-hand-only sequence filtered; 5,615 / 18,863 individual frames have 0 detected hands)
- **Vocabulary Size:** **164** gloss tokens (`0` = CTC blank, `1..164` = gloss IDs)
- **Splits Available:**
  - Sentence-held-out (`splits`): Train = 532 | Val = 69 | Test = 61 (`0` sentence leakage)
  - Signer/Group-held-out (`signers` 1..7): Groups 1..5 Train = 473 | Group 6 Val = 96 | Group 7 Test = 93

## 5. Known Vision Limitations
- 126-d hand-only vectors do not capture facial expressions, mouthing, head tilt, or torso posture (`holistic_210_v1` is implemented in `cv_pipeline.py` for future pose+face datasets).
- Some low-resolution 100x100 alphabet images and motion-blurred sentence frames yield 0 MediaPipe hand detections.
