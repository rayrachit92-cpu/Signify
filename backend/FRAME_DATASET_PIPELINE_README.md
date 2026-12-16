# SignBridge AI — ISL Frame-Based Dataset Preparation Pipeline

This document describes the design, implementation, and usage of the frame-based data preparation pipeline for Indian Sign Language (ISL) continuous sign recognition using the sentence-level frames in the `ISL-CSLRT` corpus.

---

## 1. Dataset Source and Architecture

- **Dataset**: Indian Sign Language Continuous Sign Language Recognition and Translation (ISL-CSLRT) Corpus.
- **Location**: `backend/data/ISL_CSLRT_Corpus/`
- **Frame Directory**: `backend/data/ISL_CSLRT_Corpus/Frames_Sentence_Level/`
- **Annotation Workbook**: `backend/data/ISL_CSLRT_Corpus/corpus_csv_files/ISL_CSLRT_Corpus_frame_details.xlsx` (Sheet: `export_dataframe`)
- **Gloss CSV**: `backend/data/ISL_CSLRT_Corpus/corpus_csv_files/ISL Corpus sign glosses.csv`

### Protection of Existing Assets
The following baseline project assets are preserved and untouched:
- `backend/data/isl_ctc.npz` (original baseline dataset)
- `backend/data/vocab.json` (original baseline vocabulary)
- `backend/data/manifest.csv` (original baseline manifest)
- `backend/models/isl_bilstm_ctc.pt` (original baseline model weights)

All frame pipeline outputs use separate, versioned file names:
- `backend/data/frame_sequences_v1.npz`
- `backend/data/frame_vocab_v1.json`
- `backend/data/frame_manifest_v1.csv`
- `backend/data/frame_preprocessing_report_v1.json`

---

## 2. Annotation Workbook & Path Resolution

The sheet `export_dataframe` in `ISL_CSLRT_Corpus_frame_details.xlsx` contains 18,863 rows mapping each frame image to its sentence:
- **Columns**: `Sentence`, `Frames path`
- **Path convention in Excel**: Windows backslashes (e.g. `ISL_CSLRT_Corpus\Frames_Sentence_Level\are you free today\1\are you free today 01.jpg`)
- **Whitespace-Safe Resolution**: Raw path components often contain surrounding whitespace. The resolver `resolve_frame_path` strips whitespace from each component, normalizes backslashes to forward slashes, and resolves the file relative to `backend/data/ISL_CSLRT_Corpus/`.
- **Validation**: All 18,863 frame paths resolve to valid existing files on disk (0 missing files, 0 corrupted files).

---

## 3. Frame Grouping & Natural Sorting

- **Sequence Groups**: Images are grouped by `(clean_sentence, group_id)`, yielding **663 sequence groups** across 97 sentences (average: 28.5 frames per sequence; min: 6, max: 147).
- **Natural Numeric Sorting**: In the source workbook export, standard alphabetical sorting caused `frame (10).jpg` to precede `frame (2).jpg`. The pipeline uses natural sorting (`natural_sort_key`) via regular expression token splitting (`re.split(r'(\d+)', filename)`), ordering frames chronologically:
  `(1).jpg` $\to$ `(2).jpg` $\to$ `...` $\to$ `(9).jpg` $\to$ `(10).jpg` $\to$ `(11).jpg`.

---

## 4. Gloss Matching, Aliasing, and Typo Correction

- **Sentence Matching**: 97 unique sentence folders exist in the frame dataset.
- **Explicit Documented Alias**: Exactly one mismatch exists between the frame workbook and gloss CSV:
  - Frame details: `"which collegeschool are you from"`
  - Gloss CSV: `"which college school are you from"`
  - The pipeline applies this single documented alias, achieving **97/97 (100%)** sentence matching without uncontrolled fuzzy matching.
- **Gloss Typo Correction**: The source gloss CSV contains a known spelling typo:
  - Source: `"CONGRATULATIIONS"`
  - Cleaned: `"CONGRATULATIONS"`
- **Token Cleaning**: Punctuation artifacts (such as trailing periods in `"FINE."` or commas in `"ANYTHING,"`, `"MEDICINE,"`) are stripped while preserving semantics.
- **Vocabulary Size**: Exactly **164 unique gloss tokens** across all 97 sentences.
  - Model class indexing: Class 0 = `<blank>` (CTC blank token), Classes 1..164 = gloss tokens.

---

## 5. Feature Representation & Canonical Handedness

- **Feature Dimension**: Exactly **126 float32 values per frame** (21 landmarks $\times$ 3 coordinates [X, Y, Z] $\times$ 2 hands).
- **Coordinate Normalization**: Landmark coordinates are computed relative to the wrist landmark ($x_i - x_{\text{wrist}}$, $y_i - y_{\text{wrist}}$, $z_i - z_{\text{wrist}}$) to ensure scale and translation invariance.
- **Canonical Hand Ordering**:
  - Slot 0 (indices 0..62): **Left Hand**
  - Slot 1 (indices 63..125): **Right Hand**
  - Hand classification is determined using MediaPipe `handedness` category metadata. Missing hands are padded with 63 zeros. If no hands are detected, all 126 values are zero.
- **Detector**: MediaPipe `HandLandmarker` (`backend/models/hand_landmarker.task`) running in image mode.

---

## 6. Dataset Splitting & Leakage Prevention

- **Split Strategy**: Sentence-held-out partitioning.
  - To prevent sentence-level data leakage, all sequence groups for a given sentence are assigned to the same split.
  - Train: 77 sentences (~80% of sentences, 533 sequences)
  - Validation: 10 sentences (~10% of sentences, 69 sequences)
  - Test: 10 sentences (~10% of sentences, 61 sequences)
  - Split assignment is strictly deterministic (seed = 42).
  - Validation confirmed: **Zero sentence leakage** between train, val, and test splits.

### Important Limitations of Sentence-Held-Out Evaluation
1. **Unseen Words**: In a sentence-held-out split, words that appear only in held-out sentences (e.g., `(AGE)`, `COLLEGE`, `SCHOOL`, `HEART`, `PLAN`) have zero training samples. The model cannot learn sign representations for vocabulary tokens it was never trained on.
2. **Signer Independence**: The group numbers (1, 2, 3...) reflect recording sessions or signers, but without official signer identity metadata from the corpus creators, this split cannot be claimed as strictly signer-independent.
3. **Non-Manual Signals**: Hand landmarks alone do not capture facial expressions, head tilts, mouthing, or torso movements, which convey grammatical meaning in ISL.

---

## 7. How to Run Preprocessing

### Prerequisites
Activate the project virtual environment:
```bash
source backend/.venv/bin/activate
```

### Run Unit Tests
```bash
cd backend
PYTHONPATH=. python -m unittest tests/test_frame_pipeline.py
```

### Run Full Preprocessing Pipeline
```bash
PYTHONPATH=backend backend/.venv/bin/python backend/app/prepare_frame_data.py \
  --corpus-dir backend/data/ISL_CSLRT_Corpus \
  --output-npz backend/data/frame_sequences_v1.npz \
  --output-vocab backend/data/frame_vocab_v1.json \
  --output-manifest backend/data/frame_manifest_v1.csv \
  --output-report backend/data/frame_preprocessing_report_v1.json
```

---

## 8. Training Inspection & Recommendations (Pre-Training Audit)

Before commencing training with the frame dataset, the following audit findings in `backend/app/train.py` should be noted:

1. **Best Checkpoint Reloading**:
   - *Current issue*: `train.py` currently evaluates the test set using the in-memory model from the final epoch, rather than reloading the best validation checkpoint saved to disk. If overfitting occurs in later epochs, test performance is degraded.
   - *Fix*: Reload `torch.load(checkpoint_path)` prior to test set evaluation.
2. **Apple Silicon MPS Acceleration**:
   - *Current issue*: `train.py` checks `torch.cuda.is_available()` but falls back to CPU on macOS Apple Silicon.
   - *Fix*: Add `torch.backends.mps.is_available()` check (`device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))`).
3. **Comprehensive Metrics**:
   - *Current issue*: Evaluates only exact sequence match percentage.
   - *Fix*: Compute Word Error Rate (WER) and Levenshtein token distance alongside exact match.
4. **Checkpoint Metadata**:
   - *Current issue*: Saves raw `model.state_dict()` without configuration or vocabulary metadata.
   - *Fix*: Include `{'state_dict': model.state_dict(), 'vocab': vocab, 'input_size': 126, 'num_classes': len(vocab) + 1, ...}`.

---

## 9. Output Artifact Specifications

| File | Format | Description |
|---|---|---|
| `frame_sequences_v1.npz` | Compressed NumPy archive | `features` (N, T, 126), `input_lengths` (N,), `targets` (flat int64), `target_lengths` (N,), `splits` (N,), `signers` (N,), `sentences` (N,) |
| `frame_vocab_v1.json` | JSON list | 164 unique gloss tokens; index + 1 is model class ID; index 0 is `<blank>` |
| `frame_manifest_v1.csv` | CSV table | 663 rows: sequence ID, clean sentence, group ID, frame count, valid frames, zero hand count, gloss target, split |
| `frame_preprocessing_report_v1.json` | JSON report | Full corpus statistics, extraction performance, and quality check audit |
