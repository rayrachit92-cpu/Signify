# PROJECT_AUDIT.md — SIGNIFY (Built on Existing SignBridge AI Project)

**Audit Date:** 2026-12-16  
**Project Root:** `/Users/rachitray/Downloads/SignBridge_AI_ISL_Dataset_Project`  
**Reference Specification:** `Major.pdf` (*SIGNIFY: Personalized Offline Bidirectional Sign Language and Speech Translator*, MIT Academy of Engineering, Pune) & `backend/FRAME_DATASET_PIPELINE_README.md`

---

## 1. Extracted Requirements from `Major.pdf`

1. **Project Objectives:**
   - Build a local, offline-capable, bidirectional Indian Sign Language (ISL) and speech translator (`SIGNIFY`).
   - **Path A (Sign-to-Speech):** Camera video → MediaPipe landmark extraction (hand, face, pose where supported) & normalization → Temporal sequence buffer → Shared base recognition model (LSTM/Transformer) + per-user lightweight personal adapter ($\varphi_u$) → Confidence check ($\tau$) & user confirmation/correction → Text assembly → Offline Text-to-Speech (TTS).
   - **Path B (Speech-to-Sign):** Microphone input → Offline Automatic Speech Recognition (ASR) → Text normalization & phrase/intent matching → Curated local sign-video library ($\mathcal{L}$) → Validated video/phrase playback + explicit "unsupported phrase" handling (never fabricate signs or play unrelated clips).
   - **Personalization System:** Shared frozen base model ($f_\theta$), separate local user profiles, verified correction dataset ($D_u$) populated *only* from explicitly confirmed/corrected predictions, candidate adapter validation gate (no regression beyond tolerance), model versioning, rollback, and complete profile deletion/export.
   - **Evaluation Protocol:** Compare general base model vs. personalized model on held-out test recordings (Word/Top-1 accuracy, Macro F1-score, Sentence/Word Error Rate, latency, offline test matrix with network disabled).

2. **Target Architecture & Technologies Specified in `Major.pdf`:**
   - **Input/Vision:** OpenCV + MediaPipe (hands, face, pose landmarks normalized relative to reference/scale).
   - **Models:** PyTorch temporal models (LSTM / BiLSTM / Transformer) + lightweight personal adapter/classifier ($\varphi_u$) + optional ONNX Runtime.
   - **Persistence:** Local SQLite database + local filesystem storage for checkpoints, adapters, verified examples, vocabularies, and sign videos.
   - **Speech I/O:** Offline-compatible TTS engine (not solely browser `speechSynthesis`, which may fail or use network voices) + offline ASR engine (e.g., Vosk or local ASR model).
   - **UI Screens:** Profile selection/creation & consent notice, live recognition camera preview, confidence-aware correction/confirmation panel, translated text & offline speech controls, speech-to-sign video player, and personalization status/model version management.

---

## 2. Existing Codebase Inventory

### 2.1 Frontend (`frontend/`)
- **Framework:** React 18.3.1, TypeScript ~5.6.3, Vite 6.0.0, `@mediapipe/tasks-vision` ^1.2.3.
- **Entry & Source Files:**
  - `frontend/src/App.tsx` (1015 lines): Single-page interface currently branded **SignBridge AI**. Manages webcam (`getUserMedia`), local WASM `HandLandmarker` (`/wasm`, `/models/hand_landmarker.task` with CDN fallback), 126-d vector extraction (`extractVector` with Left `[0..62]` / Right `[63..125]` slot ordering), rolling buffer (`rollingBufferRef`), motion detection, `/predict-sequence` POST every 850ms, text accumulation, copy/clear/history, and browser `window.speechSynthesis`.
  - Unused/partially disconnected helper hooks exist: `frontend/src/hooks/useApi.ts`, `useCamera.ts`, `useSpeech.ts`, `frontend/src/types.ts` (note `App.tsx` implements its own fetch/camera/speech logic inline rather than using the hooks).
  - Pre-bundled local WASM + `hand_landmarker.task` exist in `frontend/public/wasm` and `frontend/public/models/` (good for offline frontend MediaPipe!).

### 2.2 Backend (`backend/`)
- **Framework:** FastAPI 0.115.6, Uvicorn 0.34.0, PyTorch 2.8.0 (CPU/MPS), MediaPipe 1.1.0, OpenCV 5.0.0.93, Pandas 2.2.2, OpenPyXL 3.1.5, Scikit-learn 1.5.1.
- **Entry Point (`backend/app/main.py`):**
  - Routes: `GET /health`, `GET /api/health`, `GET /vocabulary`, `GET /api/vocabulary`, `GET /model-info`, `GET /api/model-info`, `POST /predict-sequence` (aliased to `/api/predict`, `/api/recognize`).
  - Loads two models:
    1. `backend/models/isolated_sign_model_v1.pt` (`IsolatedSignClassifier`, 113 classes, 126-d input, residual MLP).
    2. `backend/models/isl_bilstm_ctc.pt` (`BiLSTMCTC`, 167 tokens + blank = 168 classes, 126-d input).
  - Runs isolated model first (`confidence_threshold = 0.25`), then falls back to `BiLSTMCTC` + `ctc_greedy_decode`.
- **Models & Architectures:**
  - `backend/app/model.py`: `BiLSTMCTC(input_size=126, hidden_size=128, num_layers=2, num_classes=...)`.
  - `backend/app/isolated_model.py`: `IsolatedSignClassifier(input_size=126, hidden_size=256, num_classes=113, dropout=0.3)` — temporally averages over non-zero frames when given `(B, T, 126)`, with `predict_with_threshold`.
  - `backend/app/decoding.py`: `ctc_greedy_decode`.
- **Data & Training Scripts:**
  - `backend/app/prepare_data.py`: Video-based baseline prep (`isl_ctc.npz`, `vocab.json`, `manifest.csv`). Note: uses unordered `result.hand_landmarks[:2]` without handedness sorting!
  - `backend/app/prepare_frame_data.py`: Sentence-level frame pipeline (`frame_sequences_v1.npz` [662, 147, 126], `frame_vocab_v1.json` [164 tokens], `frame_manifest_v1.csv`, `frame_preprocessing_report_v1.json`). Uses canonical Left/Right wrist-relative 126-d landmarks, sentence-held-out split (532 train / 69 val / 61 test).
  - `backend/app/prepare_isolated_data.py`: Word-level isolated prep (`isolated_signs_v1.npz` [1034, 126], `isolated_vocab_v1.json` [113 classes], `isolated_manifest_v1.csv`, `isolated_preprocessing_report_v1.json`).
  - `backend/app/train.py` & `backend/app/evaluate.py`: Baseline BiLSTM-CTC training/evaluation on `isl_ctc.npz`. Test Exact Match: `1.03%`, WER: `90.67%` (severe `YOU` bias, 51.5% predictions are `YOU`).
  - `backend/app/train_frame_model.py`: Improved BiLSTM-CTC trainer with MPS support, WER, best-checkpoint reload, frequency penalty — **not yet executed to produce `frame_bilstm_ctc_v1.pt`**.
  - `backend/app/train_isolated_model.py`: Isolated classifier trainer — already run; saved `isolated_sign_model_v1.pt` (Val Acc `31.3%`, Test Top-1 `26.04%`, Test Top-3 `44.38%`, `N=169`).
  - `backend/app/dataset_adapters.py` & `backend/app/analyze_vocabulary.py`: Adapter scaffolding (`ISLCSLRTAdapter`, `INCLUDEAdapter`) and vocabulary diagnostics (`vocabulary_analysis_report.json`).
- **Tests:** `backend/tests/test_frame_pipeline.py` (14 unit tests, all passing).
- **Startup (`run.sh`):** Starts backend Uvicorn on `127.0.0.1:8000` + Vite frontend on port `5173`.

---

## 3. Gap Analysis: Existing vs. Required (`SIGNIFY` + Prompt Specs)

| Module / Requirement | Current Status | Gap / Missing Functionality |
|---|---|---|
| **Dataset Download Manager** | Missing (`datasets/` folder & CLI scripts do not exist) | Need `datasets/{raw,extracted,processed,reports,manifests}/`, `dataset_manager.py`, `download_datasets.py`, `inspect_datasets.py`, `validate_datasets.py` covering ISL Alphabet, ISL Fingerspelling, ISL-CSLRT, FDMSE-ISL, ISLRTC Dictionary with license & checksum verification. |
| **Dataset Inspection & Separation** | Partial (`vocabulary_analysis_report.json` covers ISL-CSLRT only) | Need unified inspection across all 4 separated tasks (static alphabet, continuous fingerspelling, isolated signs, continuous sentence glosses) generating `datasets/reports/dataset_inspection_report.json` and `DATASET_REPORT.md`. |
| **Consistent CV Pipeline (Hands/Face/Pose)** | Hand-only 126-d; mismatch between `prepare_data.py` (no handedness) and frontend/v1 scripts (canonical L/R); no face/pose support; frontend flips/mirrors or MediaPipe coordinate conventions need explicit parity | Need shared `backend/app/cv_pipeline.py` (and matching frontend extraction) supporting canonical 126-d hand mode (preserving v1 compatibility) + versioned holistic (hand+pose+face) feature extraction config saved with checkpoints. |
| **Model A: ISL Alphabet Classifier** | Missing | Need dataset prep + `train_alphabet.py` + checkpoint + word-builder support. |
| **Model B: Continuous Fingerspelling** | Missing | Need dataset prep + `train_fingerspelling.py` (temporal LSTM/BiLSTM/Transformer) + checkpoint. |
| **Model C: Isolated ISL Sign Classifier** | Basic MLP exists (`isolated_sign_model_v1.pt`, 26.04% Top-1 acc) | Needs improved feature normalization (scale-invariant wrist-relative normalization, temporal sequence modeling for multi-frame isolated clips/augmentation), `train_isolated_signs.py`, additional permitted datasets if available, and model registry integration. |
| **Model D: Continuous ISL Recognition** | `frame_sequences_v1.npz` exists, `train_frame_model.py` exists, checkpoint NOT trained (`frame_bilstm_ctc_v1.pt` missing); baseline `isl_bilstm_ctc.pt` has 90.67% WER | Need `train_continuous_signs.py`, real training on `frame_sequences_v1.npz` (and checking why `frame_sequences_v1.npz` had 662 vs 663 sequences), `evaluate_models.py`, and Model Registry JSON/DB. |
| **Personalization System** | Completely missing | Need shared frozen base + per-user lightweight adapter ($\varphi_u$), local SQLite user profiles, explicit user confirmation/correction UI & workflow, validation gate before activating $\varphi'_u$, adapter versioning, rollback, and profile deletion/export. |
| **Offline Text-to-Speech (TTS)** | Browser `window.speechSynthesis` only | Need backend offline TTS engine (`/api/tts` using macOS `say` / `pyttsx3` / local neural/system TTS generating WAV/audio playable offline regardless of browser online voices) + frontend audio playback + controls. |
| **Offline Speech-to-Sign (ASR + Video Library)** | Completely missing | Need offline ASR (Vosk or `faster-whisper` / offline Whisper / SpeechRecognition local model), text normalization & phrase-intent mapper, curated local sign-video library (indexed from permitted local ISL-CSLRT `Videos_Sentence_Level/` + metadata in SQLite), clip player endpoint (`/api/videos/...`), and explicit "unsupported phrase" handling. |
| **SQLite Database** | Missing (no DB file or schema) | Need `backend/app/database.py` storing profiles, preferences, verified corrections, personalization metadata, model versions, vocabulary, sign-video metadata, and app settings. |
| **Unified Frontend (`SIGNIFY`)** | Single-view SignBridge UI only | Upgrade in-place (preserving dark + mint-green theme) into SIGNIFY with navigation tabs/views: Dashboard, Sign-to-Text/Speech (with recognition mode selector, confidence confirmation & correction loop), Speech-to-Sign (mic/text -> local video player), User Profiles & Personalization Settings, Model/Dataset/Offline Status. |
| **Unified Pipeline CLI** | Missing | Need `backend/app/pipeline.py` supporting `download`, `inspect`, `preprocess`, `train --task ...`, `evaluate`, `all` + macOS/Linux/PowerShell docs. |
| **Deliverable Reports & Tests** | Partial (14 unit tests for frame pipeline only) | Need comprehensive test suite + offline verification + all 10 required markdown reports. |

---

## 4. Bugs & Technical Issues Identified in Existing Code

1. **`prepare_data.py` Hand Ordering Bug:** `extract_features()` iterates `result.hand_landmarks[:2]` without checking MediaPipe `handedness`, whereas `prepare_frame_data.py`, `prepare_isolated_data.py`, and `App.tsx` enforce canonical Left (`0..62`) / Right (`63..125`) slots.
2. **Baseline `isl_bilstm_ctc.pt` Class Collapse:** `evaluation_report.txt` confirms `51.5%` of test predictions output `YOU` (`1.03%` exact match, `90.67%` WER) due to baseline training collapse and lack of canonical handedness/class balancing.
3. **`main.py` Missing `MPS` & Hardcoded Paths:** `main.py` uses `cuda` or `cpu` only (ignores Apple Silicon `mps` for training/inference if desired, though CPU latency is 3.5ms), hardcodes `confidence_threshold=0.25` in `/predict-sequence` (ignoring `req.min_confidence` for isolated model), and `/vocabulary` & `/model-info` only report the broken baseline CTC model (`vocab.json`, 167 tokens) rather than active/all registered models.
4. **Frontend `App.tsx` Disconnects:**
   - Hardcoded `frontend/src/App.tsx` ignores `frontend/src/hooks/{useApi,useCamera,useSpeech}.ts`.
   - `startCamera()` hits `${API}/api/health`, while periodic health check hits `${API}/health`.
   - When camera runs, there is no user confirmation/correction prompt when confidence is low/uncertain (required by `Major.pdf` Section 4.1.5 / 6.3).
   - Relies strictly on browser `window.speechSynthesis`, failing offline if no local OS voice is exposed to Chrome/Chromium without system fallback, and lacks `Speech-to-Sign`, `Profile`, and `Personalization` flows.
   - `frontend/src/App.tsx` has CDN fallback URLs for MediaPipe WASM/model — local `/wasm` and `/models` exist, which is good, so offline fallback order works, though we should ensure local-first behavior works completely offline without network errors.
5. **Scale Invariance in Feature Vector:** Current 126-d features are wrist-relative (`p - wrist`) WITHOUT scale normalization (dividing by palm/hand scale) and without temporal dynamics/normalization metadata saved alongside checkpoints. (Note: `isolated_sign_model_v1.pt` expects unscaled wrist-relative 126-d features, so v1 compatibility must be preserved while improved v2/task-specific extractors use versioned feature configs!)
6. **`frame_sequences_v1.npz` Truncated by 1 Sequence:** `frame_preprocessing_report_v1.json` shows `total_sequence_groups: 663`, `npz_shape: [662, 147, 126]` (`zero_hand_only_sequences: 1` was filtered out cleanly, leaving 662 valid sequences), and `train_frame_model.py` has not been run yet.
7. **`requirements.txt` Incomplete:** `backend/requirements.txt` only lists 5 packages (`fastapi`, `uvicorn`, `pydantic`, `numpy`, `torch`) and lacks `opencv-python`, `mediapipe`, `pandas`, `openpyxl`, `scikit-learn`, `huggingface_hub`, `requests`, `tqdm`, `vosk`/`soundfile`, etc.
8. **`run.sh` Model Path Check:** `run.sh` only checks `isl_bilstm_ctc.pt` and `vocab.json`, not SQLite DB, isolated/alphabet/continuous models, or offline speech models.

---

## 5. Phased Implementation Plan

1. **Phase 1 (Complete):** Audit `Major.pdf` + codebase → `PROJECT_AUDIT.md`.
2. **Phase 2 (Datasets Download Manager):** Build `datasets/` hierarchy, `dataset_manager.py`, `download_datasets.py`, `inspect_datasets.py`, `validate_datasets.py`. Inspect external URLs (ISL Alphabet GitHub, HuggingFace ISL-Fingerspelling, Mendeley ISL-CSLRT, FDMSE-ISL, ISLRTC Dictionary) cleanly without bypassing restrictions; download only accessible & licensed datasets.
3. **Phase 3 (Inspection & Validation):** Run inspection across all datasets → `datasets/reports/dataset_inspection_report.json` & `DATASET_REPORT.md` (+ root deliverables).
4. **Phase 4-5 (Consistent CV & Frame Pipeline):** Create unified CV feature extraction (`backend/app/cv_pipeline.py`), preserve `prepare_frame_data.py` & baseline files, verify/update `frame_sequences_v1` validation, support hands/pose/face feature configs.
5. **Phase 6 (Model Training & Evaluation):** Implement & run `train_alphabet.py`, `train_fingerspelling.py`, `train_isolated_signs.py`, `train_continuous_signs.py`, `evaluate_models.py`, and Model Registry (`backend/models/model_registry.json` + SQLite).
6. **Phase 7 & 10 (SQLite + Personalization):** Implement `backend/app/database.py` & `backend/app/personalization.py` (user profiles, isolated example bank $D_u$, lightweight residual/head adapter $\varphi_u$, validation gate, versioning, rollback, profile delete/export).
7. **Phase 8 & 9 (Offline Speech I/O):** Implement `backend/app/speech_tts.py` (offline TTS via local system/pyttsx3 generating WAV audio served by FastAPI), `backend/app/speech_asr.py` (offline ASR via Vosk + downloaded open-license Vosk small English model if accessible), and curated local `sign_video_library` mapped from permitted local ISL-CSLRT videos.
8. **Phase 11 (Backend & Frontend Integration):** Expose full SIGNIFY REST API in `backend/app/main.py` and enhance `frontend/` into SIGNIFY (Dashboard, Sign-to-Text/Speech with task modes & confirmation/correction modal, Speech-to-Sign player, Profiles & Personalization, Model & Offline Status) preserving dark + mint-green styling.
9. **Phase 12 (Pipeline CLI & Dependencies):** Build `backend/app/pipeline.py`, update `requirements.txt` & `run.sh`.
10. **Phase 13-14 (Testing, Offline Verification & Final Reports):** Write & execute automated tests (`pytest`/`unittest`), run offline test suite, and produce all 10 required reports backed strictly by measured outputs.
