# OFFLINE_TEST_REPORT.md — SIGNIFY Offline Operation Verification

**Test Date:** 2026-12-16  
**Environment:** macOS Apple Silicon (ARM64), Python 3.11.15, Offline Sandboxed TestClient + Local Engine Execution

| Offline Test Case (`Major.pdf` Table 7.3) | Expected Behavior | Measured Result |
|---|---|---|
| Load Base Models (`alphabet_v1`, `fingerspelling_v1`, `isolated_v3`, `continuous_v2`) | Load locally from `backend/models/` with zero network access | **PASS** — All 4 active task models load in `< 0.2s` from local checkpoints |
| User Profile Creation & Isolation | Separate SQLite rows & disk directories; deletion removes all user data | **PASS** — Verified in `test_database_profile_isolation_and_personalization` (`backend/tests/test_signify_system.py`) |
| Webcam Sign Recognition Inference | `/predict-sequence` runs locally across all 4 tasks without internet | **PASS** — Verified HTTP 200 across `isolated`, `alphabet`, `fingerspelling`, `continuous` |
| Verified Correction & Adapter Validation Gate | Rejects `confirmed_by_user=False`; saves & trains per-user `.pt` adapter locally | **PASS** — Candidate accepted when `general_regression == 0.0%`; rollback to `v0` verified |
| Offline Text-to-Speech (`/api/tts`) | Generates non-empty local WAV audio without cloud synthesis | **PASS** — macOS `say` generated **112,766-byte** WAV locally (empty/0-frame guard active) |
| Offline Speech-to-Text (`/api/asr/transcribe`) | Transcribes 16kHz PCM audio offline via Vosk `vosk-model-small-en-in-0.4` | **PASS** — Transcribed `"bring water for me"` (`conf=1.0`), `"are you free today"` (`conf=0.9135`), `"hi how are you"` (`conf=1.0`); silent WAV handled cleanly |
| Verified Sign Video Streaming (`/api/videos/{clip_id}`) | Serves browser-safe H.264 MP4 with HTTP `Range` (`206 Partial Content`) offline | **PASS** — Returned `206 Partial Content`, `video/mp4`, excluding 98 unplayable `FMP4` clips |
| Unsupported Speech Phrase Handling | Explicitly flags unknown words & offers closest phrases without fabricating clips | **PASS** — `10/10` test utterances routed accurately |

## Items Requiring Network Only During Initial Setup
- Downloading external datasets (`dataset_ISL.zip`, HuggingFace `ISL-Fingerspelling`) and `vosk-model-small-en-in-0.4.zip` before offline deployment. After setup, 100% of recognition, personalization, ASR, TTS, and video playback run offline (local MediaPipe WASM + `.task` bundle in `frontend/public/`).
