# DATASET_DOWNLOAD_REPORT.md — SIGNIFY Dataset Acquisition & Integrity Report

**Generated:** 2026-12-16  
**Tooling:** `dataset_manager.py`, `download_datasets.py`, `datasets/manifests/dataset_manifest.json`

## Summary of Configured Sources

| Dataset Key | Source | Licence | Status | Images | Videos | Labels | Integrity / Notes |
|---|---|---|---:|---:|---:|---:|---|
| `isl_alphabet` | https://github.com/ayesha-hannure/Indian-Sign-Language-dataset (`dataset_ISL.zip`) | Apache-2.0 | `verified` | 12,637 | 0 | 26 | Downloaded 115.11 MB, SHA-256 `b6e253c70ee65d6cbd3805e6ed2a0656673bbf3e0684c6e9ea2011f3caa6fb78`, `testzip()` passed cleanly. |
| `isl_fingerspelling` | https://huggingface.co/datasets/kirandevraj/ISL-Fingerspelling | CC-BY-NC-4.0 | `partial` (verified subset) | 0 | 499 | 26 letters / 1,149 words | Downloaded 499 MP4 clips + all 12 annotation CSV/JSON files (`1,562` files total) via `huggingface_hub` before anonymous IP rate limit (`HTTP 429`). Every downloaded clip opened cleanly (`0` corrupted videos). |
| `isl_csltr` | https://data.mendeley.com/datasets/kcmpdxky7p/1 | CC-BY-4.0 (Research Use) | `already_present_local` | 19,899 | 687 | 101 | Verified local `backend/data/ISL_CSLRT_Corpus/` without re-downloading. Codec audit found 589 `h264` and 98 `FMP4` sentence clips. |
| `fdmse_isl` | https://cs.rkmvu.ac.in/~isl/isl-dataset/ | Academic Permission Required | `restricted_permission_required` | 0 | 0 | 0 | Not downloaded; requires formal institutional request (`datasets/raw/fdmse_isl/PERMISSION_REQUIRED.md`). |
| `islrtc_dictionary` | https://islrtc.nic.in/faq/ | Govt. Copyright Policy | `restricted_reference_only` | 0 | 0 | 0 | Not scraped; offline Speech-to-Sign uses verified local H.264 ISL-CSLRT videos (`datasets/raw/islrtc_dictionary/COPYRIGHT_NOTICE.md`). |

## Speech Resource Downloads (Offline Speech I/O)
- **Offline ASR Model:** `vosk-model-small-en-in-0.4` (Indian English, Apache-2.0, `backend/models/asr/vosk-model-small-en-in-0.4/`) — downloaded, `testzip()` passed, extracted cleanly.
- **Offline TTS:** macOS native `/usr/bin/say` (`WAVE`, `LEI16@22050`), verified offline WAV synthesis without external API dependencies.
