# MODEL_EVALUATION_REPORT.md — Held-Out Test, Personalization & Speech-to-Sign Evaluation

All metrics below were measured directly by `backend/app/evaluate_models.py` and `backend/app/benchmark_signify.py` on held-out test splits (`backend/models/unified_evaluation_report.json` and `backend/models/signify_experiment_benchmarks.json`).

## 1. General Model Held-Out Test Results (`Major.pdf` Sec 7.1)

| Model | Test Split Size | Primary Accuracy / Exact Match | Secondary Metrics |
|---|---:|---:|---|
| **Alphabet v1** | 1,186 images | **76.14%** Top-1 | Macro-F1: **76.17%** |
| **Fingerspelling v1** | 192 clips (unseen signers) | **10.94%** Exact Word | CER: **26.21%**, Avg Edit Dist: **2.71**, 25/26 chars predicted |
| **Isolated v1 (Preserved)** | 169 images (113 classes) | 26.04% Top-1 | Top-3: 44.38%, Macro-F1: 15.26% |
| **Isolated v2 (Scaled)** | 169 images (113 classes) | **30.77%** Top-1 | Top-3: 47.93%, Macro-F1: **19.44%** |
| **Isolated v3 (Geometric+Cosine)** | 169 images (113 classes) | **30.77%** Top-1 | Top-3: **50.30%**, Macro-F1: 17.91% |
| **Isolated v4 (No-Sign Gated)** | 303 samples (162 valid + 141 negative) | **32.72%** Valid Top-1 | Top-3: **51.85%**, No-Sign TNR: **98.58%** (Gated FPR: **1.42%**) |
| **Continuous Baseline (`isl_bilstm_ctc.pt`)** | 97 sequences | 1.03% Exact | WER: 90.67%, 51.5% predicted `"YOU"` |
| **Continuous Frame v1 (Sentence Split)** | 61 sequences | 0.00% Exact | WER: 100.0% (unseen glosses in test sentences) |
| **Continuous Frame v2 (Group 7 Split)** | 93 sequences | **2.15%** Exact | WER: 92.12%, **64 distinct glosses predicted** (no `YOU` collapse) |

## 2. General vs. Personalized Adapter Benchmark (`Major.pdf` Sec 7.2)
- **Protocol:** `isolated_sign_model_v3.pt` evaluated on held-out isolated test subset (`N = 134`, `40` samples on classes with enrollment examples; `35` adaptation examples enrolled into temporary isolated profile; `64` general validation samples monitored for regression).
- **Results (`signify_experiment_benchmarks.json`):**
  - Validation gate on user holdout (`X_val`): **75.0%** (`accepted`, `general_regression = 0.0%`)
  - Adapted classes subset accuracy: **32.5%** (base) → **35.0%** (personalized, **+2.5%** improvement)
  - Overall test accuracy (`N=134`): **25.37%** → **25.37%** (**0.0%** regression)
  - Latency per sample: **0.0147 ms** (base) vs **0.0092 ms** (personalized batched)

## 3. Speech-to-Sign Phrase Lookup Evaluation (`Major.pdf` Sec 7.4)
- **Indexed Local Library:** 318 scanned corpus clips -> **220 browser-verified H.264 clips** covering **100 curated ISL sentence phrases + 80 verified individual/short-phrase gloss clips** (98 `FMP4` clips filtered out to prevent browser black screens).
- **No-Sign False-Positive Breakdown (`isolated_evaluation_v4.json`, held-out test negative split N=141):**
  - `empty` (N=57): **0.0%** FPR (`0/57`)
  - `incomplete` (N=24): **0.0%** FPR (`0/24`)
  - `non_sign_jitter` (N=16): **0.0%** FPR (`0/16`)
  - `random_motion` (N=24): **0.0%** FPR (`0/24`)
  - `resting` (N=20): **10.0%** single-frame FPR (`2/20`); also gated temporally when static over multi-frame sequence (`assess_sequence_quality`).
- **Test Utterances (10 queries: 8 supported/synonym, 2 unsupported):**
  - **Correct Routing Rate:** **100.0%** (`10 / 10`)
  - **Unsupported Phrases Correctly Flagged:** **2 / 2** (no misleading video played)
  - **Average Lookup Latency:** **3.27 ms**

## 4. Documented Limitations
- `isolated_sign_model_v3` Top-1 (`30.77%`, Top-3 `50.30%`) is constrained by very small sample count per class in `ISL-CSLRT Frames_Word_Level` (most classes have only 3–7 total images across 113 classes). Collecting 20–50 varied samples per sign (or gaining institutional access to FDMSE-ISL) is recommended to raise accuracy further.
- Continuous sentence WER remains high (`92.12%` on Group 7) because hand-only 126-d landmarks miss non-manual signals (facial expression/pose) and `ISL-CSLRT` has only ~5 training examples per sentence across 164 glosses.
