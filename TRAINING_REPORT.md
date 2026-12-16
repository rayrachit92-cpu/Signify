# TRAINING_REPORT.md — SIGNIFY Multi-Task Model Training Summary

**Registry File:** `backend/models/model_registry.json` & SQLite `model_registry` table  
**Compute Platform:** macOS Apple Silicon ARM64 (Python 3.11.15, PyTorch 2.8.0 CPU; CUDA/MPS auto-detected when available)

## Trained Models Summary

| Model Key | Script | Architecture | Dataset | Early Stop / Best Epoch | Validation Metric |
|---|---|---|---|---:|---|
| `alphabet_v1` | `backend/app/train_alphabet.py` | `IsolatedSignClassifier(126, 256, 26)` | `alphabet_v1.npz` (5,536 tr / 1,188 val / 1,186 te) | 50 epochs (best 40-45) | Best Val Acc: **77.70%** |
| `fingerspelling_v1` | `backend/app/train_fingerspelling.py` | `BiLSTMCTC(126, 192, layers=2, classes=27)` | `fingerspelling_v1.npz` (268 tr / 39 val / 192 te) | Stopped ep 57 (best 37) | Best Val CER: **13.28%** |
| `isolated_v1` | `backend/app/train_isolated_model.py` | `IsolatedSignClassifier(126, 256, 113)` | `isolated_signs_v1.npz` (734 tr / 131 val / 169 te) | Best ep 16 | Best Val Acc: **31.30%** |
| `isolated_v2` | `backend/app/train_isolated_signs.py` | `IsolatedSignClassifier` + scale norm (113 classes) | `isolated_signs_v1.npz` | Stopped ep 63 (best 43) | Best Val Acc: **36.64%** |
| `isolated_v3` | `backend/app/train_isolated_v3.py` | `IsolatedGeometricClassifier(126+30geom, 320, cosine)` | `isolated_signs_v1.npz` | Stopped ep 69 | Best Val Acc: **36.64%** |
| `continuous_v1` | `backend/app/train_continuous_signs.py` | `BiLSTMCTC(126, 128, layers=2, classes=165)` | `frame_sequences_v1.npz` (sentence split) | Stopped ep 26 (best 1) | Best Val Loss: 5.6546 (100% WER on unseen words) |
| `continuous_v2` | `backend/app/train_continuous_v2.py` | `BiLSTMCTCV2(126->252 scaled+vel, 192, layers=2)` | `frame_sequences_v1.npz` (signer groups 1..5 / 6 / 7) | Stopped ep 48 | Best Val WER: **72.0%**, Val Exact up to **11.5%** |

## Key Training Observations
- **Scale normalization** (`hand_126_scaled_v2`) prevented distance/hand-size variance from degrading accuracy: Isolated validation accuracy improved from `31.30%` (`v1`) to `36.64%` (`v2`/`v3`), and Alphabet reached `77.70%`.
- **Sentence-held-out (`continuous_v1`) vs Group-split (`continuous_v2`):** Holding out entire sentences leaves ~15+ test glosses with zero training samples, forcing CTC toward blank outputs. Splitting across recording/signer groups (`1..5` train, `6` val, `7` test) with temporal velocity deltas allowed `BiLSTMCTCV2` to predict **64 distinct gloss tokens** on unseen Group 7 instead of collapsing to blanks or `"YOU"`.
