# DATASET_REPORT.md — SIGNIFY Dataset Inspection & Validation

**Generated:** 2026-12-16T13:22:03+0530

> **Task Separation Policy:** Static alphabet signs, continuous fingerspelling sequences, isolated natural ISL signs, and continuous ISL gloss sentences are kept strictly separated across datasets, vocabularies, and models.

## 1. Dataset Availability & Licence Summary

| Dataset | Type | Source | Licence | Status | Images | Videos | Labels |
|---|---|---|---|---|---:|---:|---:|
| ISL Alphabet Dataset (Ayesha Hannure) | `static_alphabet` | https://github.com/ayesha-hannure/Indian-Sign-Language-dataset | Apache-2.0 | `verified` | 12637 | 0 | 26 |
| ISL Fingerspelling Dataset (IIIT-H / Kirandevraj) | `continuous_fingerspelling` | https://huggingface.co/datasets/kirandevraj/ISL-Fingerspelling | CC-BY-NC-4.0 | `partial` | 0 | 499 | 26 |
| ISL-CSLRT Corpus (SASTRA / Mendeley) | `continuous_and_isolated_isl` | https://data.mendeley.com/datasets/kcmpdxky7p/1 | CC-BY-4.0 (Research Use) | `already_present_local` | 19899 | 687 | 101 |
| FDMSE-ISL Dataset (RKMVERI) | `isolated_signs` | https://cs.rkmvu.ac.in/~isl/isl-dataset/ | Academic Research Only — Institutional Permission Required | `restricted_permission_required` | 0 | 0 | 0 |
| ISLRTC Indian Sign Language Dictionary | `speech_to_sign_reference` | https://islrtc.nic.in/faq/ | Government Copyright Policy — Permission Required / Not Bulk-Downloadable ML Archive | `restricted_reference_only` | 0 | 0 | 0 |

## 2. Per-Task Inspection Details

### Task 1: Static ISL Alphabet (`isl_alphabet`)
- **Status:** `ready`
- **Total Images:** 12637
- **Classes:** 26 (A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z)
- **Corrupted Images:** 0
- **Exact Duplicate Files:** 13
- **Class Count Range:** min=486, max=487, mean=486.04
- **Split Suitability:** Suitable for stratified 70/15/15 train/val/test split across classes

### Task 2: Continuous ISL Fingerspelling (`kirandevraj/ISL-Fingerspelling`)
- **Status:** `ready`
- **Annotation File:** `fingerspelling_annotations_updated.csv` (1308 rows, empty=0)
- **Total Video Clips:** 499
- **Missing Annotated Videos:** 809
- **Corrupted Videos:** 0
- **Unique Words:** 1149 | **Unique Letters:** 26
- **Split Suitability:** Use official signer_split.csv / split_info.csv when aligned with clips; otherwise group by source video ID so segments from same YouTube video stay together.

### Task 3: Isolated Natural ISL Signs (`ISL-CSLRT Frames_Word_Level`)
- **Status:** `ready`
- **Annotation Rows / Valid Images:** 1036 / 1036
- **Missing / Corrupted / Duplicate Paths:** 0 / 0 / 0
- **Raw Word Classes:** 114 (range: 2..110, mean=9.09)
- **Split Suitability:** Severe class imbalance (range 2..110); filter >= 3 samples per class and use stratified split + class-weighted loss.

### Task 4: Continuous ISL Sentences (`ISL-CSLRT Frames_Sentence_Level`)
- **Status:** `ready`
- **Frame Rows / Valid Images:** 18863 / 18863
- **Sentence Videos Available (`Videos_Sentence_Level`):** 687
- **Unique Frame Sentences / Sequence Groups:** 97 / 663
- **Unmatched Sentences:** 0
- **Unique Gloss Tokens:** 164
- **Split Suitability:** Use deterministic sentence-held-out group splitting (seed 42) to guarantee zero sentence leakage across splits.

## 3. Restricted / Reference-Only Sources
- **FDMSE-ISL (`cs.rkmvu.ac.in/~isl/isl-dataset/`):** Institutional permission request required (`restricted_permission_required`). Skipped without bypassing access controls.
- **ISLRTC Dictionary (`islrtc.nic.in/faq/`):** Government copyright notice (`restricted_reference_only`). Not scraped; offline Speech-to-Sign library uses locally licensed ISL-CSLRT videos instead.
