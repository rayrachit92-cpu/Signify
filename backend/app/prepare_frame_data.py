"""
prepare_frame_data.py
=====================
Frame-based ISL Dataset Preparation Pipeline for SignBridge AI.

Processes the sentence-level frame images from the ISL-CSLRT corpus into
landmark feature sequences suitable for BiLSTM-CTC temporal sequence modeling.

Features:
- Whitespace-safe path resolution
- Natural numeric filename sorting (e.g. frame (2) before frame (10))
- Robust gloss and sentence matching with explicit aliases and typo correction
- MediaPipe HandLandmarker feature extraction (126 features per frame: 21 XYZ relative landmarks x 2 hands)
- Canonical left/right hand ordering based on MediaPipe handedness
- Leakage-free sentence-held-out dataset splitting
- Comprehensive quality checks and validation
- Versioned artifact saving (leaves existing isl_ctc.npz untouched)
"""

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import openpyxl
import pandas as pd

# Suppress matplotlib font cache noise if imported downstream
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

# -------------------------------------------------------------------------
# Normalization, Alias, and Typo Rules
# -------------------------------------------------------------------------

# Documented single sentence mismatch between frame details and gloss CSV
SENTENCE_ALIASES: Dict[str, str] = {
    "which collegeschool are you from": "which college school are you from",
}

# Source dataset typo corrections in sign glosses
GLOSS_TYPO_CORRECTIONS: Dict[str, str] = {
    "CONGRATULATIIONS": "CONGRATULATIONS",
}


def clean_sentence(sentence: str) -> str:
    """Normalize sentence text: lowercase, strip, collapse repeated whitespace, strip trailing punctuation."""
    if not sentence:
        return ""
    text = str(sentence).strip().lower()
    text = re.sub(r"\s+", " ", text)
    # Strip boundary punctuation but preserve inner alphanumeric
    text = text.strip(".,;:?!'\"")
    return text


def apply_sentence_alias(sentence: str) -> str:
    """Apply documented explicit sentence alias."""
    norm = clean_sentence(sentence)
    return SENTENCE_ALIASES.get(norm, norm)


def clean_gloss_token(token: str) -> str:
    """Clean a single gloss token: uppercase, strip punctuation, apply known typo fixes."""
    t = str(token).strip().upper()
    # Strip boundary punctuation (e.g. 'FINE.' -> 'FINE', 'MEDICINE,' -> 'MEDICINE')
    # Preserves parens in '(AGE)' if desired, or strips them
    t = t.strip(".,;:?!'\"")
    # Apply typo correction
    t = GLOSS_TYPO_CORRECTIONS.get(t, t)
    return t


def clean_gloss_sequence(raw_gloss: str) -> List[str]:
    """Parse raw gloss string into a cleaned list of gloss tokens."""
    if not raw_gloss or not str(raw_gloss).strip():
        return []
    raw_tokens = str(raw_gloss).strip().split()
    cleaned = [clean_gloss_token(tok) for tok in raw_tokens if tok.strip()]
    return [c for c in cleaned if c]


def natural_sort_key(path_or_name: str) -> list:
    """
    Split string into numeric and non-numeric components for natural sorting.
    Ensures 'frame (2).jpg' comes before 'frame (10).jpg'.
    """
    s = str(path_or_name)
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", s)]


# -------------------------------------------------------------------------
# Path Resolution
# -------------------------------------------------------------------------

def resolve_frame_path(raw_path: str, base_dir: Path) -> Path:
    """
    Safely resolve a frame image path from the annotation workbook.
    Handles Windows backslashes and trims leading/trailing whitespace
    from each path component.
    """
    if not raw_path or not str(raw_path).strip():
        raise ValueError("Empty frame path")

    raw_str = str(raw_path).strip().replace("\\", "/")
    # If the path starts with the base directory name (e.g. ISL_CSLRT_Corpus/...),
    # strip that prefix since base_dir points to ISL_CSLRT_Corpus
    parts = [p.strip() for p in raw_str.split("/") if p.strip()]
    if parts and base_dir.name and parts[0] == base_dir.name:
        parts = parts[1:]

    resolved = base_dir.joinpath(*parts)
    return resolved


def resolve_project_path(path_str: str) -> Path:
    """
    Resolve a path whether running from repo root or backend/ directory.
    """
    p = Path(path_str)
    if p.exists():
        return p
    # Try prepending 'backend' if run from root
    if (Path("backend") / p).exists():
        return Path("backend") / p
    # Try stripping 'backend/' if run from backend/
    parts = p.parts
    if parts and parts[0] == "backend":
        sub_p = Path(*parts[1:])
        if sub_p.exists():
            return sub_p
    return p


# -------------------------------------------------------------------------
# Landmark Feature Extraction
# -------------------------------------------------------------------------

def extract_frame_features(result) -> np.ndarray:
    """
    Extract exactly 126 float32 values from MediaPipe HandLandmarker result.
    21 XYZ coordinates relative to wrist for 2 hands (21 * 3 * 2 = 126).
    
    Preserves canonical hand order:
      Slot 0 (0..62): Left hand
      Slot 1 (63..125): Right hand
    Pads missing hands with zeros.
    """
    output = np.zeros(126, dtype=np.float32)

    if not result or not result.hand_landmarks:
        return output

    # Check handedness categories
    left_hand = None
    right_hand = None
    unassigned = []

    for idx, hand in enumerate(result.hand_landmarks):
        label = None
        if hasattr(result, "handedness") and idx < len(result.handedness):
            cats = result.handedness[idx]
            if cats:
                label = cats[0].category_name

        if label == "Left" and left_hand is None:
            left_hand = hand
        elif label == "Right" and right_hand is None:
            right_hand = hand
        else:
            unassigned.append(hand)

    # Assign remaining hands if handedness was missing or duplicate
    if left_hand is None and unassigned:
        left_hand = unassigned.pop(0)
    if right_hand is None and unassigned:
        right_hand = unassigned.pop(0)

    # Fill left hand (indices 0..62)
    if left_hand:
        wrist = left_hand[0]
        offset = 0
        for pt in left_hand:
            output[offset] = pt.x - wrist.x
            output[offset + 1] = pt.y - wrist.y
            output[offset + 2] = pt.z - wrist.z
            offset += 3

    # Fill right hand (indices 63..125)
    if right_hand:
        wrist = right_hand[0]
        offset = 63
        for pt in right_hand:
            output[offset] = pt.x - wrist.x
            output[offset + 1] = pt.y - wrist.y
            output[offset + 2] = pt.z - wrist.z
            offset += 3

    return output


# -------------------------------------------------------------------------
# Corpus Loading and Grouping
# -------------------------------------------------------------------------

@dataclass
class FrameSequence:
    sequence_id: str
    sentence_raw: str
    sentence_clean: str
    group_id: str
    frame_paths: List[Path]
    gloss_tokens: List[str]
    split: str = "train"
    zero_hand_frames: int = 0
    total_frames: int = 0
    valid_frames: int = 0


def load_and_group_annotations(
    xlsx_path: Path,
    gloss_csv_path: Path,
    corpus_base_dir: Path,
) -> Tuple[List[FrameSequence], Dict[str, List[str]], Dict]:
    """
    Load frame annotations and gloss CSV, resolve paths, and group into sequences.
    """
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Frame details workbook not found: {xlsx_path}")
    if not gloss_csv_path.exists():
        raise FileNotFoundError(f"Gloss CSV not found: {gloss_csv_path}")

    # 1. Load Glosses
    gloss_df = pd.read_csv(gloss_csv_path)
    gloss_map: Dict[str, List[str]] = {}
    gloss_raw_map: Dict[str, str] = {}
    for _, row in gloss_df.iterrows():
        s_clean = clean_sentence(row["Sentence"])
        raw_gloss = str(row["SIGN GLOSSES"])
        gloss_map[s_clean] = clean_gloss_sequence(raw_gloss)
        gloss_raw_map[s_clean] = raw_gloss

    # 2. Load Frame Workbook
    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    if "export_dataframe" not in wb.sheetnames:
        raise ValueError(f"Sheet 'export_dataframe' not found in {xlsx_path}")
    sheet = wb["export_dataframe"]

    # Group frame paths by (sentence_clean, group_id)
    # Mapping: (sentence_clean, group_id) -> list of resolved Paths
    grouped_paths: Dict[Tuple[str, str], List[Path]] = {}
    sentence_raw_names: Dict[str, str] = {}
    seen_paths: Set[str] = set()

    total_rows = 0
    missing_files = 0
    duplicate_paths = 0

    for i, row in enumerate(sheet.iter_rows(values_only=True)):
        if i == 0:
            continue  # Header: ('Sentence', 'Frames path')
        sent_val, path_val = row[0], row[1]
        if not path_val:
            continue
        total_rows += 1

        resolved = resolve_frame_path(path_val, corpus_base_dir)
        path_str = str(resolved)
        if path_str in seen_paths:
            duplicate_paths += 1
        else:
            seen_paths.add(path_str)

        if not resolved.is_file():
            missing_files += 1
            continue

        raw_sent = str(sent_val).strip() if sent_val else ""
        clean_sent = apply_sentence_alias(clean_sentence(raw_sent))
        sentence_raw_names[clean_sent] = raw_sent

        # Extract group folder from resolved path:
        # e.g., Frames_Sentence_Level / <sentence_folder> / <group_id> / <filename>
        parent_group = resolved.parent.name

        key = (clean_sent, parent_group)
        if key not in grouped_paths:
            grouped_paths[key] = []
        grouped_paths[key].append(resolved)

    wb.close()

    # 3. Create naturally sorted FrameSequence objects and match glosses
    sequences: List[FrameSequence] = []
    unmatched_sentences: Set[str] = set()
    matched_sentences: Set[str] = set()

    seq_idx = 0
    for (s_clean, grp_id), paths in grouped_paths.items():
        # Natural numeric sort
        paths.sort(key=lambda p: natural_sort_key(p.name))

        if s_clean in gloss_map:
            tokens = gloss_map[s_clean]
            matched_sentences.add(s_clean)
        else:
            tokens = []
            unmatched_sentences.add(s_clean)

        seq_id = f"seq_{seq_idx:04d}_{grp_id}"
        seq_idx += 1

        sequences.append(
            FrameSequence(
                sequence_id=seq_id,
                sentence_raw=sentence_raw_names.get(s_clean, s_clean),
                sentence_clean=s_clean,
                group_id=grp_id,
                frame_paths=paths,
                gloss_tokens=tokens,
                total_frames=len(paths),
            )
        )

    stats = {
        "total_annotation_rows": total_rows,
        "resolved_image_files": len(seen_paths) - missing_files,
        "missing_files": missing_files,
        "duplicate_paths": duplicate_paths,
        "total_sequence_groups": len(sequences),
        "unique_frame_sentences": len(sentence_raw_names),
        "matched_sentences_count": len(matched_sentences),
        "unmatched_sentences_count": len(unmatched_sentences),
        "unmatched_sentences": sorted(list(unmatched_sentences)),
        "gloss_sentences_total": len(gloss_map),
        "applied_aliases": list(SENTENCE_ALIASES.items()),
        "applied_typo_corrections": list(GLOSS_TYPO_CORRECTIONS.items()),
    }

    return sequences, gloss_map, stats


# -------------------------------------------------------------------------
# Dataset Splitting (Sentence-Held-Out)
# -------------------------------------------------------------------------

def assign_sentence_held_out_splits(
    sequences: List[FrameSequence],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, int]:
    """
    Split dataset strictly at the sentence level to prevent identical
    sentence labels from appearing across different splits (leakage prevention).
    """
    unique_sentences = sorted(list({s.sentence_clean for s in sequences}))
    rng = np.random.RandomState(seed)
    shuffled_sentences = list(unique_sentences)
    rng.shuffle(shuffled_sentences)

    n_total = len(shuffled_sentences)
    n_train = int(round(train_ratio * n_total))
    n_val = int(round(val_ratio * n_total))

    train_set = set(shuffled_sentences[:n_train])
    val_set = set(shuffled_sentences[n_train : n_train + n_val])
    test_set = set(shuffled_sentences[n_train + n_val :])

    # Assign to sequences
    split_counts = {"train": 0, "val": 0, "test": 0}
    for seq in sequences:
        if seq.sentence_clean in train_set:
            seq.split = "train"
        elif seq.sentence_clean in val_set:
            seq.split = "val"
        else:
            seq.split = "test"
        split_counts[seq.split] += 1

    return split_counts


# -------------------------------------------------------------------------
# Feature Extraction Pipeline
# -------------------------------------------------------------------------

def process_corpus_features(
    sequences: List[FrameSequence],
    model_path: Path,
    limit_sequences: int = 0,
    progress_interval: int = 25,
) -> Tuple[List[Tuple[FrameSequence, np.ndarray]], Dict]:
    """
    Extract MediaPipe features for each frame sequence.
    Returns processed pairs of (sequence, feature_array) and processing metrics.
    """
    import mediapipe as mp

    if not model_path.is_file():
        raise FileNotFoundError(f"Landmarker model not found: {model_path}")

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
    )

    target_sequences = sequences[:limit_sequences] if limit_sequences > 0 else sequences
    processed_results: List[Tuple[FrameSequence, np.ndarray]] = []

    cache_dir = Path("backend/data/.cache_frame_features")
    if not cache_dir.parent.exists():
        cache_dir = Path("data/.cache_frame_features")
    cache_dir.mkdir(parents=True, exist_ok=True)

    unreadable_images = 0
    total_frames_processed = 0
    zero_hand_frame_count = 0
    start_time = time.time()

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        for idx, seq in enumerate(target_sequences):
            cache_file = cache_dir / f"{seq.sequence_id}.npz"
            if cache_file.exists():
                try:
                    cached = np.load(cache_file)
                    feature_arr = cached["features"]
                    v_frames = int(cached["valid_frames"])
                    z_hands = int(cached["zero_hand_frames"])
                    seq.valid_frames = v_frames
                    seq.zero_hand_frames = z_hands
                    total_frames_processed += v_frames
                    zero_hand_frame_count += z_hands
                    processed_results.append((seq, feature_arr))
                    continue
                except Exception:
                    pass  # corrupted cache, recompute

            seq_features = []
            zero_hands = 0
            valid_frames = 0

            for frame_path in seq.frame_paths:
                img = cv2.imread(str(frame_path))
                if img is None:
                    unreadable_images += 1
                    continue

                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                try:
                    res = detector.detect(mp_img)
                    feat = extract_frame_features(res)
                    if len(res.hand_landmarks) == 0:
                        zero_hands += 1
                    valid_frames += 1
                    seq_features.append(feat)
                except Exception as exc:
                    unreadable_images += 1
                    continue

            seq.valid_frames = valid_frames
            seq.zero_hand_frames = zero_hands
            zero_hand_frame_count += zero_hands
            total_frames_processed += valid_frames

            if seq_features:
                feature_arr = np.asarray(seq_features, dtype=np.float32)
            else:
                feature_arr = np.empty((0, 126), dtype=np.float32)

            try:
                np.savez_compressed(
                    cache_file,
                    features=feature_arr,
                    valid_frames=valid_frames,
                    zero_hand_frames=zero_hands,
                )
            except Exception:
                pass

            processed_results.append((seq, feature_arr))

            if (idx + 1) % progress_interval == 0 or (idx + 1) == len(target_sequences):
                elapsed = time.time() - start_time
                fps = total_frames_processed / max(elapsed, 0.001)
                print(
                    f"[{idx + 1}/{len(target_sequences)}] "
                    f"Processed {total_frames_processed} frames ({fps:.1f} fps). "
                    f"Current: {seq.sentence_clean} ({seq.group_id}) - {len(seq_features)} frames",
                    flush=True,
                )

    metrics = {
        "sequences_processed": len(processed_results),
        "total_frames_processed": total_frames_processed,
        "unreadable_images": unreadable_images,
        "zero_hand_frames": zero_hand_frame_count,
        "zero_hand_rate": zero_hand_frame_count / max(total_frames_processed, 1),
        "elapsed_seconds": time.time() - start_time,
    }

    return processed_results, metrics


# -------------------------------------------------------------------------
# Quality Checks & Validation
# -------------------------------------------------------------------------

def run_quality_checks(
    processed_results: List[Tuple[FrameSequence, np.ndarray]],
    vocabulary: List[str],
) -> Dict:
    """
    Perform rigorous sanity checks on features and sequence metadata:
    - Empty sequences
    - Short sequences (T < len(tokens))
    - Feature dimension matches 126
    - NaN or Inf values
    - Unknown tokens
    - Zero hand sequences
    - Leakage across splits
    """
    vocab_set = set(vocabulary)
    checks = {
        "empty_sequences": 0,
        "short_sequences": 0,  # len(features) < len(tokens)
        "ctc_risk_sequences": 0,  # len(features) < 2 * len(tokens)
        "nan_in_features": 0,
        "inf_in_features": 0,
        "invalid_dimension": 0,
        "zero_hand_only_sequences": 0,
        "unknown_vocab_tokens": 0,
        "split_leakage_detected": False,
        "train_samples": 0,
        "val_samples": 0,
        "test_samples": 0,
    }

    train_sents: Set[str] = set()
    val_sents: Set[str] = set()
    test_sents: Set[str] = set()

    for seq, feat in processed_results:
        # Check splits
        if seq.split == "train":
            checks["train_samples"] += 1
            train_sents.add(seq.sentence_clean)
        elif seq.split == "val":
            checks["val_samples"] += 1
            val_sents.add(seq.sentence_clean)
        elif seq.split == "test":
            checks["test_samples"] += 1
            test_sents.add(seq.sentence_clean)

        # Dimension check
        if feat.ndim != 2 or (feat.shape[0] > 0 and feat.shape[1] != 126):
            checks["invalid_dimension"] += 1

        # Empty check
        if len(feat) == 0:
            checks["empty_sequences"] += 1
            continue

        # NaN / Inf check
        if np.isnan(feat).any():
            checks["nan_in_features"] += 1
        if np.isinf(feat).any():
            checks["inf_in_features"] += 1

        # Token checks
        n_tokens = len(seq.gloss_tokens)
        if len(feat) < n_tokens:
            checks["short_sequences"] += 1
        if len(feat) < 2 * n_tokens:
            checks["ctc_risk_sequences"] += 1

        for tok in seq.gloss_tokens:
            if tok not in vocab_set:
                checks["unknown_vocab_tokens"] += 1

        # Hand detection check
        if seq.zero_hand_frames == len(feat):
            checks["zero_hand_only_sequences"] += 1

    # Check for split leakage
    leakage_train_val = train_sents.intersection(val_sents)
    leakage_train_test = train_sents.intersection(test_sents)
    leakage_val_test = val_sents.intersection(test_sents)

    if leakage_train_val or leakage_train_test or leakage_val_test:
        checks["split_leakage_detected"] = True

    return checks


# -------------------------------------------------------------------------
# Output Writing
# -------------------------------------------------------------------------

def save_frame_dataset(
    processed_results: List[Tuple[FrameSequence, np.ndarray]],
    vocabulary: List[str],
    output_npz: Path,
    output_vocab: Path,
    output_manifest: Path,
    output_report: Path,
    corpus_stats: Dict,
    proc_metrics: Dict,
    quality_checks: Dict,
):
    """
    Serialize dataset into:
    - versioned NPZ (compatible with CTCDataset in train.py)
    - versioned vocab JSON (0 = blank, 1..N = tokens)
    - versioned manifest CSV
    - versioned JSON preprocessing report
    """
    token_to_id = {tok: idx + 1 for idx, tok in enumerate(vocabulary)}

    # Filter usable sequences (must have valid features and tokens)
    valid_records = []
    for seq, feat in processed_results:
        if len(feat) >= max(len(seq.gloss_tokens), 1):
            valid_records.append((seq, feat))

    if not valid_records:
        raise ValueError("No valid sequences to save.")

    n_samples = len(valid_records)
    lengths = [len(feat) for _, feat in valid_records]
    max_length = max(lengths)

    features = np.zeros((n_samples, max_length, 126), dtype=np.float32)
    for i, (_, feat) in enumerate(valid_records):
        features[i, :len(feat)] = feat

    targets_list = []
    target_lengths = []
    splits = []
    signers = []
    sentences = []

    manifest_rows = []

    for idx, (seq, feat) in enumerate(valid_records):
        target_ids = [token_to_id[t] for t in seq.gloss_tokens if t in token_to_id]
        targets_list.extend(target_ids)
        target_lengths.append(len(target_ids))
        splits.append(seq.split)
        signers.append(seq.group_id)
        sentences.append(seq.sentence_clean)

        manifest_rows.append({
            "sequence_id": seq.sequence_id,
            "sentence_raw": seq.sentence_raw,
            "sentence_clean": seq.sentence_clean,
            "group_id": seq.group_id,
            "frames_total": seq.total_frames,
            "frames_valid": seq.valid_frames,
            "zero_hand_frames": seq.zero_hand_frames,
            "target_gloss": " ".join(seq.gloss_tokens),
            "target_length": len(target_ids),
            "split": seq.split,
            "sample_first_frame": str(seq.frame_paths[0]) if seq.frame_paths else "",
        })

    # 1. Save NPZ
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        features=features,
        input_lengths=np.asarray(lengths, dtype=np.int64),
        targets=np.asarray(targets_list, dtype=np.int64),
        target_lengths=np.asarray(target_lengths, dtype=np.int64),
        splits=np.asarray(splits, dtype="<U5"),
        signers=np.asarray(signers),
        sentences=np.asarray(sentences),
    )

    # 2. Save Vocab JSON
    output_vocab.parent.mkdir(parents=True, exist_ok=True)
    output_vocab.write_text(json.dumps(vocabulary, indent=2))

    # 3. Save Manifest CSV
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    df_manifest = pd.DataFrame(manifest_rows)
    df_manifest.to_csv(output_manifest, index=False)

    # 4. Save Preprocessing Report JSON
    output_report.parent.mkdir(parents=True, exist_ok=True)
    full_report = {
        "dataset_name": "ISL-CSLRT Frame-Based Dataset",
        "output_npz": str(output_npz),
        "output_vocab": str(output_vocab),
        "output_manifest": str(output_manifest),
        "npz_shape": list(features.shape),
        "vocabulary_size": len(vocabulary),
        "corpus_stats": corpus_stats,
        "processing_metrics": proc_metrics,
        "quality_checks": quality_checks,
        "split_summary": {
            "train": int(np.sum(np.asarray(splits) == "train")),
            "val": int(np.sum(np.asarray(splits) == "val")),
            "test": int(np.sum(np.asarray(splits) == "test")),
        },
    }
    output_report.write_text(json.dumps(full_report, indent=2))

    print(f"\nSuccessfully saved frame dataset:")
    print(f"  Features NPZ: {output_npz} (shape: {features.shape})")
    print(f"  Vocab JSON:   {output_vocab} (tokens: {len(vocabulary)})")
    print(f"  Manifest CSV: {output_manifest} (rows: {len(manifest_rows)})")
    print(f"  Report JSON:  {output_report}")


# -------------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Prepare frame-based ISL dataset.")
    parser.add_argument(
        "--corpus-dir",
        default="backend/data/ISL_CSLRT_Corpus",
        help="Path to ISL_CSLRT_Corpus directory",
    )
    parser.add_argument(
        "--frame-xlsx",
        default="backend/data/ISL_CSLRT_Corpus/corpus_csv_files/ISL_CSLRT_Corpus_frame_details.xlsx",
        help="Path to frame details Excel workbook",
    )
    parser.add_argument(
        "--gloss-csv",
        default="backend/data/ISL_CSLRT_Corpus/corpus_csv_files/ISL Corpus sign glosses.csv",
        help="Path to gloss CSV",
    )
    parser.add_argument(
        "--model",
        default="backend/models/hand_landmarker.task",
        help="Path to MediaPipe HandLandmarker task model",
    )
    parser.add_argument(
        "--output-npz",
        default="backend/data/frame_sequences_v1.npz",
        help="Output NPZ sequence file",
    )
    parser.add_argument(
        "--output-vocab",
        default="backend/data/frame_vocab_v1.json",
        help="Output vocabulary JSON file",
    )
    parser.add_argument(
        "--output-manifest",
        default="backend/data/frame_manifest_v1.csv",
        help="Output manifest CSV file",
    )
    parser.add_argument(
        "--output-report",
        default="backend/data/frame_preprocessing_report_v1.json",
        help="Output quality and diagnostics report JSON",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of sequences processed (0 = all)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic sentence split",
    )
    args = parser.parse_args()

    corpus_dir = resolve_project_path(args.corpus_dir)
    xlsx_path = resolve_project_path(args.frame_xlsx)
    gloss_csv_path = resolve_project_path(args.gloss_csv)
    model_path = resolve_project_path(args.model)

    print("=== ISL Frame-Based Data Preparation Pipeline ===")
    print(f"Corpus Dir:     {corpus_dir}")
    print(f"Annotation Xlsx:{xlsx_path}")
    print(f"Gloss CSV:      {gloss_csv_path}")
    print(f"Model Task:     {model_path}")
    print(f"Target NPZ:     {args.output_npz}")
    print(f"Target Vocab:   {args.output_vocab}")
    print("=================================================")

    # 1. Load and match annotations
    sequences, gloss_map, corpus_stats = load_and_group_annotations(
        xlsx_path, gloss_csv_path, corpus_dir
    )
    print(f"Loaded {len(sequences)} sequence groups across {corpus_stats['unique_frame_sentences']} sentences.")
    print(f"Matched sentences: {corpus_stats['matched_sentences_count']} / {corpus_stats['unique_frame_sentences']}")

    # 2. Build vocabulary
    all_tokens = set()
    for seq in sequences:
        all_tokens.update(seq.gloss_tokens)
    vocabulary = sorted(list(all_tokens))
    print(f"Extracted vocabulary: {len(vocabulary)} unique tokens.")

    # 3. Deterministic split
    split_counts = assign_sentence_held_out_splits(sequences, seed=args.seed)
    print(f"Split counts: train={split_counts['train']}, val={split_counts['val']}, test={split_counts['test']}")

    # 4. Extract features
    print(f"Extracting landmarks (limit={args.limit})...")
    processed_results, proc_metrics = process_corpus_features(
        sequences, model_path, limit_sequences=args.limit
    )

    # 5. Quality checks
    quality_checks = run_quality_checks(processed_results, vocabulary)
    print("Quality check summary:", json.dumps(quality_checks, indent=2))

    # 6. Save versioned artifacts
    save_frame_dataset(
        processed_results,
        vocabulary,
        Path(args.output_npz),
        Path(args.output_vocab),
        Path(args.output_manifest),
        Path(args.output_report),
        corpus_stats,
        proc_metrics,
        quality_checks,
    )


if __name__ == "__main__":
    main()
