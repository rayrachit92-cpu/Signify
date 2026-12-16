"""
prepare_isolated_data.py
========================
Data preparation pipeline for Isolated Indian Sign Language (ISLR) signs.

Processes isolated word images from ISL-CSLRT (Frames_Word_Level/) and
associated word annotation workbook (ISL_CSLRT_Corpus_word_details.xlsx).

Outputs:
- backend/data/isolated_signs_v1.npz
- backend/data/isolated_vocab_v1.json
- backend/data/isolated_manifest_v1.csv
- backend/data/isolated_preprocessing_report_v1.json
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import openpyxl
import pandas as pd

# Canonical Handedness slot assignment:
# Left hand: 0..62 (21 XYZ relative to wrist)
# Right hand: 63..125 (21 XYZ relative to wrist)


def clean_word_label(raw_word: str) -> str:
    """Normalize word label into standard uppercase gloss."""
    if not raw_word:
        return ""
    w = str(raw_word).strip().upper()
    # Strip boundary quotes or punctuation
    w = w.strip("'\".,;:?!")
    # Standardize multi-label folder names
    aliases = {
        "HELLO_HI": "HELLO",
        "COLLEGE_SCHOOL": "COLLEGE",
        "OLD_AGE": "AGE",
        "I_ME_MINE_MY": "I",
        "HE_SHE": "HE",
        "SOME ONE": "SOMEONE",
        "A LOT": "A_LOT",
    }
    return aliases.get(w, w)


def extract_landmarks_from_image(detector, image_path: Path) -> Tuple[np.ndarray, bool, List[str]]:
    """
    Extract 126 relative landmarks with canonical handedness:
    Slot 0 (0..62): Left Hand
    Slot 1 (63..125): Right Hand
    """
    import mediapipe as mp

    output = np.zeros(126, dtype=np.float32)
    img = cv2.imread(str(image_path))
    if img is None:
        return output, False, []

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = detector.detect(mp_img)

    if not res or not res.hand_landmarks:
        return output, False, []

    left_hand = None
    right_hand = None
    unassigned = []
    detected_hands = []

    for idx, hand in enumerate(res.hand_landmarks):
        label = None
        if hasattr(res, "handedness") and idx < len(res.handedness):
            cats = res.handedness[idx]
            if cats:
                label = cats[0].category_name

        detected_hands.append(label or f"Hand_{idx}")
        if label == "Left" and left_hand is None:
            left_hand = hand
        elif label == "Right" and right_hand is None:
            right_hand = hand
        else:
            unassigned.append(hand)

    if left_hand is None and unassigned:
        left_hand = unassigned.pop(0)
    if right_hand is None and unassigned:
        right_hand = unassigned.pop(0)

    # Fill Left Hand (0..62)
    if left_hand:
        wrist = left_hand[0]
        offset = 0
        for pt in left_hand:
            output[offset] = pt.x - wrist.x
            output[offset + 1] = pt.y - wrist.y
            output[offset + 2] = pt.z - wrist.z
            offset += 3

    # Fill Right Hand (63..125)
    if right_hand:
        wrist = right_hand[0]
        offset = 63
        for pt in right_hand:
            output[offset] = pt.x - wrist.x
            output[offset + 1] = pt.y - wrist.y
            output[offset + 2] = pt.z - wrist.z
            offset += 3

    return output, True, detected_hands


def prepare_isolated_dataset(
    corpus_dir: Path,
    word_xlsx_path: Path,
    model_path: Path,
    output_npz: Path,
    output_vocab: Path,
    output_manifest: Path,
    output_report: Path,
    min_samples_per_class: int = 3,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
):
    """
    Main extraction and dataset builder for isolated signs.
    """
    import mediapipe as mp

    wb = openpyxl.load_workbook(word_xlsx_path, read_only=True)
    sheet = wb["export_dataframe"]

    # 1. Collect valid image paths and raw labels
    raw_records = []
    for i, (word, p_str) in enumerate(sheet.iter_rows(values_only=True)):
        if i == 0 or not p_str or not word:
            continue
        clean_p = str(p_str).strip().replace("\\", "/")
        parts = [p.strip() for p in clean_p.split("/") if p.strip()]
        if parts and parts[0] == "ISL_CSLRT_Corpus":
            parts = parts[1:]
        resolved = corpus_dir.joinpath(*parts)
        if resolved.is_file():
            cleaned_label = clean_word_label(str(word))
            raw_records.append((cleaned_label, resolved, str(word).strip()))
    wb.close()

    print(f"Loaded {len(raw_records)} valid image entries from workbook.")

    # 2. Filter classes with at least min_samples_per_class
    from collections import Counter
    class_counts = Counter(label for label, _, _ in raw_records)
    usable_classes = {c for c, count in class_counts.items() if count >= min_samples_per_class}
    usable_records = [r for r in raw_records if r[0] in usable_classes]

    vocabulary = sorted(list(usable_classes))
    label_to_id = {c: idx for idx, c in enumerate(vocabulary)}

    print(f"Filtered to {len(vocabulary)} classes with >= {min_samples_per_class} samples.")
    print(f"Total usable isolated samples: {len(usable_records)}")

    # 3. MediaPipe Landmark Extraction
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
    )

    features_list = []
    labels_list = []
    manifest_rows = []
    zero_hand_count = 0

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        for idx, (label, img_path, orig_word) in enumerate(usable_records):
            feat, hands_found, detected = extract_landmarks_from_image(detector, img_path)
            if not hands_found:
                zero_hand_count += 1

            features_list.append(feat)
            labels_list.append(label_to_id[label])

            manifest_rows.append({
                "sample_id": f"iso_{idx:04d}",
                "label": label,
                "label_id": label_to_id[label],
                "original_word": orig_word,
                "image_path": str(img_path),
                "hands_detected": len(detected),
                "detected_types": " ".join(detected),
            })

            if (idx + 1) % 100 == 0 or (idx + 1) == len(usable_records):
                print(f"[{idx + 1}/{len(usable_records)}] Extracted landmarks. Hands found: {idx + 1 - zero_hand_count}")

    # 4. Stratified Split (train / val / test)
    rng = np.random.RandomState(seed)
    features_arr = np.asarray(features_list, dtype=np.float32)
    labels_arr = np.asarray(labels_list, dtype=np.int64)
    splits = np.empty(len(labels_arr), dtype="<U5")

    for c_id in range(len(vocabulary)):
        c_indices = np.flatnonzero(labels_arr == c_id)
        rng.shuffle(c_indices)
        n_c = len(c_indices)

        n_train = max(1, int(round(train_ratio * n_c)))
        n_val = max(1, int(round(val_ratio * n_c))) if n_c >= 3 else 0
        n_test = n_c - n_train - n_val
        if n_test < 0:
            n_test = 0
            n_train = n_c - n_val

        splits[c_indices[:n_train]] = "train"
        if n_val > 0:
            splits[c_indices[n_train : n_train + n_val]] = "val"
        if n_test > 0:
            splits[c_indices[n_train + n_val :]] = "test"
        else:
            # If tiny class, keep in train or duplicate for test
            splits[c_indices[n_train:]] = "test"

    for i in range(len(manifest_rows)):
        manifest_rows[i]["split"] = splits[i]

    # 5. Save Versioned Artifacts
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        features=features_arr,
        labels=labels_arr,
        splits=splits,
    )

    output_vocab.parent.mkdir(parents=True, exist_ok=True)
    output_vocab.write_text(json.dumps(vocabulary, indent=2))

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifest_rows).to_csv(output_manifest, index=False)

    report = {
        "total_samples": len(features_arr),
        "feature_dim": 126,
        "vocabulary_size": len(vocabulary),
        "zero_hand_samples": zero_hand_count,
        "split_counts": {
            "train": int(np.sum(splits == "train")),
            "val": int(np.sum(splits == "val")),
            "test": int(np.sum(splits == "test")),
        },
        "class_counts": {c: int(class_counts[c]) for c in vocabulary},
    }
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(json.dumps(report, indent=2))

    print(f"\n✔ Successfully created Isolated Sign Dataset:")
    print(f"  Features NPZ: {output_npz} (shape: {features_arr.shape})")
    print(f"  Vocab JSON:   {output_vocab} ({len(vocabulary)} classes)")
    print(f"  Manifest CSV: {output_manifest} ({len(manifest_rows)} rows)")
    print(f"  Splits: Train={report['split_counts']['train']}, Val={report['split_counts']['val']}, Test={report['split_counts']['test']}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Prepare isolated sign dataset.")
    parser.add_argument("--corpus-dir", default="backend/data/ISL_CSLRT_Corpus")
    parser.add_argument("--word-xlsx", default="backend/data/ISL_CSLRT_Corpus/corpus_csv_files/ISL_CSLRT_Corpus_word_details.xlsx")
    parser.add_argument("--model", default="backend/models/hand_landmarker.task")
    parser.add_argument("--output-npz", default="backend/data/isolated_signs_v1.npz")
    parser.add_argument("--output-vocab", default="backend/data/isolated_vocab_v1.json")
    parser.add_argument("--output-manifest", default="backend/data/isolated_manifest_v1.csv")
    parser.add_argument("--output-report", default="backend/data/isolated_preprocessing_report_v1.json")
    parser.add_argument("--min-samples", type=int, default=3)
    args = parser.parse_args()

    prepare_isolated_dataset(
        Path(args.corpus_dir),
        Path(args.word_xlsx),
        Path(args.model),
        Path(args.output_npz),
        Path(args.output_vocab),
        Path(args.output_manifest),
        Path(args.output_report),
        min_samples_per_class=args.min_samples,
    )


if __name__ == "__main__":
    main()
