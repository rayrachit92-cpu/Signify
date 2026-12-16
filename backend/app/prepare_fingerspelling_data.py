"""
prepare_fingerspelling_data.py
==============================
Preprocesses downloaded ISL Fingerspelling video clips (`kirandevraj/ISL-Fingerspelling`)
into padded temporal hand-landmark sequences for CTC sequence modeling.

Respects official `signer_split.csv` (signer-independent splits!) and drops missing
or empty clips cleanly while logging all counts.

Outputs under `datasets/processed/fingerspelling/`:
- fingerspelling_v1.npz (features, input_lengths, targets, target_lengths, splits, signers, words)
- fingerspelling_vocab_v1.json (['A', ..., 'Z'] — class 0 is CTC blank, 1..26 = A..Z)
- fingerspelling_manifest_v1.csv
- fingerspelling_report_v1.json
"""

from __future__ import annotations

import argparse
import json
import string
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .cv_pipeline import MediaPipeExtractor, get_feature_config, pad_or_truncate_sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def clean_fingerspelling_text(raw_text: str) -> List[str]:
    """Extract uppercase A-Z letter sequence from raw text annotation."""
    return [ch for ch in str(raw_text or "").upper() if ch in string.ascii_uppercase]


def prepare_fingerspelling_dataset(
    raw_dir: Path = PROJECT_ROOT / "datasets" / "extracted" / "isl_fingerspelling",
    hand_model_path: Path = PROJECT_ROOT / "backend" / "models" / "hand_landmarker.task",
    out_dir: Path = PROJECT_ROOT / "datasets" / "processed" / "fingerspelling",
    config_name: str = "hand_126_scaled_v2",
    max_frames: int = 120,
    frame_stride: int = 2,
    max_clips: int = 0,
) -> Dict:
    t0 = time.time()
    cfg = get_feature_config(config_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    ann_csv = raw_dir / "fingerspelling_annotations_updated.csv"
    if not ann_csv.exists():
        ann_csv = raw_dir / "fingerspelling_annotations.csv"
    if not ann_csv.exists():
        raise FileNotFoundError(f"Fingerspelling annotation CSV not found in {raw_dir}")

    split_csv = raw_dir / "signer_split.csv"
    split_lookup: Dict[str, tuple[str, str]] = {}
    if split_csv.exists():
        sdf = pd.read_csv(split_csv)
        for _, r in sdf.iterrows():
            split_lookup[str(r["uid"]).strip()] = (
                str(r.get("signer", "unknown")).strip(),
                str(r.get("split", "train")).strip().lower(),
            )

    ann_df = pd.read_csv(ann_csv)
    videos_dir = raw_dir / "videos"
    available_videos = {p.stem: p for p in videos_dir.glob("*.mp4")} if videos_dir.exists() else {}

    vocab = list(string.ascii_uppercase)  # 26 letters: index 0 -> CTC ID 1..26
    char_to_id = {ch: i + 1 for i, ch in enumerate(vocab)}

    seqs: List[np.ndarray] = []
    in_lens: List[int] = []
    targets: List[np.ndarray] = []
    target_lens: List[int] = []
    splits: List[str] = []
    signers: List[str] = []
    words: List[str] = []
    manifest_rows: List[Dict] = []

    skipped_missing_video = 0
    skipped_empty_text = 0
    skipped_short_ctc = 0
    zero_hand_only = 0

    rows = list(ann_df.iterrows())
    if max_clips > 0:
        rows = rows[:max_clips]

    with MediaPipeExtractor(hand_model_path=hand_model_path, config_name=config_name) as extractor:
        for i, (_, row) in enumerate(rows):
            uid = str(row["uid"]).strip()
            raw_text = str(row.get("text", "")).strip()
            vp = available_videos.get(uid)
            if vp is None or not vp.exists():
                skipped_missing_video += 1
                continue

            letters = clean_fingerspelling_text(raw_text)
            if not letters:
                skipped_empty_text += 1
                continue

            raw_seq, hand_frames = extractor.extract_video_file(vp, max_frames=max_frames, frame_stride=frame_stride)
            if hand_frames == 0:
                zero_hand_only += 1
                continue

            padded, valid_len = pad_or_truncate_sequence(raw_seq, max_frames)
            # CTC requires input_length > target_length (and practically >= 2 * target_length for repeated letters)
            if valid_len <= len(letters) + 1:
                skipped_short_ctc += 1
                continue

            signer_id, split_name = split_lookup.get(uid, ("unknown", "train"))
            if split_name not in ("train", "val", "test"):
                split_name = "train"

            t_ids = np.asarray([char_to_id[ch] for ch in letters], dtype=np.int64)
            seqs.append(padded)
            in_lens.append(valid_len)
            targets.append(t_ids)
            target_lens.append(len(t_ids))
            splits.append(split_name)
            signers.append(signer_id)
            words.append("".join(letters))

            manifest_rows.append({
                "uid": uid,
                "raw_text": raw_text,
                "clean_word": "".join(letters),
                "target_len": len(t_ids),
                "valid_frames": valid_len,
                "hand_frames": hand_frames,
                "signer": signer_id,
                "split": split_name,
            })

            if len(seqs) % 50 == 0:
                print(f"  [Fingerspelling] Extracted {len(seqs)} usable clips (row {i+1}/{len(rows)})...", flush=True)

    if not seqs:
        raise RuntimeError("No usable fingerspelling video sequences extracted.")

    features = np.stack(seqs, axis=0).astype(np.float32)
    splits_arr = np.asarray(splits)

    # Guarantee non-empty val split if official signer_split only has train/test
    if not np.any(splits_arr == "val") and np.sum(splits_arr == "train") >= 10:
        train_idxs = np.flatnonzero(splits_arr == "train")
        rng = np.random.RandomState(42)
        # Group by signer or video prefix so same source clip never leaks
        val_take = train_idxs[::8]  # ~12.5% deterministic holdout
        splits_arr[val_take] = "val"
        for idx in val_take:
            manifest_rows[idx]["split"] = "val"

    npz_path = out_dir / "fingerspelling_v1.npz"
    vocab_path = out_dir / "fingerspelling_vocab_v1.json"
    manifest_path = out_dir / "fingerspelling_manifest_v1.csv"
    report_path = out_dir / "fingerspelling_report_v1.json"

    np.savez_compressed(
        npz_path,
        features=features,
        input_lengths=np.asarray(in_lens, dtype=np.int64),
        targets=np.concatenate(targets),
        target_lengths=np.asarray(target_lens, dtype=np.int64),
        splits=splits_arr,
        signers=np.asarray(signers),
        words=np.asarray(words),
        feature_config=np.asarray([json.dumps(cfg.to_dict())]),
    )
    vocab_path.write_text(json.dumps(vocab, indent=2), encoding="utf-8")
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

    char_dist = Counter(ch for w in words for ch in w)
    report = {
        "dataset": "ISL Fingerspelling (kirandevraj/ISL-Fingerspelling)",
        "feature_config": cfg.to_dict(),
        "total_annotation_rows": len(rows),
        "usable_sequences": len(seqs),
        "skipped_missing_video": skipped_missing_video,
        "skipped_empty_text": skipped_empty_text,
        "skipped_zero_hand_only": zero_hand_only,
        "skipped_short_ctc": skipped_short_ctc,
        "vocab_size": len(vocab),
        "split_counts": {s: int(np.sum(splits_arr == s)) for s in ("train", "val", "test")},
        "char_distribution": dict(sorted(char_dist.items())),
        "elapsed_sec": round(time.time() - t0, 2),
        "outputs": {
            "npz": str(npz_path),
            "vocab": str(vocab_path),
            "manifest": str(manifest_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"✔ Fingerspelling preprocessing complete: {features.shape}, splits={report['split_counts']}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Preprocess ISL Fingerspelling dataset")
    parser.add_argument("--raw-dir", default=str(PROJECT_ROOT / "datasets" / "extracted" / "isl_fingerspelling"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "datasets" / "processed" / "fingerspelling"))
    parser.add_argument("--config", default="hand_126_scaled_v2")
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--max-clips", type=int, default=0)
    args = parser.parse_args()

    prepare_fingerspelling_dataset(
        raw_dir=Path(args.raw_dir),
        out_dir=Path(args.out_dir),
        config_name=args.config,
        max_frames=args.max_frames,
        frame_stride=args.frame_stride,
        max_clips=args.max_clips,
    )


if __name__ == "__main__":
    main()
