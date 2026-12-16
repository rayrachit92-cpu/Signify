"""
prepare_alphabet_data.py
========================
Preprocesses the static ISL Alphabet dataset (`datasets/extracted/isl_alphabet`)
into canonical 126-d hand landmark vectors via `app.cv_pipeline.MediaPipeExtractor`.

Outputs under `datasets/processed/alphabet/`:
- alphabet_v1.npz (features, labels, splits, feature_config)
- alphabet_vocab_v1.json (sorted ['A', ..., 'Z'])
- alphabet_manifest_v1.csv
- alphabet_report_v1.json
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .cv_pipeline import MediaPipeExtractor, get_feature_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def prepare_alphabet_dataset(
    raw_dir: Path = PROJECT_ROOT / "datasets" / "extracted" / "isl_alphabet",
    hand_model_path: Path = PROJECT_ROOT / "backend" / "models" / "hand_landmarker.task",
    out_dir: Path = PROJECT_ROOT / "datasets" / "processed" / "alphabet",
    config_name: str = "hand_126_scaled_v2",
    max_per_class: int = 0,
    seed: int = 42,
) -> Dict:
    t0 = time.time()
    cfg = get_feature_config(config_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not raw_dir.exists():
        raise FileNotFoundError(f"Alphabet dataset directory not found: {raw_dir}")

    # Discover classes
    class_dirs = sorted(
        d for d in raw_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".") and d.name != "__MACOSX"
    )
    if not class_dirs:
        # Handle nested root folder if extracted with wrapper folder
        sub_dirs = [d for d in raw_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
        if len(sub_dirs) == 1:
            class_dirs = sorted(d for d in sub_dirs[0].iterdir() if d.is_dir() and not d.name.startswith("."))

    vocab = sorted({d.name.strip().upper() for d in class_dirs})
    label_to_id = {lbl: i for i, lbl in enumerate(vocab)}

    features_list: List[np.ndarray] = []
    labels_list: List[int] = []
    manifest_rows: List[Dict] = []

    corrupted = 0
    zero_hands = 0
    total_scanned = 0

    with MediaPipeExtractor(
        hand_model_path=hand_model_path,
        config_name=config_name,
        min_hand_detection_confidence=0.25,
    ) as extractor:
        for cdir in class_dirs:
            lbl = cdir.name.strip().upper()
            cid = label_to_id[lbl]
            imgs = sorted(
                p for p in cdir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")
            )
            if max_per_class > 0:
                imgs = imgs[:max_per_class]

            for img_p in imgs:
                total_scanned += 1
                vec, h_cnt = extractor.extract_image_file(img_p, pad_small_fallback=True)
                if vec is None:
                    corrupted += 1
                    continue
                if h_cnt == 0:
                    zero_hands += 1
                    continue
                if not np.isfinite(vec).all():
                    continue

                features_list.append(vec)
                labels_list.append(cid)
                manifest_rows.append({
                    "sample_id": f"alpha_{len(manifest_rows):05d}",
                    "label": lbl,
                    "label_id": cid,
                    "hands_detected": h_cnt,
                    "image_path": str(img_p.relative_to(PROJECT_ROOT)),
                })

            if total_scanned % 1500 < len(imgs) or lbl == vocab[-1]:
                print(f"  [Alphabet] {lbl}: valid={len(features_list)} / scanned={total_scanned} (no_hand={zero_hands})", flush=True)

    if not features_list:
        raise RuntimeError("No valid alphabet hand-landmark samples extracted.")

    features = np.vstack(features_list).astype(np.float32)
    labels = np.asarray(labels_list, dtype=np.int64)

    # Stratified deterministic 70 / 15 / 15 split
    rng = np.random.RandomState(seed)
    splits = np.empty(len(labels), dtype="<U5")
    for cid in range(len(vocab)):
        idxs = np.flatnonzero(labels == cid)
        rng.shuffle(idxs)
        n = len(idxs)
        n_tr = max(1, int(round(0.70 * n)))
        n_val = max(1, int(round(0.15 * n))) if n >= 3 else 0
        splits[idxs[:n_tr]] = "train"
        if n_val > 0:
            splits[idxs[n_tr : n_tr + n_val]] = "val"
        splits[idxs[n_tr + n_val :]] = "test"

    for i, s in enumerate(splits):
        manifest_rows[i]["split"] = str(s)

    npz_path = out_dir / "alphabet_v1.npz"
    vocab_path = out_dir / "alphabet_vocab_v1.json"
    manifest_path = out_dir / "alphabet_manifest_v1.csv"
    report_path = out_dir / "alphabet_report_v1.json"

    np.savez_compressed(
        npz_path,
        features=features,
        labels=labels,
        splits=splits,
        feature_config=np.asarray([json.dumps(cfg.to_dict())]),
    )
    vocab_path.write_text(json.dumps(vocab, indent=2), encoding="utf-8")
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

    counts = Counter(manifest_rows[i]["label"] for i in range(len(manifest_rows)))
    report = {
        "dataset": "ISL Alphabet (ayesha-hannure/Indian-Sign-Language-dataset)",
        "feature_config": cfg.to_dict(),
        "total_images_scanned": total_scanned,
        "corrupted_images": corrupted,
        "dropped_zero_hand_images": zero_hands,
        "usable_samples": int(len(features)),
        "vocab_size": len(vocab),
        "split_counts": {s: int(np.sum(splits == s)) for s in ("train", "val", "test")},
        "class_counts": dict(sorted(counts.items())),
        "elapsed_sec": round(time.time() - t0, 2),
        "outputs": {
            "npz": str(npz_path),
            "vocab": str(vocab_path),
            "manifest": str(manifest_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"✔ Alphabet preprocessing complete: {features.shape}, {len(vocab)} classes -> {npz_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Preprocess ISL Alphabet dataset")
    parser.add_argument("--raw-dir", default=str(PROJECT_ROOT / "datasets" / "extracted" / "isl_alphabet"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "datasets" / "processed" / "alphabet"))
    parser.add_argument("--config", default="hand_126_scaled_v2")
    parser.add_argument("--max-per-class", type=int, default=0)
    args = parser.parse_args()

    prepare_alphabet_dataset(
        raw_dir=Path(args.raw_dir),
        out_dir=Path(args.out_dir),
        config_name=args.config,
        max_per_class=args.max_per_class,
    )


if __name__ == "__main__":
    main()
