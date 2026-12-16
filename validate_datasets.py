"""
validate_datasets.py
====================
Runs integrity, schema, and split-leakage checks across both raw datasets
and preprocessed NPZ artifacts without mutating existing baseline files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

from dataset_manager import PROJECT_ROOT, PROCESSED_DIR, REPORTS_DIR, DatasetManager


def validate_npz_dataset(npz_path: Path, vocab_path: Path, expected_dim: int = 126, is_ctc: bool = True) -> Dict[str, Any]:
    if not npz_path.exists() or not vocab_path.exists():
        return {"exists": False, "path": str(npz_path), "valid": False, "error": "Missing file(s)"}

    data = np.load(npz_path)
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    features = data["features"]
    splits = data["splits"].astype(str)

    nan_count = int(np.isnan(features).sum())
    inf_count = int(np.isinf(features).sum())
    dim_ok = features.shape[-1] == expected_dim

    errors = []
    if nan_count > 0:
        errors.append(f"{nan_count} NaN values")
    if inf_count > 0:
        errors.append(f"{inf_count} Inf values")
    if not dim_ok:
        errors.append(f"Expected dim {expected_dim}, got {features.shape[-1]}")

    extra: Dict[str, Any] = {}
    if is_ctc:
        in_lens = data["input_lengths"]
        t_lens = data["target_lengths"]
        targets = data["targets"]
        if int(t_lens.sum()) != len(targets):
            errors.append("target_lengths sum != len(targets)")
        if np.any(targets < 1) or np.any(targets > len(vocab)):
            errors.append("targets out of [1..len(vocab)] range")
        if "sentences" in data:
            sents = data["sentences"].astype(str)
            split_sents = {s: set(sents[splits == s]) for s in ("train", "val", "test") if np.any(splits == s)}
            overlap = (
                (split_sents.get("train", set()) & split_sents.get("val", set()))
                | (split_sents.get("train", set()) & split_sents.get("test", set()))
                | (split_sents.get("val", set()) & split_sents.get("test", set()))
            )
            extra["sentence_overlap_count"] = len(overlap)
            if overlap:
                errors.append(f"Split leakage detected on {len(overlap)} sentences")
        extra["avg_seq_len"] = round(float(in_lens.mean()), 2)
    else:
        labels = data["labels"]
        if np.any(labels < 0) or np.any(labels >= len(vocab)):
            errors.append("labels out of [0..len(vocab)-1] range")

    return {
        "exists": True,
        "path": str(npz_path),
        "shape": list(features.shape),
        "vocab_size": len(vocab),
        "split_counts": {s: int(np.sum(splits == s)) for s in ("train", "val", "test")},
        "nan_count": nan_count,
        "inf_count": inf_count,
        "valid": len(errors) == 0,
        "errors": errors,
        **extra,
    }


def validate_all() -> Dict[str, Any]:
    mgr = DatasetManager()
    manifest = mgr.build_manifest()

    processed_checks = {
        "frame_sequences_v1": validate_npz_dataset(
            PROJECT_ROOT / "backend" / "data" / "frame_sequences_v1.npz",
            PROJECT_ROOT / "backend" / "data" / "frame_vocab_v1.json",
            expected_dim=126,
            is_ctc=True,
        ),
        "isolated_signs_v1": validate_npz_dataset(
            PROJECT_ROOT / "backend" / "data" / "isolated_signs_v1.npz",
            PROJECT_ROOT / "backend" / "data" / "isolated_vocab_v1.json",
            expected_dim=126,
            is_ctc=False,
        ),
        "alphabet_v1": validate_npz_dataset(
            PROCESSED_DIR / "alphabet" / "alphabet_v1.npz",
            PROCESSED_DIR / "alphabet" / "alphabet_vocab_v1.json",
            expected_dim=126,
            is_ctc=False,
        ),
        "fingerspelling_v1": validate_npz_dataset(
            PROCESSED_DIR / "fingerspelling" / "fingerspelling_v1.npz",
            PROCESSED_DIR / "fingerspelling" / "fingerspelling_vocab_v1.json",
            expected_dim=126,
            is_ctc=True,
        ),
    }

    report = {
        "manifest_entries": len(manifest),
        "processed_checks": processed_checks,
    }
    out = REPORTS_DIR / "dataset_validation_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    report = validate_all()
    print("=" * 65)
    print("  SIGNIFY Processed Dataset Validation")
    print("=" * 65)
    for name, info in report["processed_checks"].items():
        if not info.get("exists"):
            print(f"  - {name:22s}: NOT GENERATED YET")
        else:
            status = "PASS" if info["valid"] else f"FAIL ({info['errors']})"
            print(f"  - {name:22s}: {status} | shape={info['shape']} | vocab={info['vocab_size']} | splits={info['split_counts']}")


if __name__ == "__main__":
    main()
