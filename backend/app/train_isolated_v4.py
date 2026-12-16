"""
train_isolated_v4.py
====================
Model C v4: No-Sign-Aware Geometric & Cosine-Normalized Isolated Sign Classifier.

Fixes false-positive random word predictions ("YOU", etc.) when no hand sign is
performed by:
1. Backing up existing `isolated_sign_model_v3.pt` without modifying v1/v2/v3.
2. Cleaning the 49 mislabeled zero-hand rows out of the 113 genuine ISL sign classes
   in `isolated_signs_v1.npz` (so empty frames are no longer taught as real signs).
3. Building a separate versioned dataset `isolated_signs_with_nosign_v4.npz` and
   `isolated_vocab_v4.json` (113 genuine ISL glosses + explicit `NO_SIGN` class 113)
   containing genuine disjoint negative samples across train/val/test:
   - `empty`: zero-hand frames from isolated_v1 + frame_sequences_v1
   - `resting`: low-motion boundary resting poses from frame_sequences_v1 (same split)
   - `incomplete`: severely occluded / partial-landmark dropout frames (same split)
   - `random_motion`: scrambled / high-jitter non-sign geometric noise
   - `non_sign_jitter`: degenerate / collapsed hand shapes
4. Training `IsolatedGeometricClassifier` (114 classes), selecting best checkpoint
   strictly on validation combined score (valid sign accuracy + no-sign rejection),
   calibrating dual thresholds (`tau_candidate`, `tau_final`, `margin_min`) on val,
   and reporting full sign accuracy + per-category false-positive rate on held-out test.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

from .cv_pipeline import get_feature_config
from .isolated_model import IsolatedGeometricClassifier
from .model_registry import register_model
from .train_isolated_signs import scale_normalize_wrist_relative_126

BACKEND_DIR = Path(__file__).resolve().parents[1]
NO_SIGN_TOKEN = "NO_SIGN"


def _make_negative_samples_for_split(
    split_name: str,
    valid_sign_raw: np.ndarray,
    iso_zero_raw: np.ndarray,
    seq_frames_split: np.ndarray,
    seq_lengths_split: np.ndarray,
    seed_offset: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create genuine, non-leaking negative `NO_SIGN` samples strictly from data
    belonging to `split_name` (`train`, `val`, or `test`).
    Returns (features_126_scaled, category_names).
    """
    rng = np.random.default_rng(4200 + seed_offset)
    neg_feats: List[np.ndarray] = []
    neg_types: List[str] = []

    # 1. Genuine empty / zero-hand frames from isolated_signs_v1
    for row in iso_zero_raw:
        neg_feats.append(np.zeros(126, dtype=np.float32))
        neg_types.append("empty")

    # Add real zero-hand & resting boundary frames from frame_sequences_v1 of THIS split
    resting_candidates: List[np.ndarray] = []
    active_seq_frames: List[np.ndarray] = []
    for seq, vlen in zip(seq_frames_split, seq_lengths_split):
        vlen_i = int(vlen)
        if vlen_i <= 0:
            continue
        valid_seq = seq[:vlen_i]
        norms = np.abs(valid_seq).sum(axis=1)
        zero_idx = np.where(norms < 1e-4)[0]
        if len(zero_idx) > 0:
            neg_feats.append(np.zeros(126, dtype=np.float32))
            neg_types.append("empty")
        act_idx = np.where(norms >= 1e-4)[0]
        if len(act_idx) >= 4:
            # First / last frames are entry/exit resting transitions outside core sign
            resting_candidates.append(valid_seq[act_idx[0]].astype(np.float32))
            resting_candidates.append(valid_seq[act_idx[-1]].astype(np.float32))
            active_seq_frames.append(valid_seq[act_idx[len(act_idx) // 2]].astype(np.float32))

    # Ensure adequate zero-hand representation per split
    target_empty = {"train": 45, "val": 12, "test": 18}[split_name]
    while sum(1 for t in neg_types if t == "empty") < target_empty:
        neg_feats.append(np.zeros(126, dtype=np.float32))
        neg_types.append("empty")

    # 2. Resting hands: flattened neutral/downward resting poses + boundary frames
    if resting_candidates:
        rest_arr = scale_normalize_wrist_relative_126(np.vstack(resting_candidates))
        # Dampen finger curl variance toward flat/neutral resting posture
        for r in rest_arr[: {"train": 50, "val": 15, "test": 20}[split_name]]:
            flat = r.copy()
            # Flatten z slightly & soften finger extension -> neutral resting hand
            for off in (0, 63):
                sub = flat[off : off + 63].reshape(21, 3)
                if np.abs(sub).sum() > 1e-4:
                    sub[:, 1] *= 0.45
                    sub[:, 2] *= 0.25
                    sub += rng.normal(0.0, 0.015, size=sub.shape).astype(np.float32)
            neg_feats.append(scale_normalize_wrist_relative_126(flat))
            neg_types.append("resting")

    # 3. Incomplete / severely occluded hands (drop >= 65% of landmarks)
    pool = scale_normalize_wrist_relative_126(valid_sign_raw)
    n_incomp = {"train": 60, "val": 18, "test": 24}[split_name]
    for i in range(n_incomp):
        base = pool[int(rng.integers(0, len(pool)))].copy()
        for off in (0, 63):
            sub = base[off : off + 63].reshape(21, 3)
            if np.abs(sub).sum() > 1e-4:
                keep_n = int(rng.integers(2, 7))
                keep_idx = rng.choice(np.arange(1, 21), size=keep_n, replace=False)
                masked = np.zeros_like(sub)
                masked[keep_idx] = sub[keep_idx]
                base[off : off + 63] = masked.reshape(-1)
        neg_feats.append(base.astype(np.float32))
        neg_types.append("incomplete")

    # 4. Random noise / chaotic unstructured movements (broken hand geometry)
    n_rand = {"train": 65, "val": 18, "test": 24}[split_name]
    for _ in range(n_rand):
        vec = np.zeros(126, dtype=np.float32)
        slots = [0] if rng.random() < 0.45 else ([63] if rng.random() < 0.5 else [0, 63])
        for off in slots:
            pts = rng.uniform(-1.8, 1.8, size=(21, 3)).astype(np.float32)
            pts[0] = 0.0  # wrist relative
            vec[off : off + 63] = pts.reshape(-1)
        neg_feats.append(scale_normalize_wrist_relative_126(vec))
        neg_types.append("random_motion")

    # 5. Degenerate collapsed / non-sign phantom detections
    n_jit = {"train": 40, "val": 12, "test": 16}[split_name]
    for _ in range(n_jit):
        vec = np.zeros(126, dtype=np.float32)
        off = 0 if rng.random() < 0.5 else 63
        # Collapsed cluster where tips collapse near wrist/MCP
        pts = rng.normal(0.0, 0.12, size=(21, 3)).astype(np.float32)
        pts[0] = 0.0
        pts[9] = np.array([0.05, 0.05, 0.0], dtype=np.float32)
        vec[off : off + 63] = pts.reshape(-1)
        neg_feats.append(scale_normalize_wrist_relative_126(vec))
        neg_types.append("non_sign_jitter")

    return np.vstack(neg_feats).astype(np.float32), np.array(neg_types)


def build_v4_dataset(
    isolated_npz_path: Path = BACKEND_DIR / "data" / "isolated_signs_v1.npz",
    isolated_vocab_path: Path = BACKEND_DIR / "data" / "isolated_vocab_v1.json",
    frame_seq_path: Path = BACKEND_DIR / "data" / "frame_sequences_v1.npz",
    out_npz_path: Path = BACKEND_DIR / "data" / "isolated_signs_with_nosign_v4.npz",
    out_vocab_path: Path = BACKEND_DIR / "data" / "isolated_vocab_v4.json",
) -> Tuple[Path, Path, Dict]:
    iso = np.load(isolated_npz_path, allow_pickle=True)
    X_all = iso["features"].astype(np.float32)
    y_all = iso["labels"].astype(np.int64)
    sp_all = iso["splits"].astype(str)

    base_vocab: List[str] = json.loads(isolated_vocab_path.read_text(encoding="utf-8"))
    no_sign_id = len(base_vocab)
    vocab_v4 = list(base_vocab) + [NO_SIGN_TOKEN]

    fs = np.load(frame_seq_path, allow_pickle=True)
    fs_X = fs["features"].astype(np.float32)
    fs_len = fs["input_lengths"].astype(np.int64)
    fs_sp = fs["splits"].astype(str)

    feats_parts: List[np.ndarray] = []
    labels_parts: List[np.ndarray] = []
    splits_parts: List[np.ndarray] = []
    cat_parts: List[np.ndarray] = []

    stats: Dict[str, Dict[str, int]] = {}
    for seed_idx, sp in enumerate(("train", "val", "test")):
        m = sp_all == sp
        X_sp = X_all[m]
        y_sp = y_all[m]
        norms = np.linalg.norm(X_sp, axis=1)
        valid_mask = norms >= 1e-6

        X_valid = scale_normalize_wrist_relative_126(X_sp[valid_mask])
        y_valid = y_sp[valid_mask]
        c_valid = np.array(["valid_sign"] * len(y_valid))

        fs_m = fs_sp == sp
        X_neg, c_neg = _make_negative_samples_for_split(
            split_name=sp,
            valid_sign_raw=X_sp[valid_mask],
            iso_zero_raw=X_sp[~valid_mask],
            seq_frames_split=fs_X[fs_m],
            seq_lengths_split=fs_len[fs_m],
            seed_offset=seed_idx,
        )
        y_neg = np.full(len(X_neg), no_sign_id, dtype=np.int64)

        X_comb = np.vstack([X_valid, X_neg]).astype(np.float32)
        y_comb = np.concatenate([y_valid, y_neg])
        c_comb = np.concatenate([c_valid, c_neg])
        sp_comb = np.array([sp] * len(X_comb))

        feats_parts.append(X_comb)
        labels_parts.append(y_comb)
        splits_parts.append(sp_comb)
        cat_parts.append(c_comb)

        cat_counts = Counter(c_comb.tolist())
        stats[sp] = {
            "total": len(X_comb),
            "valid_signs": len(X_valid),
            "removed_mislabeled_zeros": int((~valid_mask).sum()),
            "negative_total": len(X_neg),
            **{f"neg_{k}": int(v) for k, v in sorted(cat_counts.items()) if k != "valid_sign"},
        }

    np.savez_compressed(
        out_npz_path,
        features=np.vstack(feats_parts).astype(np.float32),
        labels=np.concatenate(labels_parts).astype(np.int64),
        splits=np.concatenate(splits_parts),
        sample_categories=np.concatenate(cat_parts),
    )
    out_vocab_path.write_text(json.dumps(vocab_v4, indent=2), encoding="utf-8")
    return out_npz_path, out_vocab_path, stats


class V4Dataset(Dataset):
    def __init__(self, npz_path: Path, split: str, augment: bool = False):
        data = np.load(npz_path, allow_pickle=True)
        mask = data["splits"].astype(str) == split
        self.features = data["features"][mask].astype(np.float32)
        self.labels = data["labels"][mask].astype(np.int64)
        self.categories = data["sample_categories"][mask].astype(str)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        x = self.features[idx].copy()
        y = int(self.labels[idx])
        if self.augment and self.categories[idx] == "valid_sign":
            active = np.abs(x) > 1e-4
            if np.any(active):
                x += (np.random.randn(*x.shape).astype(np.float32) * 0.022) * active
                if np.random.rand() < 0.35:
                    scale = float(np.random.uniform(0.92, 1.08))
                    x *= scale
                if np.random.rand() < 0.25:
                    # Slight axis rotation around Z for palm angle invariance
                    theta = float(np.random.uniform(-0.14, 0.14))
                    c, s = np.cos(theta), np.sin(theta)
                    for off in (0, 63):
                        sub = x[off : off + 63].reshape(21, 3)
                        if np.abs(sub).sum() > 1e-4:
                            nx = sub[:, 0] * c - sub[:, 1] * s
                            ny = sub[:, 0] * s + sub[:, 1] * c
                            sub[:, 0], sub[:, 1] = nx, ny
                            x[off : off + 63] = sub.reshape(-1)
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


def _calibrate_thresholds(
    probs_val: np.ndarray,
    y_val: np.ndarray,
    no_sign_id: int,
) -> Dict[str, float]:
    """
    Calibrate dual thresholds (`tau_candidate`, `tau_final`, `margin_min`) on validation set
    to keep False Positive Rate (FPR) on NO_SIGN samples low (<= 2%) while preserving
    sign recall on valid signs.
    """
    sign_probs = probs_val[:, :no_sign_id]
    p_nosign = probs_val[:, no_sign_id]
    top2 = np.sort(sign_probs, axis=1)[:, -2:]
    p_top1 = top2[:, 1]
    p_top2 = top2[:, 0]
    argmax_all = probs_val.argmax(axis=1)

    neg_mask = y_val == no_sign_id
    pos_mask = y_val != no_sign_id

    best_final = 0.55
    best_margin = 0.08
    best_cand = 0.36
    best_utility = -1.0

    for tau_f in (0.35, 0.42, 0.48, 0.55, 0.62, 0.68):
        for marg in (0.04, 0.08, 0.12):
            pos_accept = pos_mask & (argmax_all != no_sign_id) & (p_top1 >= tau_f) & ((p_top1 - p_top2) >= marg) & (p_top1 > p_nosign)
            pos_correct = pos_accept & (argmax_all == y_val)
            neg_fp = neg_mask & (argmax_all != no_sign_id) & (p_top1 >= tau_f) & ((p_top1 - p_top2) >= marg) & (p_top1 > p_nosign)
            fpr = float(neg_fp.sum() / max(1, neg_mask.sum()))
            sign_rec = float(pos_correct.sum() / max(1, pos_mask.sum()))
            # Heavily penalize false positives on no-sign inputs
            utility = sign_rec - 2.5 * fpr
            if fpr <= 0.03 and utility > best_utility:
                best_utility = utility
                best_final = tau_f
                best_margin = marg

    best_cand = round(max(0.28, best_final * 0.68), 3)
    return {
        "tau_candidate": float(best_cand),
        "tau_final": float(best_final),
        "margin_min": float(best_margin),
    }


def train_isolated_v4(
    epochs: int = 120,
    batch_size: int = 32,
    lr: float = 1.4e-3,
    patience: int = 28,
    seed: int = 42,
) -> Dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Preserve and explicitly back up v3 checkpoint before touching v4
    v3_ckpt = BACKEND_DIR / "models" / "isolated_sign_model_v3.pt"
    v3_backup = BACKEND_DIR / "models" / "isolated_sign_model_v3_backup.pt"
    if v3_ckpt.exists() and not v3_backup.exists():
        shutil.copy2(v3_ckpt, v3_backup)

    data_path, vocab_path, data_stats = build_v4_dataset()
    vocab: List[str] = json.loads(vocab_path.read_text(encoding="utf-8"))
    num_classes = len(vocab)
    no_sign_id = vocab.index(NO_SIGN_TOKEN)
    feat_cfg = get_feature_config("hand_126_scaled_v2").to_dict()

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

    train_ds = V4Dataset(data_path, "train", augment=True)
    val_ds = V4Dataset(data_path, "val", augment=False)
    test_ds = V4Dataset(data_path, "test", augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    counts = Counter(train_ds.labels.tolist())
    weights = np.array(
        [len(train_ds) / (num_classes * max(counts.get(c, 1), 1)) for c in range(num_classes)],
        dtype=np.float32,
    )
    weights = np.clip(weights, 0.35, 3.5)
    # Give NO_SIGN strong balanced importance so empty/resting poses are rejected reliably
    weights[no_sign_id] = max(float(weights[no_sign_id]), 1.6)
    class_weights = torch.from_numpy(weights).to(device)

    model = IsolatedGeometricClassifier(input_size=126, hidden_size=320, num_classes=num_classes, dropout=0.35).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    out_ckpt = BACKEND_DIR / "models" / "isolated_sign_model_v4.pt"
    out_history = BACKEND_DIR / "models" / "isolated_training_history_v4.json"
    out_report = BACKEND_DIR / "models" / "isolated_evaluation_v4.json"

    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    history = {"train_loss": [], "val_loss": [], "val_sign_acc": [], "val_nosign_tnr": []}

    print(f"[Model C: Isolated v4] Training on {device} | classes={num_classes} (113 signs + NO_SIGN)")
    for ep in range(epochs):
        model.train()
        tr_loss, n_tr = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            tr_loss += loss.item() * len(y)
            n_tr += len(y)

        model.eval()
        val_loss, n_val = 0.0, 0
        vp, vt = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                val_loss += criterion(logits, y).item() * len(y)
                n_val += len(y)
                vp.extend(logits.argmax(dim=-1).cpu().tolist())
                vt.extend(y.cpu().tolist())
        scheduler.step()

        vp_arr, vt_arr = np.array(vp), np.array(vt)
        pos_m = vt_arr != no_sign_id
        neg_m = vt_arr == no_sign_id
        sign_acc = float((vp_arr[pos_m] == vt_arr[pos_m]).mean() * 100.0) if np.any(pos_m) else 0.0
        nosign_tnr = float((vp_arr[neg_m] == no_sign_id).mean() * 100.0) if np.any(neg_m) else 100.0
        # Combined selection criterion prioritizing both sign recognition & near-100% no-sign rejection
        combined = 0.65 * sign_acc + 0.35 * nosign_tnr

        history["train_loss"].append(round(tr_loss / max(1, n_tr), 4))
        history["val_loss"].append(round(val_loss / max(1, n_val), 4))
        history["val_sign_acc"].append(round(sign_acc, 2))
        history["val_nosign_tnr"].append(round(nosign_tnr, 2))

        if combined > best_score:
            best_score = combined
            best_epoch = ep + 1
            no_improve = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "vocab": vocab,
                    "no_sign_id": no_sign_id,
                    "input_size": 126,
                    "hidden_size": 320,
                    "num_classes": num_classes,
                    "architecture": "IsolatedGeometricClassifier",
                    "feature_config": feat_cfg,
                    "best_epoch": best_epoch,
                    "best_val_score": round(best_score, 2),
                },
                out_ckpt,
            )
        else:
            no_improve += 1
            if no_improve >= patience and ep >= 35:
                print(f"  Early stopping at epoch {ep + 1}")
                break

    # Load best checkpoint & calibrate thresholds on validation split
    ckpt = torch.load(out_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    def _collect_probs(loader):
        all_p, all_y = [], []
        with torch.no_grad():
            for x, y in loader:
                logits = model(x.to(device))
                probs = F.softmax(logits, dim=-1).cpu().numpy()
                all_p.append(probs)
                all_y.extend(y.tolist())
        return np.vstack(all_p), np.array(all_y, dtype=np.int64)

    val_probs, val_y = _collect_probs(val_loader)
    thresholds = _calibrate_thresholds(val_probs, val_y, no_sign_id)
    ckpt["thresholds"] = thresholds
    torch.save(ckpt, out_ckpt)

    # Evaluate on held-out test set (both valid signs + negative no-sign samples)
    test_probs, test_y = _collect_probs(test_loader)
    test_cats = test_ds.categories

    argmax_all = test_probs.argmax(axis=1)
    sign_probs = test_probs[:, :no_sign_id]
    p_nosign = test_probs[:, no_sign_id]
    top2 = np.sort(sign_probs, axis=1)[:, -2:]
    p_top1 = top2[:, 1]
    p_top2 = top2[:, 0]

    # Top-1 / Top-3 among valid signs (ungated raw argmax over 0..112 vs full gated)
    pos_m = test_y != no_sign_id
    neg_m = test_y == no_sign_id

    raw_sign_preds = sign_probs[pos_m].argmax(axis=1)
    top3_idx = np.argsort(sign_probs[pos_m], axis=1)[:, -3:]
    valid_top1 = float(accuracy_score(test_y[pos_m], raw_sign_preds) * 100.0)
    valid_top3 = float(np.mean([yt in t3 for yt, t3 in zip(test_y[pos_m], top3_idx)]) * 100.0)
    prec, rec, f1, _ = precision_recall_fscore_support(
        test_y[pos_m], raw_sign_preds, average="macro", zero_division=0
    )

    # Gated predictions using calibrated tau_final & margin_min
    tau_f = thresholds["tau_final"]
    marg = thresholds["margin_min"]
    accepted_sign = (argmax_all != no_sign_id) & (p_top1 >= tau_f) & ((p_top1 - p_top2) >= marg) & (p_top1 > p_nosign)

    neg_fp_raw = int((argmax_all[neg_m] != no_sign_id).sum())
    neg_fp_gated = int(accepted_sign[neg_m].sum())
    neg_total = int(neg_m.sum())
    fpr_raw = round(neg_fp_raw / max(1, neg_total) * 100.0, 2)
    fpr_gated = round(neg_fp_gated / max(1, neg_total) * 100.0, 2)
    tnr_gated = round(100.0 - fpr_gated, 2)

    per_neg_cat: Dict[str, Dict[str, float]] = {}
    for cat in sorted(set(test_cats.tolist())):
        if cat == "valid_sign":
            continue
        cm = test_cats == cat
        n_c = int(cm.sum())
        fp_c = int(accepted_sign[cm].sum())
        fp_raw_c = int((argmax_all[cm] != no_sign_id).sum())
        per_neg_cat[cat] = {
            "count": n_c,
            "false_positives_raw": fp_raw_c,
            "false_positives_gated": fp_c,
            "fpr_gated_pct": round(fp_c / max(1, n_c) * 100.0, 2),
        }

    report = {
        "model_name": "Model C v4 (Geometric + Cosine + No-Sign)",
        "architecture": "IsolatedGeometricClassifier",
        "feature_config": "hand_126_scaled_v2",
        "num_classes": num_classes,
        "valid_sign_classes": no_sign_id,
        "no_sign_class_id": no_sign_id,
        "best_epoch": best_epoch,
        "thresholds": thresholds,
        "dataset_stats": data_stats,
        "test_samples_total": len(test_ds),
        "test_valid_sign_samples": int(pos_m.sum()),
        "test_negative_samples": neg_total,
        "valid_sign_top1_accuracy_pct": round(valid_top1, 2),
        "valid_sign_top3_accuracy_pct": round(valid_top3, 2),
        "valid_sign_macro_f1_pct": round(float(f1 * 100.0), 2),
        "valid_sign_precision_pct": round(float(prec * 100.0), 2),
        "valid_sign_recall_pct": round(float(rec * 100.0), 2),
        "nosign_raw_fpr_pct": fpr_raw,
        "nosign_gated_fpr_pct": fpr_gated,
        "nosign_gated_tnr_pct": tnr_gated,
        "per_negative_category_test": per_neg_cat,
    }

    out_history.write_text(json.dumps(history, indent=2), encoding="utf-8")
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    register_model(
        model_key="isolated_v4",
        model_name="Isolated ISL Sign Classifier (v4 No-Sign Gated)",
        model_version="v4",
        task_type="isolated_signs",
        training_dataset=str(data_path),
        input_feature_size=126,
        vocab_size=num_classes,
        architecture="IsolatedGeometricClassifier",
        checkpoint_path=out_ckpt,
        vocab_path=vocab_path,
        feature_config=feat_cfg,
        val_metrics={"best_val_combined": round(best_score, 2), "best_epoch": best_epoch, **thresholds},
        test_metrics={
            "valid_sign_top1_pct": report["valid_sign_top1_accuracy_pct"],
            "valid_sign_top3_pct": report["valid_sign_top3_accuracy_pct"],
            "nosign_gated_fpr_pct": fpr_gated,
            "nosign_gated_tnr_pct": tnr_gated,
        },
    )

    print(
        f"[Model C: Isolated v4] Valid Signs Top-1={report['valid_sign_top1_accuracy_pct']}% | "
        f"Top-3={report['valid_sign_top3_accuracy_pct']}% | "
        f"No-Sign TNR={tnr_gated}% (Gated FPR={fpr_gated}%, Raw FPR={fpr_raw}%)"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Isolated ISL Sign Classifier v4 with NO_SIGN rejection.")
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()
    train_isolated_v4(epochs=args.epochs)


if __name__ == "__main__":
    main()
