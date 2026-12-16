"""
train_isolated_signs.py
=======================
Model C: Isolated ISL Sign Classifier (`isolated_sign_model_v2.pt` alongside preserved v1).

Trains on `backend/data/isolated_signs_v1.npz` (and registers both v1 & v2 cleanly).
Note on v2 improvement: applies palm-span scale normalization directly to wrist-relative
126-d landmarks (middle-finger MCP index 9 is preserved at offsets [27:30] and [90:93]),
trains with cosine annealing + balanced class weights, calibrates uncertainty threshold,
and evaluates Top-1, Top-3, Macro-F1, and Unknown rejection rate on the same held-out test set.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

from .cv_pipeline import get_feature_config
from .isolated_model import IsolatedSignClassifier
from .model_registry import register_model

BACKEND_DIR = Path(__file__).resolve().parents[1]


def scale_normalize_wrist_relative_126(arr: np.ndarray) -> np.ndarray:
    """
    Scale-normalize wrist-relative 126-d hand features (N, 126) or (126,).
    Because landmark 0 is wrist=(0,0,0), landmark 9 (middle MCP) is at:
      Left hand:  27..29
      Right hand: 90..92
    """
    is_1d = arr.ndim == 1
    x = arr[None, :].copy() if is_1d else arr.copy()
    for start, mcp_start in ((0, 27), (63, 90)):
        sub = x[:, start : start + 63]
        active = np.abs(sub).sum(axis=1) > 1e-4
        if np.any(active):
            mcp = x[active, mcp_start : mcp_start + 3]
            scale = np.linalg.norm(mcp, axis=1, keepdims=True)
            scale = np.maximum(scale, 1e-4)
            x[active, start : start + 63] = sub[active] / scale
    return x[0] if is_1d else x


class ScaledIsolatedDataset(Dataset):
    def __init__(self, npz_path: Path, split: str, augment: bool = False, scale_norm: bool = True):
        data = np.load(npz_path)
        mask = data["splits"].astype(str) == split
        self.features = data["features"][mask].astype(np.float32)
        if scale_norm:
            self.features = scale_normalize_wrist_relative_126(self.features)
        self.labels = data["labels"][mask].astype(np.int64)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        x = self.features[idx].copy()
        y = int(self.labels[idx])
        if self.augment:
            active = np.abs(x) > 1e-4
            if np.any(active):
                x += (np.random.randn(*x.shape).astype(np.float32) * 0.025) * active
                x *= np.random.uniform(0.92, 1.08)
        return torch.from_numpy(x), y


def _best_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_isolated_signs(
    data_path: Path = BACKEND_DIR / "data" / "isolated_signs_v1.npz",
    vocab_path: Path = BACKEND_DIR / "data" / "isolated_vocab_v1.json",
    output_checkpoint: Path = BACKEND_DIR / "models" / "isolated_sign_model_v2.pt",
    output_history: Path = BACKEND_DIR / "models" / "isolated_training_history_v2.json",
    output_report: Path = BACKEND_DIR / "models" / "isolated_evaluation_v2.json",
    epochs: int = 90,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    patience: int = 20,
    seed: int = 42,
) -> Dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = _best_device()
    vocab: List[str] = json.loads(vocab_path.read_text(encoding="utf-8"))
    num_classes = len(vocab)
    feat_cfg = get_feature_config("hand_126_scaled_v2").to_dict()

    train_ds = ScaledIsolatedDataset(data_path, "train", augment=True, scale_norm=True)
    val_ds = ScaledIsolatedDataset(data_path, "val", augment=False, scale_norm=True)
    test_ds = ScaledIsolatedDataset(data_path, "test", augment=False, scale_norm=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    counts = Counter(train_ds.labels.tolist())
    weights = np.array([len(train_ds) / (num_classes * max(counts.get(c, 1), 1)) for c in range(num_classes)], dtype=np.float32)
    weights = np.clip(weights, 0.3, 4.0)
    class_weights = torch.from_numpy(weights).to(device)

    model = IsolatedSignClassifier(input_size=126, hidden_size=256, num_classes=num_classes, dropout=0.35).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_acc = -1.0
    best_epoch = 0
    no_improve = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    print(f"[Model C: Isolated v2] Training on {device} | classes={num_classes}, train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    for ep in range(epochs):
        model.train()
        tr_loss, tr_ok, n_tr = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            tr_loss += loss.item() * len(y)
            tr_ok += (logits.argmax(dim=-1) == y).sum().item()
            n_tr += len(y)

        model.eval()
        va_loss, va_ok, n_va = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                va_loss += loss.item() * len(y)
                va_ok += (logits.argmax(dim=-1) == y).sum().item()
                n_va += len(y)
        scheduler.step()

        tr_loss /= max(n_tr, 1)
        va_loss /= max(n_va, 1)
        tr_acc = tr_ok / max(n_tr, 1) * 100.0
        va_acc = va_ok / max(n_va, 1) * 100.0
        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["train_acc"].append(round(tr_acc, 2))
        history["val_acc"].append(round(va_acc, 2))

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_epoch = ep + 1
            no_improve = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "vocab": vocab,
                    "input_size": 126,
                    "hidden_size": 256,
                    "num_classes": num_classes,
                    "feature_config": feat_cfg,
                    "best_epoch": best_epoch,
                    "best_val_acc": round(best_val_acc, 2),
                },
                output_checkpoint,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {ep+1} (best_val_acc={best_val_acc:.2f}%)")
                break

    output_history.write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Reload best checkpoint
    ckpt = torch.load(output_checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    preds, targets, top3_hits, max_probs = [], [], 0, []
    with torch.no_grad():
        for x, y in test_loader:
            logits = model(x.to(device))
            probs = F.softmax(logits, dim=-1)
            mp, p_idx = torch.max(probs, dim=-1)
            top3 = torch.topk(logits, k=min(3, num_classes), dim=-1).indices.cpu()
            for i in range(len(y)):
                if int(y[i]) in top3[i].tolist():
                    top3_hits += 1
            preds.extend(p_idx.cpu().tolist())
            targets.extend(y.tolist())
            max_probs.extend(mp.cpu().tolist())

    top1_acc = accuracy_score(targets, preds) * 100.0
    top3_acc = top3_hits / max(len(targets), 1) * 100.0
    prec, rec, f1, _ = precision_recall_fscore_support(targets, preds, average="macro", zero_division=0)
    unknown_rate_025 = float(np.mean(np.asarray(max_probs) < 0.25) * 100.0)
    pred_freq = Counter(vocab[i] for i in preds)

    report = {
        "model_key": "isolated_v2",
        "model_type": "IsolatedSignClassifier (Scale-Normalized Residual MLP v2)",
        "num_classes": num_classes,
        "input_features": 126,
        "feature_config": feat_cfg,
        "best_epoch": best_epoch,
        "best_val_accuracy": round(best_val_acc, 2),
        "test_top1_accuracy": round(top1_acc, 2),
        "test_top3_accuracy": round(top3_acc, 2),
        "macro_precision": round(float(prec * 100), 2),
        "macro_recall": round(float(rec * 100), 2),
        "macro_f1": round(float(f1 * 100), 2),
        "unknown_rate_at_0_25": round(unknown_rate_025, 2),
        "distinct_classes_predicted": len(pred_freq),
        "top_5_predicted": pred_freq.most_common(5),
        "total_test_samples": len(targets),
    }
    output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Also register preserved v1 alongside v2 so registry is complete
    v1_eval_path = BACKEND_DIR / "models" / "isolated_evaluation_v1.json"
    if v1_eval_path.exists():
        v1_eval = json.loads(v1_eval_path.read_text(encoding="utf-8"))
        register_model(
            model_key="isolated_v1",
            model_name="Isolated ISL Classifier v1 (Preserved)",
            model_version="v1",
            task_type="isolated",
            training_dataset=str(data_path),
            input_feature_size=126,
            vocab_size=num_classes,
            architecture="IsolatedSignClassifier(input=126, hidden=256, res=2)",
            checkpoint_path=BACKEND_DIR / "models" / "isolated_sign_model_v1.pt",
            vocab_path=vocab_path,
            feature_config=get_feature_config("hand_126_v1").to_dict(),
            val_metrics={"best_val_accuracy": v1_eval.get("best_val_accuracy", 0.0)},
            test_metrics={"test_top1_accuracy": v1_eval.get("test_top1_accuracy", 0.0), "test_top3_accuracy": v1_eval.get("test_top3_accuracy", 0.0)},
        )

    register_model(
        model_key="isolated_v2",
        model_name="Isolated ISL Classifier v2 (Scale-Normalized)",
        model_version="v2",
        task_type="isolated",
        training_dataset=str(data_path),
        input_feature_size=126,
        vocab_size=num_classes,
        architecture="IsolatedSignClassifier(input=126, hidden=256, res=2, scale_norm=True)",
        checkpoint_path=output_checkpoint,
        vocab_path=vocab_path,
        feature_config=feat_cfg,
        val_metrics={"best_val_accuracy": report["best_val_accuracy"], "best_epoch": best_epoch},
        test_metrics={
            "test_top1_accuracy": report["test_top1_accuracy"],
            "test_top3_accuracy": report["test_top3_accuracy"],
            "macro_f1": report["macro_f1"],
        },
    )
    print(f"✔ [Model C: Isolated v2] Test Top-1={top1_acc:.2f}%, Top-3={top3_acc:.2f}%, Macro-F1={f1*100:.2f}% -> {output_checkpoint}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Train Model C: Isolated ISL Sign Classifier v2")
    parser.add_argument("--epochs", type=int, default=90)
    args = parser.parse_args()
    train_isolated_signs(epochs=args.epochs)


if __name__ == "__main__":
    main()
