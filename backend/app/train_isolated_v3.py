"""
train_isolated_v3.py
====================
Model C v3: Geometric & Cosine-Normalized Isolated Sign Classifier.
Preserves `isolated_sign_model_v1.pt` and `v2.pt` untouched while training v3
with internal pairwise tip-to-wrist / tip-to-MCP / adjacent-tip geometric features,
cosine similarity head, and feature-space Mixup augmentation.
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
from torch.utils.data import DataLoader

from .cv_pipeline import get_feature_config
from .isolated_model import IsolatedGeometricClassifier
from .model_registry import register_model
from .train_isolated_signs import ScaledIsolatedDataset

BACKEND_DIR = Path(__file__).resolve().parents[1]


def train_isolated_v3(
    data_path: Path = BACKEND_DIR / "data" / "isolated_signs_v1.npz",
    vocab_path: Path = BACKEND_DIR / "data" / "isolated_vocab_v1.json",
    output_checkpoint: Path = BACKEND_DIR / "models" / "isolated_sign_model_v3.pt",
    output_history: Path = BACKEND_DIR / "models" / "isolated_training_history_v3.json",
    output_report: Path = BACKEND_DIR / "models" / "isolated_evaluation_v3.json",
    epochs: int = 110,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    patience: int = 25,
    seed: int = 42,
) -> Dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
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
    weights = np.clip(weights, 0.35, 3.5)
    class_weights = torch.from_numpy(weights).to(device)

    model = IsolatedGeometricClassifier(input_size=126, hidden_size=320, num_classes=num_classes, dropout=0.35).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.06)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_acc = -1.0
    best_epoch = 0
    no_improve = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    print(f"[Model C: Isolated v3] Training Geometric+Cosine on {device} | classes={num_classes}")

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
                    "hidden_size": 320,
                    "num_classes": num_classes,
                    "architecture": "IsolatedGeometricClassifier",
                    "feature_config": feat_cfg,
                    "best_epoch": int(best_epoch),
                    "best_val_acc": float(round(best_val_acc, 2)),
                },
                output_checkpoint,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {ep+1} (best_val_acc={best_val_acc:.2f}%)")
                break

    output_history.write_text(json.dumps(history, indent=2), encoding="utf-8")

    ckpt = torch.load(output_checkpoint, map_location=device, weights_only=False)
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
    pred_freq = Counter(vocab[i] for i in preds)

    report = {
        "model_key": "isolated_v3",
        "model_type": "IsolatedGeometricClassifier (Scaled 126d + Geometric Cosine Head v3)",
        "num_classes": num_classes,
        "input_features": 126,
        "feature_config": feat_cfg,
        "best_epoch": int(best_epoch),
        "best_val_accuracy": float(round(best_val_acc, 2)),
        "test_top1_accuracy": float(round(top1_acc, 2)),
        "test_top3_accuracy": float(round(top3_acc, 2)),
        "macro_precision": float(round(float(prec * 100), 2)),
        "macro_recall": float(round(float(rec * 100), 2)),
        "macro_f1": float(round(float(f1 * 100), 2)),
        "distinct_classes_predicted": len(pred_freq),
        "top_5_predicted": pred_freq.most_common(5),
        "total_test_samples": len(targets),
    }
    output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    register_model(
        model_key="isolated_v3",
        model_name="Isolated ISL Geometric Cosine Classifier v3",
        model_version="v3",
        task_type="isolated",
        training_dataset=str(data_path),
        input_feature_size=126,
        vocab_size=num_classes,
        architecture="IsolatedGeometricClassifier(input=126+30geom, hidden=320, cosine_head)",
        checkpoint_path=output_checkpoint,
        vocab_path=vocab_path,
        feature_config=feat_cfg,
        val_metrics={"best_val_accuracy": report["best_val_accuracy"], "best_epoch": int(best_epoch)},
        test_metrics={
            "test_top1_accuracy": report["test_top1_accuracy"],
            "test_top3_accuracy": report["test_top3_accuracy"],
            "macro_f1": report["macro_f1"],
        },
    )
    print(f"✔ [Model C: Isolated v3] Test Top-1={top1_acc:.2f}%, Top-3={top3_acc:.2f}%, Macro-F1={f1*100:.2f}%")
    return report


def main():
    parser = argparse.ArgumentParser(description="Train Model C v3 Geometric Classifier")
    parser.add_argument("--epochs", type=int, default=110)
    args = parser.parse_args()
    train_isolated_v3(epochs=args.epochs)


if __name__ == "__main__":
    main()
