"""
train_isolated_model.py
=======================
Training and evaluation pipeline for Isolated ISL Sign Classification.

Features:
- Stratified training with inverse-frequency class weighting (preventing majority class collapse)
- Training-only data augmentation (Gaussian coordinate noise, random scaling)
- Apple Silicon MPS acceleration with CPU/CUDA fallback
- Early stopping on validation accuracy
- Comprehensive evaluation: Top-1 Accuracy, Top-3 Accuracy, Per-class Precision/Recall/F1
- Saves complete versioned checkpoint (isolated_sign_model_v1.pt) and report (isolated_evaluation_v1.json)
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from app.isolated_model import IsolatedSignClassifier


class IsolatedSignDataset(Dataset):
    def __init__(self, npz_path: Path, split: str = "train", augment: bool = False):
        data = np.load(npz_path)
        all_features = data["features"].astype(np.float32)
        all_labels = data["labels"].astype(np.int64)
        all_splits = data["splits"].astype(str)

        indices = np.flatnonzero(all_splits == split)
        if len(indices) == 0:
            raise ValueError(f"No samples found for split '{split}' in {npz_path}")

        self.features = all_features[indices]
        self.labels = all_labels[indices]
        self.augment = augment

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        feat = self.features[idx].copy()
        label = self.labels[idx]

        if self.augment:
            # Mask out non-zero elements so we only augment detected landmarks
            active_mask = np.abs(feat) > 0.001
            if np.any(active_mask):
                noise = np.random.randn(*feat.shape).astype(np.float32) * 0.005
                feat += noise * active_mask
                scale = np.random.uniform(0.95, 1.05)
                feat *= scale

        return torch.from_numpy(feat), label


def get_accelerator_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_isolated_model(
    data_path: Path,
    vocab_path: Path,
    output_checkpoint: Path,
    output_history: Path,
    output_report: Path,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    patience: int = 15,
):
    device = get_accelerator_device()
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    num_classes = len(vocab)

    train_ds = IsolatedSignDataset(data_path, split="train", augment=True)
    val_ds = IsolatedSignDataset(data_path, split="val", augment=False)
    test_ds = IsolatedSignDataset(data_path, split="test", augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Compute inverse class frequencies for weighted loss
    counts = Counter(train_ds.labels.tolist())
    total_samples = len(train_ds)
    weights = np.ones(num_classes, dtype=np.float32)
    for c_id in range(num_classes):
        c_count = counts.get(c_id, 1)
        weights[c_id] = total_samples / (num_classes * c_count)
    # Clip extreme weights to avoid instability
    weights = np.clip(weights, 0.2, 5.0)
    class_weights_t = torch.from_numpy(weights).to(device)

    print("=" * 65)
    print("  SignBridge AI — Isolated Sign Model Training")
    print("=" * 65)
    print(f"Device:             {device}")
    print(f"Classes:            {num_classes} isolated signs")
    print(f"Train / Val / Test: {len(train_ds)} / {len(val_ds)} / {len(test_ds)}")
    print(f"Epochs:             {epochs}")
    print("=" * 65)

    model = IsolatedSignClassifier(
        input_size=126,
        hidden_size=256,
        num_classes=num_classes,
        dropout=0.3,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights_t, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_acc = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        # 1. Train
        model.train()
        train_loss, train_correct, n_train = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (logits.argmax(dim=-1) == y).sum().item()
            n_train += len(y)

        train_loss /= max(n_train, 1)
        train_acc = (train_correct / max(n_train, 1)) * 100.0

        # 2. Validation
        model.eval()
        val_loss, val_correct, n_val = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item() * len(y)
                val_correct += (logits.argmax(dim=-1) == y).sum().item()
                n_val += len(y)

        val_loss /= max(n_val, 1)
        val_acc = (val_correct / max(n_val, 1)) * 100.0
        scheduler.step()

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(train_acc, 2))
        history["val_acc"].append(round(val_acc, 2))

        print(
            f"Epoch {epoch+1:02d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            epochs_no_improve = 0
            checkpoint = {
                "state_dict": model.state_dict(),
                "vocab": vocab,
                "input_size": 126,
                "hidden_size": 256,
                "num_classes": num_classes,
                "best_epoch": best_epoch,
                "best_val_acc": round(best_val_acc, 2),
            }
            torch.save(checkpoint, output_checkpoint)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1} (Best Val Acc: {best_val_acc:.1f}%)")
                break

    output_history.parent.mkdir(parents=True, exist_ok=True)
    output_history.write_text(json.dumps(history, indent=2))

    # 3. Final Test Evaluation on Unseen Data using Best Checkpoint
    print(f"\nReloading best checkpoint from {output_checkpoint} (Epoch {best_epoch})...")
    saved = torch.load(output_checkpoint, map_location=device)
    model.load_state_dict(saved["state_dict"])
    model.eval()

    test_correct = 0
    test_top3_correct = 0
    n_test = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=-1)
            test_correct += (preds == y).sum().item()

            top3 = torch.topk(logits, k=min(3, num_classes), dim=-1).indices
            test_top3_correct += sum(y[i] in top3[i] for i in range(len(y)))

            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(y.cpu().numpy().tolist())
            n_test += len(y)

    top1_acc = (test_correct / max(n_test, 1)) * 100.0
    top3_acc = (test_top3_correct / max(n_test, 1)) * 100.0

    # Per-class metrics
    per_class = {}
    for c_id in range(num_classes):
        c_name = vocab[c_id]
        tp = sum(1 for p, t in zip(all_preds, all_targets) if p == c_id and t == c_id)
        fp = sum(1 for p, t in zip(all_preds, all_targets) if p == c_id and t != c_id)
        fn = sum(1 for p, t in zip(all_preds, all_targets) if p != c_id and t == c_id)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec) / max(prec + rec, 1e-6)
        support = sum(1 for t in all_targets if t == c_id)
        if support > 0:
            per_class[c_name] = {
                "support": support,
                "precision": round(prec * 100, 1),
                "recall": round(rec * 100, 1),
                "f1": round(f1 * 100, 1),
            }

    print("\n" + "=" * 65)
    print(f"  FINAL UNSEEN TEST EVALUATION (N={n_test})")
    print(f"  Top-1 Test Accuracy: {top1_acc:.2f}%")
    print(f"  Top-3 Test Accuracy: {top3_acc:.2f}%")
    print(f"  Classes Evaluated:   {len(per_class)} / {num_classes}")
    print("=" * 65)

    report = {
        "model_type": "IsolatedSignClassifier (Deep Residual MLP)",
        "num_classes": num_classes,
        "input_features": 126,
        "best_epoch": best_epoch,
        "best_val_accuracy": round(best_val_acc, 2),
        "test_top1_accuracy": round(top1_acc, 2),
        "test_top3_accuracy": round(top3_acc, 2),
        "total_test_samples": n_test,
        "per_class_metrics": per_class,
    }
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(json.dumps(report, indent=2))
    print(f"✔ Full evaluation report saved to: {output_report}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Train isolated sign recognition model.")
    parser.add_argument("--data", default="backend/data/isolated_signs_v1.npz")
    parser.add_argument("--vocab", default="backend/data/isolated_vocab_v1.json")
    parser.add_argument("--checkpoint", default="backend/models/isolated_sign_model_v1.pt")
    parser.add_argument("--history", default="backend/models/isolated_training_history_v1.json")
    parser.add_argument("--report", default="backend/models/isolated_evaluation_v1.json")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()

    train_isolated_model(
        Path(args.data),
        Path(args.vocab),
        Path(args.checkpoint),
        Path(args.history),
        Path(args.report),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
