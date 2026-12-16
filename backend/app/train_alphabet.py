"""
train_alphabet.py
=================
Model A: Static ISL Alphabet Classifier (A-Z) + AlphabetWordBuilder.
Trains on `datasets/processed/alphabet/alphabet_v1.npz` using Residual MLP
over normalized 126-d hand landmarks.
Reloads the best validation checkpoint before held-out test evaluation.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

from .cv_pipeline import get_feature_config
from .isolated_model import IsolatedSignClassifier
from .model_registry import register_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"


def _best_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class AlphabetDataset(Dataset):
    def __init__(self, npz_path: Path, split: str, augment: bool = False):
        data = np.load(npz_path)
        mask = data["splits"].astype(str) == split
        if not np.any(mask):
            raise ValueError(f"No samples for split '{split}' in {npz_path}")
        self.features = data["features"][mask].astype(np.float32)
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
                x += (np.random.randn(*x.shape).astype(np.float32) * 0.015) * active
                x *= np.random.uniform(0.94, 1.06)
        return torch.from_numpy(x), y


def train_alphabet_model(
    data_path: Path = PROJECT_ROOT / "datasets" / "processed" / "alphabet" / "alphabet_v1.npz",
    vocab_path: Path = PROJECT_ROOT / "datasets" / "processed" / "alphabet" / "alphabet_vocab_v1.json",
    output_checkpoint: Path = BACKEND_DIR / "models" / "alphabet_classifier_v1.pt",
    output_history: Path = BACKEND_DIR / "models" / "alphabet_training_history_v1.json",
    output_report: Path = BACKEND_DIR / "models" / "alphabet_evaluation_v1.json",
    epochs: int = 45,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    patience: int = 12,
    seed: int = 42,
) -> Dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = _best_device()
    vocab: List[str] = json.loads(vocab_path.read_text(encoding="utf-8"))
    npz = np.load(data_path)
    feat_cfg = (
        json.loads(str(npz["feature_config"][0]))
        if "feature_config" in npz
        else get_feature_config("hand_126_scaled_v2").to_dict()
    )
    input_dim = int(npz["features"].shape[-1])

    train_ds = AlphabetDataset(data_path, "train", augment=True)
    val_ds = AlphabetDataset(data_path, "val", augment=False)
    test_ds = AlphabetDataset(data_path, "test", augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = IsolatedSignClassifier(
        input_size=input_dim,
        hidden_size=256,
        num_classes=len(vocab),
        dropout=0.25,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_acc = -1.0
    best_epoch = 0
    no_improve = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Model A: Alphabet] Training on {device} | train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}, classes={len(vocab)}")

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

        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  Epoch {ep+1:02d}/{epochs} | train_acc={tr_acc:.1f}% | val_acc={va_acc:.1f}% | val_loss={va_loss:.4f}")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_epoch = ep + 1
            no_improve = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "vocab": vocab,
                    "input_size": input_dim,
                    "hidden_size": 256,
                    "num_classes": len(vocab),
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

    # Reload best checkpoint for final test evaluation
    ckpt = torch.load(output_checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    preds, targets = [], []
    latencies = []
    with torch.no_grad():
        for x, y in test_loader:
            t0 = time.perf_counter()
            logits = model(x.to(device))
            latencies.append((time.perf_counter() - t0) * 1000.0 / max(len(x), 1))
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
            targets.extend(y.tolist())

    top1 = accuracy_score(targets, preds) * 100.0
    prec, rec, f1, _ = precision_recall_fscore_support(targets, preds, average="macro", zero_division=0)
    per_prec, per_rec, per_f1, per_sup = precision_recall_fscore_support(targets, preds, labels=list(range(len(vocab))), zero_division=0)

    per_class = {
        vocab[i]: {
            "support": int(per_sup[i]),
            "precision": round(float(per_prec[i] * 100), 2),
            "recall": round(float(per_rec[i] * 100), 2),
            "f1": round(float(per_f1[i] * 100), 2),
        }
        for i in range(len(vocab))
    }

    report = {
        "model_key": "alphabet_v1",
        "model_type": "AlphabetResidualMLP",
        "num_classes": len(vocab),
        "input_features": input_dim,
        "feature_config": feat_cfg,
        "best_epoch": best_epoch,
        "best_val_accuracy": round(best_val_acc, 2),
        "test_top1_accuracy": round(top1, 2),
        "macro_precision": round(float(prec * 100), 2),
        "macro_recall": round(float(rec * 100), 2),
        "macro_f1": round(float(f1 * 100), 2),
        "avg_inference_latency_ms": round(float(np.mean(latencies)), 3),
        "total_test_samples": len(targets),
        "per_class_metrics": per_class,
    }
    output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    register_model(
        model_key="alphabet_v1",
        model_name="ISL Alphabet Classifier v1",
        model_version="v1",
        task_type="alphabet",
        training_dataset=str(data_path),
        input_feature_size=input_dim,
        vocab_size=len(vocab),
        architecture="IsolatedSignClassifier(input=126, hidden=256, res=2)",
        checkpoint_path=output_checkpoint,
        vocab_path=vocab_path,
        feature_config=feat_cfg,
        val_metrics={"best_val_accuracy": report["best_val_accuracy"], "best_epoch": best_epoch},
        test_metrics={
            "test_top1_accuracy": report["test_top1_accuracy"],
            "macro_f1": report["macro_f1"],
            "total_test_samples": len(targets),
        },
    )
    print(f"✔ [Model A: Alphabet] Test Top-1={top1:.2f}%, Macro-F1={f1*100:.2f}% -> {output_checkpoint}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Train Model A: ISL Alphabet Classifier")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    args = parser.parse_args()
    train_alphabet_model(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
