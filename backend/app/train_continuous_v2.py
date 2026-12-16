"""
train_continuous_v2.py
======================
Model D v2: Continuous ISL BiLSTM-CTCV2 trained with Signer-Group Split
on `backend/data/frame_sequences_v1.npz` (without overwriting v1 or baseline).

Why v2 exists:
- In `frame_sequences_v1.npz`, the original `splits` field holds out whole sentences,
  which leaves ~15+ test glosses completely unseen during training (0 training examples).
- Because ISL-CSLRT contains 7 group/signer variants per sentence (`1..7`), splitting
  by signer group (`1..5` train [473], `6` val [96], `7` test [93]) ensures every gloss
  has genuine training support while testing strictly unseen recordings!
- Uses `BiLSTMCTCV2` (in-graph palm-span scaling + velocity deltas) and selects best
  checkpoint by lowest `val_wer` after initial warmup.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .cv_pipeline import get_feature_config
from .model import BiLSTMCTCV2
from .model_registry import register_model
from .train import collate
from .train_frame_model import evaluate_model_detailed

BACKEND_DIR = Path(__file__).resolve().parents[1]


class SignerSplitCTCDataset(Dataset):
    def __init__(self, npz_path: Path, target_signers: set[str], augment: bool = False):
        data = np.load(npz_path)
        all_signers = data["signers"].astype(str)
        indices = [i for i, s in enumerate(all_signers) if s in target_signers]
        if not indices:
            raise ValueError(f"No samples for signers {target_signers}")

        self.features = data["features"][indices].astype(np.float32)
        self.input_lengths = data["input_lengths"][indices].astype(np.int64)
        flat_targets = data["targets"].astype(np.int64)
        all_t_lens = data["target_lengths"].astype(np.int64)
        offsets = np.concatenate(([0], np.cumsum(all_t_lens)))
        all_seqs = [flat_targets[offsets[i] : offsets[i + 1]] for i in range(len(all_t_lens))]

        self.target_lengths = all_t_lens[indices]
        self.targets = [all_seqs[i] for i in indices]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        feat = self.features[idx].copy()
        length = int(self.input_lengths[idx])
        if self.augment:
            active = np.abs(feat[:length]) > 1e-4
            feat[:length] += (np.random.randn(length, feat.shape[1]).astype(np.float32) * 0.008) * active
            feat[:length] *= np.random.uniform(0.92, 1.08)
        return feat[:length], length, self.targets[idx], int(self.target_lengths[idx])


def _best_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_continuous_v2(
    data_path: Path = BACKEND_DIR / "data" / "frame_sequences_v1.npz",
    vocab_path: Path = BACKEND_DIR / "data" / "frame_vocab_v1.json",
    output_checkpoint: Path = BACKEND_DIR / "models" / "frame_bilstm_ctc_v2.pt",
    output_history: Path = BACKEND_DIR / "models" / "frame_training_history_v2.json",
    output_report: Path = BACKEND_DIR / "models" / "frame_evaluation_v2.json",
    epochs: int = 90,
    batch_size: int = 16,
    lr: float = 2.0e-3,
    patience: int = 25,
    seed: int = 42,
) -> Dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = _best_device()
    vocab: List[str] = json.loads(vocab_path.read_text(encoding="utf-8"))
    num_classes = len(vocab) + 1

    train_ds = SignerSplitCTCDataset(data_path, {"1", "2", "3", "4", "5"}, augment=True)
    val_ds = SignerSplitCTCDataset(data_path, {"6"}, augment=False)
    test_ds = SignerSplitCTCDataset(data_path, {"7"}, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    model = BiLSTMCTCV2(input_size=126, hidden_size=192, num_layers=2, num_classes=num_classes, dropout=0.3).to(device)
    with torch.no_grad():
        model.classifier.bias.fill_(0.0)
        model.classifier.bias[0] = 1.5

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    best_val_wer = float("inf")
    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    history = {"train_loss": [], "val_loss": [], "val_exact_pct": [], "val_wer": []}

    print(f"[Model D: Continuous v2] Training on {device} | train={len(train_ds)} (groups 1..5), val={len(val_ds)} (group 6), test={len(test_ds)} (group 7)")

    for ep in range(epochs):
        model.train()
        tr_loss, n_tr = 0.0, 0
        for x, x_lens, targets, y_lens in train_loader:
            x, x_lens, targets, y_lens = x.to(device), x_lens.to(device), targets.to(device), y_lens.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, x_lens)
            log_probs = logits.log_softmax(-1).transpose(0, 1)
            loss = loss_fn(log_probs, targets, x_lens, y_lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            tr_loss += loss.item() * x.size(0)
            n_tr += x.size(0)
        tr_loss /= max(n_tr, 1)

        model.eval()
        va_loss, n_va = 0.0, 0
        with torch.no_grad():
            for x, x_lens, targets, y_lens in val_loader:
                x, x_lens, targets, y_lens = x.to(device), x_lens.to(device), targets.to(device), y_lens.to(device)
                logits = model(x, x_lens)
                log_probs = logits.log_softmax(-1).transpose(0, 1)
                loss = loss_fn(log_probs, targets, x_lens, y_lens)
                va_loss += loss.item() * x.size(0)
                n_va += x.size(0)
        va_loss /= max(n_va, 1)
        scheduler.step()

        val_m = evaluate_model_detailed(model, val_loader, vocab, device)
        val_wer = val_m["word_error_rate_pct"]
        val_exact = val_m["exact_match_pct"]

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["val_exact_pct"].append(val_exact)
        history["val_wer"].append(val_wer)

        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"  Epoch {ep+1:02d}/{epochs} | train_loss={tr_loss:.4f} | val_loss={va_loss:.4f} | val_WER={val_wer:.1f}% | val_Exact={val_exact:.1f}%")

        # Prefer lowest WER (break ties with val_loss)
        if val_wer < best_val_wer or (val_wer == best_val_wer and va_loss < best_val_loss):
            best_val_wer = min(best_val_wer, val_wer)
            best_val_loss = min(best_val_loss, va_loss)
            best_epoch = ep + 1
            no_improve = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "vocab": vocab,
                    "input_size": 126,
                    "hidden_size": 192,
                    "num_layers": 2,
                    "num_classes": num_classes,
                    "architecture": "BiLSTMCTCV2",
                    "feature_config": get_feature_config("hand_126_scaled_v2").to_dict(),
                    "epoch": int(best_epoch),
                    "val_loss": float(round(va_loss, 4)),
                    "val_exact_pct": float(val_exact),
                    "val_wer": float(val_wer),
                },
                output_checkpoint,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {ep+1} (best_val_WER={best_val_wer:.1f}%)")
                break

    output_history.write_text(json.dumps(history, indent=2), encoding="utf-8")

    ckpt = torch.load(output_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_metrics = evaluate_model_detailed(model, test_loader, vocab, device)
    output_report.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")

    register_model(
        model_key="continuous_v2",
        model_name="Continuous ISL Frame BiLSTM-CTCV2 (Group-Split + Velocity)",
        model_version="v2",
        task_type="continuous",
        training_dataset=str(data_path),
        input_feature_size=126,
        vocab_size=len(vocab),
        architecture="BiLSTMCTCV2(input=126->252 scaled+vel, hidden=192, layers=2)",
        checkpoint_path=output_checkpoint,
        vocab_path=vocab_path,
        feature_config=get_feature_config("hand_126_scaled_v2").to_dict(),
        val_metrics={
            "best_epoch": best_epoch,
            "val_wer": best_val_wer,
            "val_loss": best_val_loss,
        },
        test_metrics=test_metrics,
    )
    print(f"✔ [Model D: Continuous v2] Held-out Group 7 Test WER={test_metrics['word_error_rate_pct']}%, Exact={test_metrics['exact_match_pct']}%, Distinct={test_metrics['distinct_tokens_predicted']}")
    return test_metrics


def main():
    parser = argparse.ArgumentParser(description="Train Model D v2 Continuous ISL BiLSTM-CTCV2")
    parser.add_argument("--epochs", type=int, default=90)
    args = parser.parse_args()
    train_continuous_v2(epochs=args.epochs)


if __name__ == "__main__":
    main()
