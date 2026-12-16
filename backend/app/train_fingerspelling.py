"""
train_fingerspelling.py
=======================
Model B: Continuous ISL Fingerspelling Sequence Recognition (BiLSTM-CTC).
Trains on `datasets/processed/fingerspelling/fingerspelling_v1.npz` using
official signer splits (`signer_split.csv`) so test evaluation is signer-independent.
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
from torch.utils.data import DataLoader

from .cv_pipeline import get_feature_config
from .decoding import ctc_greedy_decode
from .model import BiLSTMCTC
from .model_registry import register_model
from .train import CTCDataset, collate
from .train_frame_model import compute_levenshtein_wer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"


def _best_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def evaluate_fingerspelling_split(
    model: nn.Module,
    loader: DataLoader,
    vocab: List[str],
    device: torch.device,
) -> Dict:
    model.eval()
    refs: List[List[str]] = []
    hyps: List[List[str]] = []
    exact_words = 0
    total = 0
    char_freq: Counter = Counter()

    with torch.inference_mode():
        for x, x_lens, targets, y_lens in loader:
            logits = model(x.to(device), x_lens)
            frame_ids = logits.argmax(dim=-1).cpu().numpy()
            target_arr = targets.numpy()
            y_arr = y_lens.numpy()
            offset = 0
            for i, ylen in enumerate(y_arr):
                ref = [vocab[int(t) - 1] for t in target_arr[offset : offset + ylen] if 1 <= int(t) <= len(vocab)]
                offset += ylen
                hyp = ctc_greedy_decode(frame_ids[i, : int(x_lens[i])], vocab)
                refs.append(ref)
                hyps.append(hyp)
                for ch in hyp:
                    char_freq[ch] += 1
                if ref == hyp:
                    exact_words += 1
                total += 1

    cer, total_char_errs, total_ref_chars = compute_levenshtein_wer(refs, hyps)
    word_acc = exact_words / max(total, 1) * 100.0
    mean_edit = total_char_errs / max(total, 1)
    samples_preview = [
        {"expected": "".join(r), "predicted": "".join(h) or "[BLANK]"}
        for r, h in zip(refs[:8], hyps[:8])
    ]
    return {
        "total_samples": total,
        "word_exact_match_pct": round(word_acc, 2),
        "character_error_rate_pct": round(cer, 2),
        "mean_char_edit_distance": round(mean_edit, 2),
        "total_char_errors": int(total_char_errs),
        "total_ref_chars": int(total_ref_chars),
        "distinct_chars_predicted": len(char_freq),
        "top_10_predicted_chars": char_freq.most_common(10),
        "samples_preview": samples_preview,
    }


def train_fingerspelling_model(
    data_path: Path = PROJECT_ROOT / "datasets" / "processed" / "fingerspelling" / "fingerspelling_v1.npz",
    vocab_path: Path = PROJECT_ROOT / "datasets" / "processed" / "fingerspelling" / "fingerspelling_vocab_v1.json",
    output_checkpoint: Path = BACKEND_DIR / "models" / "fingerspelling_bilstm_ctc_v1.pt",
    output_history: Path = BACKEND_DIR / "models" / "fingerspelling_training_history_v1.json",
    output_report: Path = BACKEND_DIR / "models" / "fingerspelling_evaluation_v1.json",
    epochs: int = 80,
    batch_size: int = 16,
    lr: float = 1.5e-3,
    patience: int = 20,
    seed: int = 42,
) -> Dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = _best_device()
    vocab: List[str] = json.loads(vocab_path.read_text(encoding="utf-8"))
    num_classes = len(vocab) + 1  # 0 is CTC blank
    npz = np.load(data_path)
    feat_cfg = (
        json.loads(str(npz["feature_config"][0]))
        if "feature_config" in npz
        else get_feature_config("hand_126_scaled_v2").to_dict()
    )

    train_ds = CTCDataset(data_path, "train", augment=True)
    val_ds = CTCDataset(data_path, "val", augment=False)
    test_ds = CTCDataset(data_path, "test", augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    model = BiLSTMCTC(input_size=126, hidden_size=192, num_layers=2, num_classes=num_classes).to(device)
    with torch.no_grad():
        model.classifier.bias.fill_(0.0)
        model.classifier.bias[0] = 2.0

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    best_val_cer = float("inf")
    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    history = {"train_loss": [], "val_loss": [], "val_cer": [], "val_word_acc": []}

    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Model B: Fingerspelling] Training on {device} | train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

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

        va_metrics = evaluate_fingerspelling_split(model, val_loader, vocab, device)
        va_cer = va_metrics["character_error_rate_pct"]

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["val_cer"].append(va_cer)
        history["val_word_acc"].append(va_metrics["word_exact_match_pct"])

        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"  Epoch {ep+1:02d}/{epochs} | train_loss={tr_loss:.4f} | val_loss={va_loss:.4f} | val_CER={va_cer:.1f}%")

        if va_cer < best_val_cer or (va_cer == best_val_cer and va_loss < best_val_loss):
            best_val_cer = min(best_val_cer, va_cer)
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
                    "feature_config": feat_cfg,
                    "best_epoch": int(best_epoch),
                    "best_val_cer": float(best_val_cer),
                },
                output_checkpoint,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {ep+1} (best_val_CER={best_val_cer:.2f}%)")
                break

    output_history.write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Reload best validation checkpoint
    ckpt = torch.load(output_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_metrics = evaluate_fingerspelling_split(model, test_loader, vocab, device)

    report = {
        "model_key": "fingerspelling_v1",
        "model_type": "BiLSTMCTC(hidden=192, layers=2)",
        "vocab_size": len(vocab),
        "input_features": 126,
        "feature_config": feat_cfg,
        "best_epoch": best_epoch,
        "best_val_cer": best_val_cer,
        **test_metrics,
    }
    output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    register_model(
        model_key="fingerspelling_v1",
        model_name="ISL Continuous Fingerspelling BiLSTM-CTC v1",
        model_version="v1",
        task_type="fingerspelling",
        training_dataset=str(data_path),
        input_feature_size=126,
        vocab_size=len(vocab),
        architecture="BiLSTMCTC(input=126, hidden=192, layers=2)",
        checkpoint_path=output_checkpoint,
        vocab_path=vocab_path,
        feature_config=feat_cfg,
        val_metrics={"best_val_cer": best_val_cer, "best_epoch": best_epoch},
        test_metrics={
            "character_error_rate_pct": report["character_error_rate_pct"],
            "word_exact_match_pct": report["word_exact_match_pct"],
            "total_test_samples": report["total_samples"],
        },
    )
    print(f"✔ [Model B: Fingerspelling] Test CER={report['character_error_rate_pct']}%, WordAcc={report['word_exact_match_pct']}%")
    return report


def main():
    parser = argparse.ArgumentParser(description="Train Model B: Continuous Fingerspelling BiLSTM-CTC")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    args = parser.parse_args()
    train_fingerspelling_model(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
