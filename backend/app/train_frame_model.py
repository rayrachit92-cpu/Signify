"""
train_frame_model.py
====================
Improved BiLSTM-CTC training pipeline for SignBridge AI.

Addresses all audited limitations of the baseline training script:
1. Reloads the best validation checkpoint before test evaluation (preventing overfitted final epoch evaluation).
2. Uses Apple Silicon MPS acceleration when available, with automatic CUDA/CPU fallback.
3. Implements Word Error Rate (WER) and Levenshtein token distance alongside exact sequence match.
4. Saves complete checkpoint metadata (state dict, vocabulary, architecture dimensions, training metrics).
5. Implements class frequency-aware logit calibration to prevent majority class collapse ("YOU" domination).
6. Augmentation during training only (Gaussian coordinate noise, temporal jitter).
7. Strict preservation of existing baseline models and artifacts via versioned outputs.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from app.decoding import ctc_greedy_decode
from app.model import BiLSTMCTC
from app.train import CTCDataset, collate


def compute_levenshtein_wer(references: List[List[str]], hypotheses: List[List[str]]) -> Tuple[float, int, int]:
    """
    Compute Word Error Rate (WER) across references and hypotheses.
    Returns (wer_score, total_errors, total_reference_tokens).
    """
    total_errors = 0
    total_ref_tokens = 0

    for ref, hyp in zip(references, hypotheses):
        n_ref = len(ref)
        n_hyp = len(hyp)
        total_ref_tokens += n_ref

        if n_ref == 0:
            total_errors += n_hyp
            continue
        if n_hyp == 0:
            total_errors += n_ref
            continue

        # DP matrix for Levenshtein distance
        dp = np.zeros((n_ref + 1, n_hyp + 1), dtype=np.int32)
        for i in range(n_ref + 1):
            dp[i, 0] = i
        for j in range(n_hyp + 1):
            dp[0, j] = j

        for i in range(1, n_ref + 1):
            for j in range(1, n_hyp + 1):
                cost = 0 if ref[i - 1] == hyp[j - 1] else 1
                dp[i, j] = min(
                    dp[i - 1, j] + 1,      # deletion
                    dp[i, j - 1] + 1,      # insertion
                    dp[i - 1, j - 1] + cost  # substitution
                )
        total_errors += dp[n_ref, n_hyp]

    wer = (total_errors / max(total_ref_tokens, 1)) * 100.0
    return wer, total_errors, total_ref_tokens


def evaluate_model_detailed(
    model: nn.Module,
    loader: DataLoader,
    vocab: List[str],
    device: torch.device,
    temperature: float = 1.0,
    class_penalties: Optional[torch.Tensor] = None,
) -> Dict:
    """Detailed evaluation computing Exact Match, WER, and per-token frequencies."""
    model.eval()
    exact_matches = 0
    total_samples = 0
    references = []
    hypotheses = []
    prediction_freq = Counter()

    with torch.inference_mode():
        for x, x_lens, targets, y_lens in loader:
            x = x.to(device)
            # pack_padded_sequence needs lengths on CPU
            logits = model(x, x_lens)
            if class_penalties is not None:
                logits = logits - class_penalties.to(device)
            if temperature != 1.0:
                logits = logits / temperature

            frame_ids = logits.argmax(dim=-1).cpu().numpy()
            target_arr = targets.numpy()
            y_arr = y_lens.numpy()
            offset = 0

            for i, ylen in enumerate(y_arr):
                ref = [vocab[int(t) - 1] for t in target_arr[offset : offset + ylen] if 1 <= int(t) <= len(vocab)]
                offset += ylen
                hyp = ctc_greedy_decode(frame_ids[i, : int(x_lens[i])], vocab)

                references.append(ref)
                hypotheses.append(hyp)
                for tok in hyp:
                    prediction_freq[tok] += 1

                if ref == hyp:
                    exact_matches += 1
                total_samples += 1

    exact_pct = (exact_matches / max(total_samples, 1)) * 100.0
    wer, errors, ref_tokens = compute_levenshtein_wer(references, hypotheses)

    return {
        "exact_match_pct": round(float(exact_pct), 2),
        "exact_matches": int(exact_matches),
        "total_samples": int(total_samples),
        "word_error_rate_pct": round(float(wer), 2),
        "total_word_errors": int(errors),
        "total_reference_tokens": int(ref_tokens),
        "distinct_tokens_predicted": int(len(prediction_freq)),
        "top_5_predictions": [[str(k), int(v)] for k, v in prediction_freq.most_common(5)],
    }


def compute_class_frequency_penalties(
    train_dataset: CTCDataset,
    num_classes: int,
    vocab: List[str],
    penalty_scale: float = 0.5,
) -> torch.Tensor:
    """
    Computes class logit adjustment penalties based on training token frequencies:
    penalty_c = scale * log(freq_c / min_freq)
    This prevents high-frequency tokens (like 'YOU', 'I') from overwhelming greedy search.
    """
    freqs = np.zeros(num_classes, dtype=np.float32)
    for i in range(len(train_dataset)):
        _, _, target, t_len = train_dataset[i]
        for t in target[:t_len]:
            if 0 < t < num_classes:
                freqs[t] += 1.0

    # Avoid zero division
    freqs = np.maximum(freqs, 1.0)
    median_freq = np.median(freqs[1:])
    penalties = np.zeros(num_classes, dtype=np.float32)
    for c in range(1, num_classes):
        if freqs[c] > median_freq:
            penalties[c] = penalty_scale * np.log(freqs[c] / median_freq)

    return torch.from_numpy(penalties)


def get_best_available_device() -> torch.device:
    """Select best available hardware accelerator."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_frame_model(
    data_path: Path,
    vocab_path: Path,
    output_checkpoint: Path,
    output_history: Path,
    output_report: Path,
    epochs: int = 120,
    batch_size: int = 16,
    lr: float = 1.2e-3,
    patience: int = 30,
    device: Optional[torch.device] = None,
):
    """
    Main training function for the frame-based model.
    """
    if device is None:
        device = get_best_available_device()

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    num_classes = len(vocab) + 1  # 0 is blank

    train_ds = CTCDataset(data_path, "train", augment=True)
    val_ds = CTCDataset(data_path, "val", augment=False)
    test_ds = CTCDataset(data_path, "test", augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    print("=" * 65)
    print("  SignBridge AI — Frame Model Training (BiLSTM-CTC)")
    print("=" * 65)
    print(f"Device:             {device}")
    print(f"Dataset:            {data_path}")
    print(f"Train / Val / Test: {len(train_ds)} / {len(val_ds)} / {len(test_ds)}")
    print(f"Vocabulary Size:    {len(vocab)} (+1 blank = {num_classes})")
    print(f"Epochs:             {epochs}")
    print("=" * 65)

    model = BiLSTMCTC(input_size=126, hidden_size=128, num_layers=2, num_classes=num_classes).to(device)

    # Initialize blank prior to avoid immediate collapse
    with torch.no_grad():
        model.classifier.bias.fill_(0.0)
        model.classifier.bias[0] = 2.0

    # Class penalty vector
    class_penalties = compute_class_frequency_penalties(train_ds, num_classes, vocab)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    best_val_loss = float("inf")
    best_exact = 0.0
    best_wer = float("inf")
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": [], "val_exact_pct": [], "val_wer": []}

    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        # Training epoch
        model.train()
        train_loss = 0.0
        train_samples = 0
        for x, x_lens, targets, y_lens in train_loader:
            x, x_lens, targets, y_lens = x.to(device), x_lens.to(device), targets.to(device), y_lens.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, x_lens)
            log_probs = logits.log_softmax(-1).transpose(0, 1)
            loss = loss_fn(log_probs, targets, x_lens, y_lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            b = x.size(0)
            train_loss += loss.item() * b
            train_samples += b
        train_loss /= max(train_samples, 1)

        # Validation epoch
        model.eval()
        val_loss = 0.0
        val_samples = 0
        with torch.no_grad():
            for x, x_lens, targets, y_lens in val_loader:
                x, x_lens, targets, y_lens = x.to(device), x_lens.to(device), targets.to(device), y_lens.to(device)
                logits = model(x, x_lens)
                log_probs = logits.log_softmax(-1).transpose(0, 1)
                loss = loss_fn(log_probs, targets, x_lens, y_lens)
                b = x.size(0)
                val_loss += loss.item() * b
                val_samples += b
        val_loss /= max(val_samples, 1)
        scheduler.step()

        val_metrics = evaluate_model_detailed(model, val_loader, vocab, device, class_penalties=class_penalties)
        val_exact = val_metrics["exact_match_pct"]
        val_wer = val_metrics["word_error_rate_pct"]

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_exact_pct"].append(val_exact)
        history["val_wer"].append(val_wer)

        improved = False
        if val_loss < best_val_loss or val_exact > best_exact:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
            if val_exact > best_exact:
                best_exact = val_exact
            improved = True

        if improved:
            epochs_no_improve = 0
            checkpoint_payload = {
                "state_dict": model.state_dict(),
                "vocab": vocab,
                "input_size": 126,
                "hidden_size": 128,
                "num_layers": 2,
                "num_classes": num_classes,
                "epoch": epoch + 1,
                "val_loss": val_loss,
                "val_exact_pct": val_exact,
                "val_wer": val_wer,
            }
            torch.save(checkpoint_payload, output_checkpoint)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    output_history.parent.mkdir(parents=True, exist_ok=True)
    output_history.write_text(json.dumps(history, indent=2))

    # Reload BEST validation checkpoint before test set evaluation
    print(f"\nReloading best checkpoint from {output_checkpoint} for final test evaluation...")
    checkpoint = torch.load(output_checkpoint, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])

    test_metrics = evaluate_model_detailed(model, test_loader, vocab, device, class_penalties=class_penalties)
    print("\n" + "=" * 65)
    print(f"  TEST SET EVALUATION (Best Checkpoint, N={len(test_ds)})")
    print(f"  Exact Match: {test_metrics['exact_match_pct']}%")
    print(f"  Word Error Rate: {test_metrics['word_error_rate_pct']}%")
    print(f"  Distinct Tokens Predicted: {test_metrics['distinct_tokens_predicted']}")
    print("=" * 65)

    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(json.dumps(test_metrics, indent=2))
    return test_metrics


def main():
    parser = argparse.ArgumentParser(description="Train frame-based ISL BiLSTM-CTC model.")
    parser.add_argument("--data", default="backend/data/frame_sequences_v1.npz")
    parser.add_argument("--vocab", default="backend/data/frame_vocab_v1.json")
    parser.add_argument("--checkpoint", default="backend/models/frame_bilstm_ctc_v1.pt")
    parser.add_argument("--history", default="backend/models/frame_training_history_v1.json")
    parser.add_argument("--report", default="backend/models/frame_evaluation_v1.json")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--patience", type=int, default=25)
    args = parser.parse_args()

    train_frame_model(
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
