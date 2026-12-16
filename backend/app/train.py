import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from .model import BiLSTMCTC
from .decoding import ctc_greedy_decode


class CTCDataset(Dataset):
    def __init__(self, path, split, augment=False):
        data = np.load(path)

        self.features = data["features"].astype(np.float32)
        self.input_lengths = data["input_lengths"].astype(np.int64)
        flat_targets = data["targets"].astype(np.int64)
        self.target_lengths = data["target_lengths"].astype(np.int64)
        self.splits = data["splits"].astype(str)
        self.augment = augment

        n = len(self.features)

        if not (
            len(self.input_lengths) == n
            and len(self.target_lengths) == n
            and len(self.splits) == n
        ):
            raise ValueError(
                "Features, input lengths, target lengths, "
                "and splits must have the same number of samples."
            )

        if self.features.ndim != 3 or self.features.shape[-1] != 126:
            raise ValueError(
                f"Expected features shaped (N, T, 126), "
                f"got {self.features.shape}"
            )

        if np.any(self.input_lengths <= 0):
            raise ValueError("Input lengths must be positive.")

        if np.any(self.target_lengths < 0):
            raise ValueError("Target lengths cannot be negative.")

        offsets = np.concatenate(([0], np.cumsum(self.target_lengths)))

        if offsets[-1] != len(flat_targets):
            raise ValueError(
                f"Target lengths sum to {offsets[-1]}, "
                f"but targets contains {len(flat_targets)} entries."
            )

        target_sequences = [
            flat_targets[offsets[i]:offsets[i + 1]]
            for i in range(n)
        ]

        mask = self.splits == split
        indices = np.flatnonzero(mask)

        self.features = self.features[indices]
        self.input_lengths = self.input_lengths[indices]
        self.target_lengths = self.target_lengths[indices]
        self.targets = [target_sequences[i] for i in indices]

        if len(self.features) == 0:
            raise ValueError(
                f"No samples found for split '{split}'. "
                "Check data/isl_ctc.npz."
            )

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        feat = self.features[index].copy()
        length = int(self.input_lengths[index])
        
        # Real-time data augmentation during training to prevent class memorization
        if self.augment:
            # 1. Subtle Gaussian noise to landmark coordinates
            noise = np.random.randn(*feat[:length].shape).astype(np.float32) * 0.006
            feat[:length] += noise
            # 2. Subtle spatial scale variation (+/- 4%)
            scale = np.random.uniform(0.96, 1.04)
            feat[:length] *= scale

        return (
            feat[:length],
            length,
            self.targets[index],
            int(self.target_lengths[index]),
        )


def collate(batch):
    xs, x_lens, ys, y_lens = zip(*batch)

    max_t = max(x.shape[0] for x in xs)

    x_pad = np.zeros(
        (len(xs), max_t, 126),
        dtype=np.float32
    )

    for i, x in enumerate(xs):
        x_pad[i, :len(x)] = x

    targets = np.concatenate([
        y[:length] for y, length in zip(ys, y_lens)
    ]).astype(np.int64)

    return (
        torch.from_numpy(x_pad),
        torch.tensor(x_lens, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
        torch.tensor(y_lens, dtype=torch.long),
    )


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_samples = 0

    with torch.set_grad_enabled(training):
        for x, x_lens, targets, y_lens in loader:
            x = x.to(device)
            x_lens = x_lens.to(device)
            targets = targets.to(device)
            y_lens = y_lens.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(x, x_lens)

            # CTC expects shape (time, batch, classes).
            log_probs = logits.log_softmax(-1).transpose(0, 1)

            loss = loss_fn(
                log_probs,
                targets,
                x_lens,
                y_lens
            )

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0
                )
                optimizer.step()

            batch_size = x.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / max(total_samples, 1)


def evaluate_metrics(model, loader, vocab, device):
    """Compute exact matches and token accuracy on a loader."""
    model.eval()
    exact_matches = 0
    total_samples = 0
    predictions_counter = {}

    with torch.inference_mode():
        for x, x_lens, targets, y_lens in loader:
            x = x.to(device)
            logits = model(x, x_lens)
            frame_ids = logits.argmax(dim=-1).cpu().numpy()
            target_arr = targets.numpy()
            y_arr = y_lens.numpy()
            offset = 0

            for i, ylen in enumerate(y_arr):
                ref = [vocab[int(t) - 1] for t in target_arr[offset:offset + ylen]]
                offset += ylen
                hyp = ctc_greedy_decode(frame_ids[i, :int(x_lens[i])], vocab)
                
                hyp_str = " ".join(hyp)
                predictions_counter[hyp_str] = predictions_counter.get(hyp_str, 0) + 1

                if ref == hyp:
                    exact_matches += 1
                total_samples += 1

    exact_pct = (exact_matches / total_samples * 100) if total_samples else 0.0
    return exact_pct, predictions_counter


def main():
    parser = argparse.ArgumentParser(description="Train the SignBridge ISL BiLSTM-CTC model")
    parser.add_argument("--data", default="data/isl_ctc.npz")
    parser.add_argument("--vocab", default="data/vocab.json")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--patience", type=int, default=35, help="Early stopping patience")
    args = parser.parse_args()

    data_path = Path(args.data)
    vocab_path = Path(args.vocab)

    if not data_path.exists() or not vocab_path.exists():
        raise SystemExit("Dataset or vocabulary is missing.")

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))

    train_ds = CTCDataset(data_path, "train", augment=True)
    val_ds = CTCDataset(data_path, "val", augment=False)
    test_ds = CTCDataset(data_path, "test", augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("  SignBridge AI - Indian Sign Language Model Training")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Training samples   : {len(train_ds)}")
    print(f"Validation samples : {len(val_ds)}")
    print(f"Test samples       : {len(test_ds)}")
    print(f"Vocabulary size    : {len(vocab)} classes (+1 CTC blank)")
    print(f"Epochs             : {args.epochs}")
    print(f"Batch size         : {args.batch_size}")
    print("=" * 60)

    model = BiLSTMCTC(input_size=126, hidden_size=128, num_layers=2, num_classes=len(vocab) + 1).to(device)

    # *** CRITICAL FIX: Initialize CTC blank prior ***
    # Setting blank bias to +2.5 forces model to default to BLANK instead of
    # collapsing to the most frequent training token ("YOU") when uncertain.
    with torch.no_grad():
        model.classifier.bias.fill_(0.0)
        model.classifier.bias[0] = 2.5
    print("✔ Initialized CTC blank prior (bias[0] = 2.5) to prevent class collapse.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    output_dir = Path("models")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "isl_bilstm_ctc.pt"
    history_path = output_dir / "training_history.json"
    plot_path = output_dir / "training_loss.png"

    best_val_loss = float("inf")
    best_exact = 0.0
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": [], "val_exact_pct": []}

    for epoch in range(args.epochs):
        train_loss = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss = run_epoch(model, val_loader, loss_fn, device)
        scheduler.step()

        # Evaluate exact match periodically
        val_exact, preds = evaluate_metrics(model, val_loader, vocab, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_exact_pct"].append(val_exact)

        print(
            f"Epoch {epoch + 1:03d}/{args.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Exact: {val_exact:.1f}% | LR: {scheduler.get_last_lr()[0]:.6f}"
        )

        # Checkpoint if validation improves
        improved = False
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            improved = True
        if val_exact > best_exact:
            best_exact = val_exact
            improved = True

        if improved:
            epochs_no_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  --> Checkpoint saved: {checkpoint_path} (Val Loss: {val_loss:.4f}, Exact: {val_exact:.1f}%)")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping triggered at epoch {epoch + 1}.")
                break

    # Save training history
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"✔ Training history saved to {history_path}")

    # Generate loss curve plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(9, 5))
        plt.plot(history["train_loss"], label="Train CTC Loss", color="#6df0c2", linewidth=2)
        plt.plot(history["val_loss"], label="Val CTC Loss", color="#ffcf70", linewidth=2)
        plt.title("SignBridge AI — BiLSTM-CTC Training Loss", fontsize=14, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("CTC Loss")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend(fontsize=12)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"✔ Loss plot saved to {plot_path}")
    except Exception as e:
        print(f"Could not generate plot: {e}")

    # Evaluate on unseen test set
    test_exact, test_preds = evaluate_metrics(model, test_loader, vocab, device)
    print("\n" + "=" * 60)
    print(f"  FINAL TEST SET EVALUATION (Unseen Data, N={len(test_ds)})")
    print(f"  Exact Sequence Match: {test_exact:.1f}%")
    print(f"  Distinct Predictions: {len(test_preds)} classes predicted")
    print("=" * 60)


if __name__ == "__main__":
    main()
