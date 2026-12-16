

import json
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from .model import BiLSTMCTC
from .train import CTCDataset, collate
from .decoding import ctc_greedy_decode


def main():
    with open("data/vocab.json") as f:
        vocab = json.load(f)

    ds = CTCDataset("data/isl_ctc.npz", "train")
    ds = Subset(ds, list(range(min(16, len(ds)))))

    loader = DataLoader(
        ds, batch_size=len(ds), shuffle=False, collate_fn=collate
    )
    x, x_lens, targets, y_lens = next(iter(loader))

    model = BiLSTMCTC(num_classes=len(vocab) + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=False)

    # Train a temporary model on this small subset.
    model.train()
    for step in range(1501):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, x_lens)
        log_probs = logits.log_softmax(-1).transpose(0, 1)
        loss = loss_fn(log_probs, targets, x_lens, y_lens)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        if step % 300 == 0:
            print(f"Step {step:4d} | CTC loss: {loss.item():.4f}")

    model.eval()
    with torch.inference_mode():
        logits = model(x, x_lens)
        probs = logits.softmax(-1)
        predictions = logits.argmax(-1)

    offset = 0
    print("\n=== FINAL COMPARISON ===")

    for i in range(len(x)):
        target_len = int(y_lens[i])
        target_ids = targets[offset:offset + target_len].tolist()
        offset += target_len

        expected = [vocab[t - 1] for t in target_ids]
        length = int(x_lens[i])
        decoded = ctc_greedy_decode(
            predictions[i, :length].tolist(), vocab
        )

        print(f"\nVideo {i + 1}")
        print("Expected :", " ".join(expected))
        print("Predicted:", " ".join(decoded) or "<EMPTY>")

        # Inspect the top class at selected valid frames.
        print("Selected frame predictions:")
        for t in torch.linspace(
            0, length - 1, steps=min(8, length)
        ).long().unique().tolist():
            top_id = int(probs[i, t].argmax())
            top_prob = float(probs[i, t, top_id])
            label = "<BLANK>" if top_id == 0 else vocab[top_id - 1]
            print(f"  frame {t:3d}: {label:15s} {top_prob:.3f}")


if __name__ == "__main__":
    main()
