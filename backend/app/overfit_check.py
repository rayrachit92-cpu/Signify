
import json
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from .model import BiLSTMCTC
from .train import CTCDataset, collate
from .decoding import ctc_greedy_decode


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    with open("data/vocab.json") as f:
        vocab = json.load(f)

    device = torch.device("cpu")

    full_ds = CTCDataset("data/isl_ctc.npz", "train")
    ds = Subset(full_ds, list(range(min(16, len(full_ds)))))

    loader = DataLoader(
        ds,
        batch_size=16,
        shuffle=False,
        collate_fn=collate,
    )

    model = BiLSTMCTC(num_classes=len(vocab) + 1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=False)

    x, x_lens, targets, y_lens = next(iter(loader))
    x = x.to(device)
    x_lens = x_lens.to(device)
    targets = targets.to(device)
    y_lens = y_lens.to(device)

    print("Overfitting diagnostic: 16 training videos")
    print("Input shape:", tuple(x.shape))
    print("Target tokens:", targets.numel())
    print("Initial prediction check...")

    for step in range(1501):
        model.train()
        optimizer.zero_grad()

        logits = model(x, x_lens)
        log_probs = logits.log_softmax(-1).transpose(0, 1)

        loss = loss_fn(log_probs, targets, x_lens, y_lens)

        if not torch.isfinite(loss):
            raise RuntimeError(
                "CTC loss is not finite. Check sequence lengths and labels."
            )

        if step % 100 == 0:
            print(f"Step {step:03d} | CTC loss: {loss.item():.4f}")

        if step == 1500:
            break

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

    model.eval()
    with torch.inference_mode():
        logits = model(x, x_lens)
        predictions = logits.argmax(dim=-1).cpu().numpy()

    offset = 0
    print("\n--- FINAL PREDICTIONS ---")

    for i in range(len(x)):
        target_length = int(y_lens[i])
        reference_ids = targets[offset:offset + target_length].cpu().tolist()
        offset += target_length

        reference = [vocab[t - 1] for t in reference_ids]
        predicted = ctc_greedy_decode(
            predictions[i, :int(x_lens[i])], vocab
        )

        print(f"\nVideo {i + 1}")
        print("Expected :", " ".join(reference))
        print("Predicted:", " ".join(predicted))


if __name__ == "__main__":
    main()

