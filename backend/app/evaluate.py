import json
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from .model import BiLSTMCTC
from .train import CTCDataset, collate
from .decoding import ctc_greedy_decode


def edit_distance(reference, hypothesis):
    """Levenshtein distance between two token sequences."""
    previous = list(range(len(hypothesis) + 1))

    for i, ref_token in enumerate(reference, start=1):
        current = [i]

        for j, hyp_token in enumerate(hypothesis, start=1):
            cost = 0 if ref_token == hyp_token else 1
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + cost,
                )
            )

        previous = current

    return previous[-1]


def evaluate_split(model, loader, vocab, device, split_name):
    total_edits = 0
    total_ref_tokens = 0
    exact_matches = 0
    total_samples = 0
    sample_preds = []
    all_hypotheses = []

    with torch.inference_mode():
        for x, x_lens, targets, y_lens in loader:
            x = x.to(device)
            logits = model(x, x_lens)
            frame_ids = logits.argmax(dim=-1).cpu().numpy()
            target_arr = targets.numpy()
            y_arr = y_lens.numpy()
            offset = 0

            for i, ylen in enumerate(y_arr):
                ref = [
                    vocab[int(t) - 1]
                    for t in target_arr[offset:offset + ylen]
                    if 1 <= int(t) <= len(vocab)
                ]
                offset += ylen

                valid_frames = int(x_lens[i])
                pred_frames = frame_ids[i, :valid_frames]
                hyp = ctc_greedy_decode(pred_frames, vocab)

                distance = edit_distance(ref, hyp)
                total_edits += distance
                total_ref_tokens += len(ref)
                if ref == hyp:
                    exact_matches += 1
                total_samples += 1

                hyp_str = " ".join(hyp) if hyp else "[BLANK]"
                ref_str = " ".join(ref)
                all_hypotheses.append(hyp_str)

                if len(sample_preds) < 6:
                    sample_preds.append((ref_str, hyp_str))

    wer = total_edits / max(total_ref_tokens, 1)
    exact_pct = exact_matches / max(total_samples, 1) * 100
    pred_counts = Counter(all_hypotheses)

    return {
        "split": split_name,
        "samples": total_samples,
        "wer": wer,
        "exact_pct": exact_pct,
        "exact_matches": exact_matches,
        "sample_preds": sample_preds,
        "top_preds": pred_counts.most_common(8),
        "distinct_preds": len(pred_counts),
    }


def main():
    base_dir = Path(__file__).resolve().parents[1]
    data_path = base_dir / "data" / "isl_ctc.npz"
    vocab_path = base_dir / "data" / "vocab.json"
    checkpoint = base_dir / "models" / "isl_bilstm_ctc.pt"
    report_path = base_dir / "models" / "evaluation_report.txt"

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    device = torch.device("cpu")

    model = BiLSTMCTC(num_classes=len(vocab) + 1).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    # Zero-input bias check
    bias = model.classifier.bias.data
    you_idx = vocab.index("YOU") + 1
    blank_bias = bias[0].item()
    you_bias = bias[you_idx].item()

    lines = []
    lines.append("=" * 60)
    lines.append("  SignBridge AI – Comprehensive Model Evaluation Report")
    lines.append("=" * 60)
    lines.append(f"Model Architecture  : BiLSTM-CTC (input=126, hidden=128, layers=2)")
    lines.append(f"Output Classes      : {len(vocab) + 1} ({len(vocab)} tokens + 1 CTC blank)")
    lines.append(f"Trained Checkpoint  : {checkpoint}")
    lines.append(f"Blank Bias (idx 0)  : {blank_bias:.4f}")
    lines.append(f"YOU Bias (idx {you_idx})  : {you_bias:.4f}")
    lines.append(f"Blank > YOU Bias?   : {blank_bias > you_bias} (prevents phantom YOU on empty input)")
    lines.append("=" * 60)

    for split in ("val", "test", "train"):
        dataset = CTCDataset(data_path, split, augment=False)
        loader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate)
        res = evaluate_split(model, loader, vocab, device, split.upper())

        lines.append(f"\n--- {res['split']} SET EVALUATION (N={res['samples']}) ---")
        lines.append(f"Word Error Rate (WER) : {res['wer']:.4f} ({res['wer'] * 100:.2f}%)")
        lines.append(f"Exact Sequence Match  : {res['exact_pct']:.2f}% ({res['exact_matches']}/{res['samples']})")
        lines.append(f"Distinct Predictions  : {res['distinct_preds']} unique phrases predicted")
        lines.append("\nSample Predictions:")
        for i, (ref, hyp) in enumerate(res['sample_preds'], 1):
            lines.append(f"  [{i}] Expected : {ref}")
            lines.append(f"      Predicted: {hyp}")
        lines.append("\nTop Predicted Classes:")
        for pred, count in res['top_preds']:
            lines.append(f"  {pred:30s} : {count} ({count/res['samples']*100:.1f}%)")

    lines.append("\n" + "=" * 60)
    lines.append("Note: Evaluation performed on continuous sequence recognition using CTC.")
    lines.append("=" * 60)

    report_text = "\n".join(lines)
    print(report_text)
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\n✔ Evaluation report saved to {report_path}")


if __name__ == "__main__":
    main()
