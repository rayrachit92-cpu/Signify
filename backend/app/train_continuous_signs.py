"""
train_continuous_signs.py
=========================
Model D: Continuous ISL Sentence/Gloss Recognition (BiLSTM-CTC).
Trains on `backend/data/frame_sequences_v1.npz` & `frame_vocab_v1.json` (sentence-held-out split),
reloads the best validation checkpoint, computes WER / Exact Match / Edit Distance,
saves `backend/models/frame_bilstm_ctc_v1.pt`, and registers it in Model Registry.
Preserves original baseline `isl_bilstm_ctc.pt` untouched.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from .cv_pipeline import get_feature_config
from .model_registry import register_model
from .train_frame_model import train_frame_model

BACKEND_DIR = Path(__file__).resolve().parents[1]


def train_continuous_signs(
    data_path: Path = BACKEND_DIR / "data" / "frame_sequences_v1.npz",
    vocab_path: Path = BACKEND_DIR / "data" / "frame_vocab_v1.json",
    output_checkpoint: Path = BACKEND_DIR / "models" / "frame_bilstm_ctc_v1.pt",
    output_history: Path = BACKEND_DIR / "models" / "frame_training_history_v1.json",
    output_report: Path = BACKEND_DIR / "models" / "frame_evaluation_v1.json",
    epochs: int = 80,
    batch_size: int = 16,
    lr: float = 1.2e-3,
    patience: int = 25,
    seed: int = 42,
) -> Dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    metrics = train_frame_model(
        data_path=data_path,
        vocab_path=vocab_path,
        output_checkpoint=output_checkpoint,
        output_history=output_history,
        output_report=output_report,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        patience=patience,
    )

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    history = json.loads(output_history.read_text(encoding="utf-8")) if output_history.exists() else {}
    ckpt = torch.load(output_checkpoint, map_location="cpu", weights_only=True)

    register_model(
        model_key="continuous_v1",
        model_name="Continuous ISL Frame BiLSTM-CTC v1",
        model_version="v1",
        task_type="continuous",
        training_dataset=str(data_path),
        input_feature_size=126,
        vocab_size=len(vocab),
        architecture="BiLSTMCTC(input=126, hidden=128, layers=2)",
        checkpoint_path=output_checkpoint,
        vocab_path=vocab_path,
        feature_config=get_feature_config("hand_126_v1").to_dict(),
        val_metrics={
            "best_epoch": ckpt.get("epoch"),
            "val_loss": ckpt.get("val_loss"),
            "val_exact_pct": ckpt.get("val_exact_pct"),
            "val_wer": ckpt.get("val_wer"),
            "min_val_loss_history": min(history["val_loss"]) if history.get("val_loss") else None,
        },
        test_metrics=metrics,
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train Model D: Continuous ISL Frame BiLSTM-CTC")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--patience", type=int, default=25)
    args = parser.parse_args()
    train_continuous_signs(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
