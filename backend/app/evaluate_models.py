"""
evaluate_models.py
==================
Unified held-out test evaluation harness across all trained SIGNIFY models
(Model A: Alphabet, Model B: Fingerspelling, Model C: Isolated, Model D: Continuous)
plus Model Registry summary.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from .isolated_model import IsolatedGeometricClassifier, IsolatedSignClassifier
from .model import BiLSTMCTC, BiLSTMCTCV2
from .model_registry import load_model_registry
from .train import CTCDataset, collate
from .train_alphabet import AlphabetDataset
from .train_continuous_v2 import SignerSplitCTCDataset
from .train_fingerspelling import evaluate_fingerspelling_split
from .train_frame_model import compute_class_frequency_penalties, evaluate_model_detailed
from .train_isolated_signs import ScaledIsolatedDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"


def evaluate_all_models() -> Dict[str, Any]:
    device = torch.device("cpu")
    registry = load_model_registry()
    results: Dict[str, Any] = {"evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "models": {}}

    # 1. Alphabet Model A
    alpha_ckpt_p = BACKEND_DIR / "models" / "alphabet_classifier_v1.pt"
    alpha_data_p = PROJECT_ROOT / "datasets" / "processed" / "alphabet" / "alphabet_v1.npz"
    if alpha_ckpt_p.exists() and alpha_data_p.exists():
        ckpt = torch.load(alpha_ckpt_p, map_location=device, weights_only=True)
        vocab = ckpt["vocab"]
        m = IsolatedSignClassifier(input_size=ckpt["input_size"], hidden_size=ckpt["hidden_size"], num_classes=len(vocab)).to(device)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        test_ds = AlphabetDataset(alpha_data_p, "test", augment=False)
        preds, targets = [], []
        with torch.no_grad():
            for x, y in DataLoader(test_ds, batch_size=64):
                preds.extend(m(x.to(device)).argmax(-1).cpu().tolist())
                targets.extend(y.tolist())
        _, _, f1, _ = precision_recall_fscore_support(targets, preds, average="macro", zero_division=0)
        results["models"]["alphabet_v1"] = {
            "test_samples": len(targets),
            "top1_accuracy_pct": round(accuracy_score(targets, preds) * 100.0, 2),
            "macro_f1_pct": round(float(f1 * 100.0), 2),
        }

    # 2. Fingerspelling Model B
    fs_ckpt_p = BACKEND_DIR / "models" / "fingerspelling_bilstm_ctc_v1.pt"
    fs_data_p = PROJECT_ROOT / "datasets" / "processed" / "fingerspelling" / "fingerspelling_v1.npz"
    if fs_ckpt_p.exists() and fs_data_p.exists():
        ckpt = torch.load(fs_ckpt_p, map_location=device, weights_only=False)
        vocab = ckpt["vocab"]
        m = BiLSTMCTC(input_size=ckpt["input_size"], hidden_size=ckpt["hidden_size"], num_layers=ckpt["num_layers"], num_classes=ckpt["num_classes"]).to(device)
        m.load_state_dict(ckpt["state_dict"])
        loader = DataLoader(CTCDataset(fs_data_p, "test", augment=False), batch_size=16, collate_fn=collate)
        results["models"]["fingerspelling_v1"] = evaluate_fingerspelling_split(m, loader, vocab, device)

    # 3. Isolated Model C (v1 preserved, v2 scaled, v3 geometric+cosine)
    iso_data_p = BACKEND_DIR / "data" / "isolated_signs_v1.npz"
    for key, ckpt_name, scale_norm in [
        ("isolated_v1", "isolated_sign_model_v1.pt", False),
        ("isolated_v2", "isolated_sign_model_v2.pt", True),
        ("isolated_v3", "isolated_sign_model_v3.pt", True),
    ]:
        p = BACKEND_DIR / "models" / ckpt_name
        if p.exists() and iso_data_p.exists():
            ckpt = torch.load(p, map_location=device, weights_only=False)
            vocab = ckpt["vocab"]
            cls = IsolatedGeometricClassifier if ckpt.get("architecture") == "IsolatedGeometricClassifier" else IsolatedSignClassifier
            m = cls(input_size=ckpt["input_size"], hidden_size=ckpt["hidden_size"], num_classes=len(vocab)).to(device)
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            ds = ScaledIsolatedDataset(iso_data_p, "test", augment=False, scale_norm=scale_norm)
            preds, targets, top3_hits = [], [], 0
            with torch.no_grad():
                for x, y in DataLoader(ds, batch_size=32):
                    logits = m(x.to(device))
                    preds.extend(logits.argmax(-1).cpu().tolist())
                    targets.extend(y.tolist())
                    top3 = torch.topk(logits, k=min(3, len(vocab)), dim=-1).indices.cpu()
                    for i in range(len(y)):
                        if int(y[i]) in top3[i].tolist():
                            top3_hits += 1
            _, _, f1, _ = precision_recall_fscore_support(targets, preds, average="macro", zero_division=0)
            results["models"][key] = {
                "test_samples": len(targets),
                "top1_accuracy_pct": round(accuracy_score(targets, preds) * 100.0, 2),
                "top3_accuracy_pct": round(top3_hits / max(len(targets), 1) * 100.0, 2),
                "macro_f1_pct": round(float(f1 * 100.0), 2),
            }

    # 4. Continuous Frame Model D (v1 sentence-split & v2 group-split)
    cont_data_p = BACKEND_DIR / "data" / "frame_sequences_v1.npz"
    cont_ckpt_v1 = BACKEND_DIR / "models" / "frame_bilstm_ctc_v1.pt"
    if cont_ckpt_v1.exists() and cont_data_p.exists():
        ckpt = torch.load(cont_ckpt_v1, map_location=device, weights_only=False)
        vocab = ckpt["vocab"]
        m = BiLSTMCTC(input_size=ckpt["input_size"], hidden_size=ckpt["hidden_size"], num_layers=ckpt["num_layers"], num_classes=ckpt["num_classes"]).to(device)
        m.load_state_dict(ckpt["state_dict"])
        train_ds = CTCDataset(cont_data_p, "train", augment=False)
        penalties = compute_class_frequency_penalties(train_ds, len(vocab) + 1, vocab)
        test_loader = DataLoader(CTCDataset(cont_data_p, "test", augment=False), batch_size=16, collate_fn=collate)
        results["models"]["continuous_v1"] = evaluate_model_detailed(m, test_loader, vocab, device, class_penalties=penalties)

    cont_ckpt_v2 = BACKEND_DIR / "models" / "frame_bilstm_ctc_v2.pt"
    if cont_ckpt_v2.exists() and cont_data_p.exists():
        ckpt = torch.load(cont_ckpt_v2, map_location=device, weights_only=False)
        vocab = ckpt["vocab"]
        m = BiLSTMCTCV2(input_size=ckpt["input_size"], hidden_size=ckpt["hidden_size"], num_layers=ckpt["num_layers"], num_classes=ckpt["num_classes"]).to(device)
        m.load_state_dict(ckpt["state_dict"])
        test_loader = DataLoader(SignerSplitCTCDataset(cont_data_p, {"7"}, augment=False), batch_size=16, collate_fn=collate)
        results["models"]["continuous_v2"] = evaluate_model_detailed(m, test_loader, vocab, device)

    results["registry_keys"] = sorted(registry.keys())
    out_path = BACKEND_DIR / "models" / "unified_evaluation_report.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main():
    res = evaluate_all_models()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
