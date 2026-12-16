"""
personalization.py
==================
User-Specific Personalization Engine for SIGNIFY (`Major.pdf` Sec 5.2, 5.3, 6.5.3).

Design:
- Shared base recognition model f_theta remains FROZEN and shared across users.
- Each user profile u gets a lightweight PersonalResidualAdapter (phi_u) stored
  inside `backend/data/profiles/<profile_id>/adapter_v<k>.pt`.
- Only explicitly confirmed or corrected examples (D_u) are stored and used.
- Validation gate: before activating phi_u', evaluates candidate vs. previous active
  adapter (or base model) on held-out user examples AND general validation examples
  to ensure no unacceptable regression.
- Full model versioning & rollback support.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .database import PROFILES_DIR, SignifyDatabase


class PersonalAdapter(nn.Module):
    """
    Lightweight per-user residual logit adapter (phi_u) stacked on top of frozen
    base model embeddings / logits.

    Output: base_logits + scale * delta_logits(x_pooled)
    Initialized to zero output so v0/untrained behavior equals the shared base model.
    """

    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 64):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, num_classes),
        )
        # Initialize final linear layer near zero so initial predictions match base model
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.alpha = nn.Parameter(torch.tensor(1.0))

    def forward(self, pooled_x: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.net(pooled_x)


def pool_sequence_to_vector(features: List[List[float]]) -> np.ndarray:
    """Pool (T, D) landmarks into (D,) averaging non-zero hand frames."""
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    active = np.abs(arr[:, : min(126, arr.shape[1])]).sum(axis=1) > 0.001
    if np.any(active):
        return arr[active].mean(axis=0).astype(np.float32)
    return arr.mean(axis=0).astype(np.float32)


class PersonalizationManager:
    def __init__(
        self,
        db: SignifyDatabase,
        min_examples: int = 3,
        max_regression: float = 0.02,
    ):
        self.db = db
        self.min_examples = min_examples
        self.max_regression = max_regression

    def load_active_adapter(
        self,
        profile_id: str,
        task_type: str,
        input_dim: int,
        num_classes: int,
        device: torch.device,
    ) -> Tuple[Optional[PersonalAdapter], Optional[Dict[str, Any]]]:
        """Load active adapter weights for a specific user profile (or None if base only)."""
        if not profile_id:
            return None, None
        meta = self.db.get_active_adapter(profile_id, task_type=task_type)
        if not meta:
            return None, None
        adapter_path = Path(meta["adapter_path"])
        if not adapter_path.exists():
            return None, meta
        ckpt = torch.load(adapter_path, map_location=device, weights_only=True)
        if int(ckpt.get("input_dim", -1)) != input_dim or int(ckpt.get("num_classes", -1)) != num_classes:
            return None, meta
        adapter = PersonalAdapter(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dim=int(ckpt.get("hidden_dim", 64)),
        ).to(device)
        adapter.load_state_dict(ckpt["state_dict"])
        adapter.eval()
        return adapter, meta

    def predict_with_personalization(
        self,
        base_model: nn.Module,
        x_tensor: torch.Tensor,
        vocab: List[str],
        profile_id: Optional[str] = None,
        task_type: str = "isolated",
        confidence_threshold: float = 0.45,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """
        Run shared base model + optional user-specific adapter, applying confidence
        threshold tau to detect uncertain predictions.
        """
        dev = device or next(base_model.parameters()).device
        base_model.eval()
        with torch.no_grad():
            base_logits = base_model(x_tensor.to(dev))

        adapter_meta = None
        final_logits = base_logits
        used_adapter = False

        if profile_id:
            pooled = x_tensor.to(dev)
            if pooled.dim() == 3:
                mask = (torch.abs(pooled).sum(dim=-1, keepdim=True) > 0.001).float()
                denom = mask.sum(dim=1).clamp(min=1.0)
                pooled = (pooled * mask).sum(dim=1) / denom
            adapter, adapter_meta = self.load_active_adapter(
                profile_id=profile_id,
                task_type=task_type,
                input_dim=int(pooled.shape[-1]),
                num_classes=len(vocab),
                device=dev,
            )
            if adapter is not None:
                with torch.no_grad():
                    final_logits = base_logits + adapter(pooled)
                used_adapter = True

        probs = F.softmax(final_logits, dim=-1)[0]
        top_k = min(3, len(vocab))
        top_probs, top_idxs = torch.topk(probs, k=top_k)

        best_prob = float(top_probs[0].item())
        best_idx = int(top_idxs[0].item())
        best_label = vocab[best_idx] if 0 <= best_idx < len(vocab) else "UNKNOWN"
        uncertain = best_prob < confidence_threshold

        alternatives = [
            {"label": vocab[int(i.item())], "confidence": round(float(p.item()), 4)}
            for p, i in zip(top_probs, top_idxs)
            if 0 <= int(i.item()) < len(vocab)
        ]

        return {
            "label": "UNKNOWN" if uncertain else best_label,
            "raw_best_label": best_label,
            "confidence": round(best_prob, 4),
            "uncertain": uncertain,
            "requires_confirmation": uncertain,
            "alternatives": alternatives,
            "used_adapter": used_adapter,
            "adapter_version": adapter_meta["version_num"] if (used_adapter and adapter_meta) else 0,
        }

    def train_and_validate_adapter(
        self,
        profile_id: str,
        base_model: nn.Module,
        vocab: List[str],
        task_type: str = "isolated",
        general_val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        epochs: int = 35,
        lr: float = 1.5e-3,
        l2_reg: float = 2e-2,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """
        Train candidate personal adapter phi_u' exclusively on user profile_id's
        confirmed examples, validate against previous active adapter / base model,
        and accept only if validation passes without regression.
        """
        dev = device or next(base_model.parameters()).device
        base_model.eval()
        for p in base_model.parameters():
            p.requires_grad_(False)

        examples = self.db.get_verified_examples(profile_id, task_type=task_type, include_features=True)
        if len(examples) < self.min_examples:
            return {
                "updated": False,
                "status": "insufficient_examples",
                "num_examples": len(examples),
                "min_required": self.min_examples,
                "message": f"Need at least {self.min_examples} verified examples; currently have {len(examples)}.",
            }

        vocab_map = {lbl.upper(): idx for idx, lbl in enumerate(vocab)}
        xs: List[np.ndarray] = []
        ys: List[int] = []
        skipped_unknown = 0
        for ex in examples:
            lbl = ex["confirmed_label"].strip().upper()
            if lbl not in vocab_map:
                skipped_unknown += 1
                continue
            vec = pool_sequence_to_vector(ex["features"])
            xs.append(vec)
            ys.append(vocab_map[lbl])

        if len(xs) < self.min_examples:
            return {
                "updated": False,
                "status": "insufficient_known_labels",
                "num_examples": len(xs),
                "skipped_unknown_labels": skipped_unknown,
                "message": f"Only {len(xs)} verified examples match base vocabulary ({skipped_unknown} outside vocab).",
            }

        X_all = np.vstack(xs).astype(np.float32)
        y_all = np.asarray(ys, dtype=np.int64)
        input_dim = int(X_all.shape[1])
        num_classes = len(vocab)

        # Hold out a deterministic slice (at least 1 or ~25% of user examples) for validation
        n = len(X_all)
        if n >= 4:
            # Prefer stratified / modulo holdout so later recordings test earlier ones
            val_mask = np.zeros(n, dtype=bool)
            val_mask[3::4] = True
            if not np.any(val_mask):
                val_mask[-1] = True
            X_tr, y_tr = X_all[~val_mask], y_all[~val_mask]
            X_val, y_val = X_all[val_mask], y_all[val_mask]
        else:
            X_tr, y_tr = X_all, y_all
            X_val, y_val = X_all, y_all

        # Compute frozen base logits once
        with torch.no_grad():
            base_logits_tr = base_model(torch.from_numpy(X_tr).to(dev))
            base_logits_val = base_model(torch.from_numpy(X_val).to(dev))
            gen_anchor_x = (
                torch.from_numpy(general_val_data[0]).to(dev)
                if general_val_data is not None and len(general_val_data[0]) > 0
                else None
            )

        # Baseline evaluation (previous active adapter if present, else base model)
        prev_adapter, prev_meta = self.load_active_adapter(profile_id, task_type, input_dim, num_classes, dev)
        prev_acc = self._eval_accuracy(base_model, prev_adapter, X_val, y_val, dev)
        prev_gen_acc = (
            self._eval_accuracy(base_model, prev_adapter, general_val_data[0], general_val_data[1], dev)
            if general_val_data is not None
            else 1.0
        )

        # Initialize candidate adapter from previous active weights (continual) or fresh
        candidate = copy.deepcopy(prev_adapter) if prev_adapter is not None else PersonalAdapter(input_dim, num_classes).to(dev)
        candidate.train()
        optimizer = torch.optim.AdamW(candidate.parameters(), lr=lr, weight_decay=l2_reg)

        x_tr_t = torch.from_numpy(X_tr).to(dev)
        y_tr_t = torch.from_numpy(y_tr).to(dev)

        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            delta = candidate(x_tr_t)
            logits = base_logits_tr + delta
            ce_loss = F.cross_entropy(logits, y_tr_t)
            # Regression regularization penalty: constrain delta on user & general anchor directions (Eq. 5.5)
            reg_penalty = 0.10 * torch.mean(delta ** 2)
            if gen_anchor_x is not None:
                reg_penalty = reg_penalty + 0.35 * torch.mean(candidate(gen_anchor_x) ** 2)
            loss = ce_loss + reg_penalty
            loss.backward()
            torch.nn.utils.clip_grad_norm_(candidate.parameters(), 2.0)
            optimizer.step()

        candidate.eval()
        cand_acc = self._eval_accuracy(base_model, candidate, X_val, y_val, dev)
        cand_gen_acc = (
            self._eval_accuracy(base_model, candidate, general_val_data[0], general_val_data[1], dev)
            if general_val_data is not None
            else 1.0
        )
        gen_regression = max(0.0, prev_gen_acc - cand_gen_acc)

        existing_versions = self.db.list_adapter_versions(profile_id, task_type=task_type)
        next_ver = (existing_versions[0]["version_num"] + 1) if existing_versions else 1

        # Validation Gate (`Major.pdf` Fig 5.2 & Sec 6.5.3)
        user_improved_or_held = cand_acc + 1e-6 >= prev_acc
        gen_ok = gen_regression <= self.max_regression
        accepted = user_improved_or_held and gen_ok

        p_dir = PROFILES_DIR / profile_id
        p_dir.mkdir(parents=True, exist_ok=True)
        adapter_path = p_dir / f"adapter_{task_type}_v{next_ver}.pt"
        torch.save(
            {
                "profile_id": profile_id,
                "task_type": task_type,
                "version_num": next_ver,
                "input_dim": input_dim,
                "num_classes": num_classes,
                "hidden_dim": candidate.hidden_dim,
                "state_dict": candidate.state_dict(),
                "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
            adapter_path,
        )

        status = "accepted" if accepted else "rejected_regression"
        notes = (
            f"Candidate v{next_ver} passed validation (user val {prev_acc*100:.1f}% -> {cand_acc*100:.1f}%, gen regression {gen_regression*100:.2f}%)."
            if accepted
            else f"Candidate v{next_ver} rejected by validation gate (user val {prev_acc*100:.1f}% -> {cand_acc*100:.1f}%, gen regression {gen_regression*100:.2f}%)."
        )

        self.db.record_adapter_version(
            profile_id=profile_id,
            version_num=next_ver,
            task_type=task_type,
            adapter_path=str(adapter_path),
            num_examples=n,
            baseline_val_acc=round(prev_acc, 4),
            personalized_val_acc=round(cand_acc, 4),
            general_regression=round(gen_regression, 4),
            activate=accepted,
            status=status,
            notes=notes,
        )

        return {
            "updated": accepted,
            "status": status,
            "version_num": next_ver,
            "active_version": next_ver if accepted else (prev_meta["version_num"] if prev_meta else 0),
            "num_examples": n,
            "baseline_val_acc": round(prev_acc, 4),
            "personalized_val_acc": round(cand_acc, 4),
            "general_regression": round(gen_regression, 4),
            "notes": notes,
        }

    @staticmethod
    def _eval_accuracy(
        base_model: nn.Module,
        adapter: Optional[PersonalAdapter],
        X: np.ndarray,
        y: np.ndarray,
        device: torch.device,
    ) -> float:
        if len(X) == 0:
            return 0.0
        with torch.no_grad():
            xt = torch.from_numpy(X).to(device)
            logits = base_model(xt)
            if adapter is not None:
                logits = logits + adapter(xt)
            preds = logits.argmax(dim=-1).cpu().numpy()
        return float(np.mean(preds == y))
