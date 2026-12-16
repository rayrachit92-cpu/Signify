"""
isolated_model.py
=================
Deep Residual Landmark Classifier for Isolated Indian Sign Language (ISLR) signs.

Takes 126-dimensional MediaPipe hand landmarks (21 relative XYZ x 2 hands)
and classifies the isolated sign across known vocabulary classes.

Includes:
- Residual feed-forward blocks with LayerNorm and Dropout
- Explicit UNKNOWN / UNCERTAIN rejection thresholding
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class IsolatedSignClassifier(nn.Module):
    def __init__(
        self,
        input_size: int = 126,
        hidden_size: int = 256,
        num_classes: int = 113,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

        self.input_layer = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Residual Block 1
        self.res1 = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )
        self.act1 = nn.ReLU()

        # Residual Block 2
        self.res2 = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )
        self.act2 = nn.ReLU()

        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input: (B, 126) or (B, T, 126)
        Output: (B, num_classes)
        """
        # If temporal window (B, T, 126), average over frames with hand landmarks
        if x.dim() == 3:
            # Mask out zero frames (frames with no hands)
            mask = (torch.abs(x).sum(dim=-1, keepdim=True) > 0.001).float()
            denom = mask.sum(dim=1).clamp(min=1.0)
            x = (x * mask).sum(dim=1) / denom

        h0 = self.input_layer(x)
        h1 = self.act1(h0 + self.res1(h0))
        h2 = self.act2(h1 + self.res2(h1))
        logits = self.head(h2)
        return logits

    def predict_with_threshold(
        self,
        x: torch.Tensor,
        vocab: List[str],
        confidence_threshold: float = 0.45,
    ) -> List[Tuple[str, float]]:
        """
        Classifies inputs with explicit rejection threshold.
        If top softmax confidence < confidence_threshold, returns ('UNKNOWN', prob).
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=-1)
            max_probs, pred_indices = torch.max(probs, dim=-1)

        results = []
        for p, idx in zip(max_probs, pred_indices):
            conf = float(p.item())
            class_id = int(idx.item())
            if conf >= confidence_threshold and 0 <= class_id < len(vocab):
                results.append((vocab[class_id], round(conf, 4)))
            else:
                results.append(("UNKNOWN", round(conf, 4)))
        return results


class IsolatedGeometricClassifier(nn.Module):
    """
    Isolated Sign Classifier v3 with internal geometric & pairwise distance/angle features.
    Preserves the exact 126-d (or (B, T, 126)) input contract while enriching spatial geometry
    with fingertip-to-wrist distances and inter-hand relationships + cosine similarity head.
    """

    FINGERTIPS = (4, 8, 12, 16, 20)
    MCP_JOINTS = (2, 5, 9, 13, 17)

    def __init__(
        self,
        input_size: int = 126,
        hidden_size: int = 320,
        num_classes: int = 113,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        # 126 coords + 10 tip-wrist dists + 10 tip-mcp dists + 8 adj-tip dists + 2 active flags = 156
        geom_dim = input_size + 30

        self.in_proj = nn.Sequential(
            nn.Linear(geom_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )
        self.act = nn.GELU()
        self.weight_head = nn.Parameter(torch.randn(num_classes, hidden_size) * 0.05)
        self.logit_scale = nn.Parameter(torch.tensor(16.0))

    @classmethod
    def compute_geometric_features(cls, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 126)
        extras = []
        active_flags = []
        for h_idx in range(2):
            off = h_idx * 63
            hand = x[:, off : off + 63].view(-1, 21, 3)
            active = (hand.abs().sum(dim=(1, 2), keepdim=False) > 1e-4).float().unsqueeze(-1)
            active_flags.append(active)
            # 5 tip-to-wrist distances (wrist is 0,0,0)
            tips = hand[:, cls.FINGERTIPS, :]
            mcps = hand[:, cls.MCP_JOINTS, :]
            tip_wrist = torch.linalg.norm(tips, dim=-1) * active
            tip_mcp = torch.linalg.norm(tips - mcps, dim=-1) * active
            adj_tips = torch.linalg.norm(tips[:, 1:, :] - tips[:, :-1, :], dim=-1) * active
            extras.extend([tip_wrist, tip_mcp, adj_tips])
        return torch.cat([x, *extras, *active_flags], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            mask = (torch.abs(x).sum(dim=-1, keepdim=True) > 0.001).float()
            denom = mask.sum(dim=1).clamp(min=1.0)
            x = (x * mask).sum(dim=1) / denom

        g = self.compute_geometric_features(x)
        h = self.in_proj(g)
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))

        h_norm = F.normalize(h, p=2, dim=-1)
        w_norm = F.normalize(self.weight_head, p=2, dim=-1)
        scale = self.logit_scale.clamp(min=4.0, max=32.0)
        return scale * torch.matmul(h_norm, w_norm.t())

    def predict_with_threshold(
        self,
        x: torch.Tensor,
        vocab: List[str],
        confidence_threshold: float = 0.45,
    ) -> List[Tuple[str, float]]:
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=-1)
            max_probs, pred_indices = torch.max(probs, dim=-1)
        results = []
        for p, idx in zip(max_probs, pred_indices):
            conf = float(p.item())
            cid = int(idx.item())
            if conf >= confidence_threshold and 0 <= cid < len(vocab):
                results.append((vocab[cid], round(conf, 4)))
            else:
                results.append(("UNKNOWN", round(conf, 4)))
        return results
