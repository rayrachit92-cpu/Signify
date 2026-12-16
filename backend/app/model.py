
import torch
from torch import nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
)


class BiLSTMCTC(nn.Module):
    # Class 0 is reserved for the CTC blank.
    def __init__(
        self,
        input_size=126,
        hidden_size=128,
        num_layers=2,
        num_classes=2,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x, lengths=None):
        if lengths is not None:
            packed = pack_padded_sequence(
                x,
                lengths.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )

            packed_out, _ = self.lstm(packed)

            out, _ = pad_packed_sequence(
                packed_out,
                batch_first=True,
                total_length=x.size(1),
            )
        else:
            out, _ = self.lstm(x)

        return self.classifier(self.dropout(out))


class BiLSTMCTCV2(nn.Module):
    """
    Enhanced Continuous Sign BiLSTM-CTC v2.
    Accepts standard (B, T, 126) wrist-relative coordinates, applies in-graph
    palm-span scale normalization + temporal velocity deltas (dx/dt -> 252-d),
    LayerNorm projection, 2-layer BiLSTM, and CTC classifier head (class 0 = blank).
    """

    def __init__(
        self,
        input_size: int = 126,
        hidden_size: int = 192,
        num_layers: int = 2,
        num_classes: int = 165,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes

        self.proj = nn.Sequential(
            nn.Linear(input_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    @staticmethod
    def _scale_and_velocity(x: torch.Tensor) -> torch.Tensor:
        # Scale-normalize Left (0..62, MCP9 at 27..30) and Right (63..125, MCP9 at 90..93)
        parts = []
        for start, mcp_start in ((0, 27), (63, 90)):
            sub = x[:, :, start : start + 63]
            active = (sub.abs().sum(dim=-1, keepdim=True) > 1e-4).float()
            mcp = x[:, :, mcp_start : mcp_start + 3]
            palm = torch.linalg.norm(mcp, dim=-1, keepdim=True).clamp(min=1e-4)
            scaled = torch.where(active > 0, sub / palm, sub)
            parts.append(scaled)
        x_scaled = torch.cat(parts, dim=-1)
        dx = torch.zeros_like(x_scaled)
        if x_scaled.size(1) > 1:
            dx[:, 1:, :] = x_scaled[:, 1:, :] - x_scaled[:, :-1, :]
        return torch.cat([x_scaled, dx], dim=-1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor = None) -> torch.Tensor:
        feats = self.proj(self._scale_and_velocity(x))
        if lengths is not None:
            packed = pack_padded_sequence(
                feats,
                lengths.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            packed_out, _ = self.lstm(packed)
            out, _ = pad_packed_sequence(
                packed_out,
                batch_first=True,
                total_length=x.size(1),
            )
        else:
            out, _ = self.lstm(feats)
        return self.classifier(self.dropout(self.norm(out)))
