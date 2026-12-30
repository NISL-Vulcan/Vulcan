"""PyTorch implementation of a DCKM-style classifier.

This module provides a practical integration of DCKM ideas for the Vulcan
training pipeline:
- sequence encoding with BiGRU
- random Fourier feature mapping to approximate kernel behavior
- final linear classification head

It supports two input modes:
1) Tensor input: ``(batch, time_steps, feature_dim)``
2) Tuple/list input: ``(opcode_tensor, assembly_tensor[, seq_len])``
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class DCKM(nn.Module):
    """Deep Cost-sensitive Kernel Machine inspired model.

    The implementation keeps the core design from the original paper while
    remaining compatible with the current PyTorch-only Vulcan pipeline.
    """

    def __init__(
        self,
        input_feature_dim: int = 50,
        opcode_vocab_size: int = 256,
        assembly_vocab_size: int = 256,
        embedding_dim: int = 100,
        hidden_size: int = 128,
        num_random_features: int = 512,
        gamma_init: float = 0.5,
        train_gamma: bool = False,
        dropout: float = 0.1,
        label_size: int = 2,
    ) -> None:
        super().__init__()
        self.label_size = int(label_size)

        # Two projection branches are kept for tuple input mode.
        self.opcode_proj = nn.Linear(int(opcode_vocab_size), int(embedding_dim))
        self.assembly_proj = nn.Linear(int(assembly_vocab_size), int(embedding_dim))
        # Fallback projection for single-tensor input mode.
        self.sequence_proj = nn.Linear(int(input_feature_dim), int(2 * embedding_dim))

        self.encoder = nn.GRU(
            input_size=int(2 * embedding_dim),
            hidden_size=int(hidden_size),
            bidirectional=True,
            batch_first=True,
        )
        self.dropout = nn.Dropout(float(dropout))

        # Random Fourier features for kernel approximation.
        random_basis = torch.randn(int(2 * hidden_size), int(num_random_features))
        self.register_buffer("random_basis", random_basis)
        self.log_gamma = nn.Parameter(
            torch.tensor(float(gamma_init)).clamp(min=1e-8).log(),
            requires_grad=bool(train_gamma),
        )
        self.classifier = nn.Linear(int(2 * num_random_features), self.label_size)

    def _infer_lengths(self, x: Tensor) -> Tensor:
        # Treat all-zero time steps as padding.
        active = x.abs().sum(dim=-1) > 0
        lengths = active.sum(dim=1)
        return lengths.clamp(min=1).to(dtype=torch.long, device=x.device)

    def _prepare_inputs(self, input_x) -> tuple[Tensor, Tensor]:
        if isinstance(input_x, Tensor):
            seq = input_x.float()
            seq = self.sequence_proj(seq)
            lengths = self._infer_lengths(input_x)
            return seq, lengths

        if isinstance(input_x, (tuple, list)) and len(input_x) >= 2:
            opcode = input_x[0].float()
            assembly = input_x[1].float()
            seq = torch.cat([self.opcode_proj(opcode), self.assembly_proj(assembly)], dim=-1)

            lengths = None
            if len(input_x) >= 3 and isinstance(input_x[2], Tensor):
                lengths = input_x[2].to(dtype=torch.long, device=seq.device)
            if lengths is None:
                lengths = self._infer_lengths(opcode)
            return seq, lengths.clamp(min=1)

        raise TypeError(
            "DCKM expects a Tensor input or a tuple/list "
            "(opcode_tensor, assembly_tensor[, seq_len])."
        )

    def forward(self, input_x) -> Tensor:
        seq, lengths = self._prepare_inputs(input_x)

        packed = nn.utils.rnn.pack_padded_sequence(
            seq, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.encoder(packed)
        # hidden: (2, batch, hidden_size) for bidirectional GRU.
        encoded = torch.cat([hidden[0], hidden[1]], dim=-1)
        encoded = self.dropout(encoded)

        gamma = torch.exp(self.log_gamma)
        omega_x = encoded @ (gamma * self.random_basis)
        phi = torch.cat([torch.cos(omega_x), torch.sin(omega_x)], dim=-1)
        logits = self.classifier(phi)
        return logits
