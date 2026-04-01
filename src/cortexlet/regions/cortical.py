"""Default cortical region module: gated MLP with state."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from cortexlet.regions.base import BrainRegionModule


class CorticalModule(BrainRegionModule):
    """Generic cortical region using a GRU-like gated update.

    Concatenates incoming signal with current state, projects through a hidden
    layer, and uses a learned gate to blend the update with the previous state.
    """

    def __init__(
        self,
        region_name: str,
        state_dim: int = 64,
        input_dim: int = 64,
        hidden_mult: float = 2.0,
    ):
        super().__init__(region_name, state_dim, input_dim)
        hidden = int(state_dim * hidden_mult)
        combined = input_dim + state_dim

        self.norm = nn.LayerNorm(state_dim)
        self.project_in = nn.Linear(combined, hidden)
        self.project_out = nn.Linear(hidden, state_dim)
        self.gate = nn.Linear(combined, state_dim)

    def forward(
        self, incoming: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if state is None:
            state = self.init_state(incoming.shape[0], incoming.device)

        x = torch.cat([incoming, state], dim=-1)
        h = F.gelu(self.project_in(x))
        update = self.project_out(h)
        g = torch.sigmoid(self.gate(x))
        new_state = self.norm(g * update + (1 - g) * state)
        return new_state, new_state
