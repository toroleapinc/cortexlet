"""Thalamic relay/gating module."""

from __future__ import annotations

import torch
import torch.nn as nn

from cortexlet.regions.base import BrainRegionModule


class ThalamicModule(BrainRegionModule):
    """Thalamic region that acts as a learned gate/relay.

    The thalamus filters and routes signals. This module learns a gating
    function that controls how much of the incoming signal passes through
    versus how much of the previous state is retained.
    """

    def __init__(
        self,
        region_name: str,
        state_dim: int = 64,
        input_dim: int = 64,
    ):
        super().__init__(region_name, state_dim, input_dim)
        combined = input_dim + state_dim

        self.gate_net = nn.Sequential(
            nn.Linear(combined, state_dim),
            nn.Sigmoid(),
        )
        self.transform = nn.Sequential(
            nn.Linear(input_dim, state_dim),
            nn.LayerNorm(state_dim),
        )

    def forward(
        self, incoming: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if state is None:
            state = self.init_state(incoming.shape[0], incoming.device)

        x = torch.cat([incoming, state], dim=-1)
        gate = self.gate_net(x)
        transformed = self.transform(incoming)
        new_state = gate * transformed + (1 - gate) * state
        return new_state, new_state
