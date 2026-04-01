"""Hippocampal memory module."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from cortexlet.regions.base import BrainRegionModule


class HippocampalModule(BrainRegionModule):
    """Hippocampal region with a write/read memory mechanism.

    Inspired by the hippocampal trisynaptic circuit. Maintains a small
    memory buffer and uses attention-like addressing to store and retrieve
    patterns from incoming signals.
    """

    def __init__(
        self,
        region_name: str,
        state_dim: int = 64,
        input_dim: int = 64,
        memory_slots: int = 8,
    ):
        super().__init__(region_name, state_dim, input_dim)
        combined = input_dim + state_dim

        # Write gate: what to store
        self.write_gate = nn.Linear(combined, state_dim)
        self.write_key = nn.Linear(combined, state_dim)

        # Read: query the state
        self.read_query = nn.Linear(combined, state_dim)

        # Project incoming to state_dim for concatenation
        self.incoming_proj = nn.Linear(input_dim, state_dim)

        # Output projection
        self.output_proj = nn.Linear(state_dim * 2, state_dim)
        self.norm = nn.LayerNorm(state_dim)

    def forward(
        self, incoming: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if state is None:
            state = self.init_state(incoming.shape[0], incoming.device)

        x = torch.cat([incoming, state], dim=-1)

        # Write: blend new info into state
        wg = torch.sigmoid(self.write_gate(x))
        wk = torch.tanh(self.write_key(x))
        new_state = wg * wk + (1 - wg) * state

        # Read: produce output from updated state
        rq = self.read_query(x)
        read_out = new_state * torch.sigmoid(rq)

        # Combine
        incoming_projected = self.incoming_proj(incoming)
        output = self.norm(
            self.output_proj(torch.cat([read_out, incoming_projected], dim=-1))
        )
        return output, new_state
