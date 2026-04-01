"""Abstract base class for brain region modules."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BrainRegionModule(nn.Module, ABC):
    """A single brain region that processes incoming signals and maintains state.

    Each region receives aggregated signals from connected regions, combines
    them with its internal state, and produces an output signal to broadcast
    to its neighbors.
    """

    def __init__(self, region_name: str, state_dim: int, input_dim: int):
        super().__init__()
        self.region_name = region_name
        self.state_dim = state_dim
        self.input_dim = input_dim

    @abstractmethod
    def forward(
        self, incoming: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Process incoming signals and update internal state.

        Args:
            incoming: Aggregated signal from connected regions [batch, input_dim].
            state: Previous internal state [batch, state_dim], or None for initial step.

        Returns:
            output: Signal to broadcast to neighbors [batch, state_dim].
            new_state: Updated internal state [batch, state_dim].
        """
        ...

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Create a zero-initialized state."""
        return torch.zeros(batch_size, self.state_dim, device=device)
