"""Input/output interface mapping task signals to brain regions."""

from __future__ import annotations

import torch
import torch.nn as nn


class IOInterface(nn.Module):
    """Maps task inputs to sensory regions and output regions to task outputs."""

    def __init__(
        self,
        task_input_dim: int,
        task_output_dim: int,
        state_dim: int,
        num_input_regions: int,
        num_output_regions: int,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.num_input_regions = num_input_regions
        self.num_output_regions = num_output_regions

        self.input_proj = nn.Linear(task_input_dim, num_input_regions * state_dim)
        self.output_proj = nn.Linear(num_output_regions * state_dim, task_output_dim)

    def encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Project task input into per-region initial states.

        Args:
            x: [batch, task_input_dim]

        Returns:
            List of num_input_regions tensors, each [batch, state_dim].
        """
        projected = self.input_proj(x)
        return list(projected.chunk(self.num_input_regions, dim=-1))

    def decode(self, region_states: list[torch.Tensor]) -> torch.Tensor:
        """Read from output regions to produce task output.

        Args:
            region_states: List of tensors [batch, state_dim], one per output region.

        Returns:
            [batch, task_output_dim]
        """
        concatenated = torch.cat(region_states, dim=-1)
        return self.output_proj(concatenated)
