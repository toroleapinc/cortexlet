"""CortexletNetwork: the main brain-structured neural network."""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from cortexlet.connectome.loader import Connectome
from cortexlet.network.io_interface import IOInterface
from cortexlet.regions.registry import get_module_for_region


class CortexletNetwork(nn.Module):
    """A neural network whose topology mirrors the human brain connectome.

    Each brain region is a separate nn.Module. Regions are connected according
    to a real brain connectivity matrix. Signal propagation happens via
    synchronous message passing over multiple steps.
    """

    def __init__(
        self,
        connectome: Connectome,
        state_dim: int = 64,
        num_steps: int = 4,
        task_input_dim: int = 784,
        task_output_dim: int = 10,
        input_region_indices: list[int] | None = None,
        output_region_indices: list[int] | None = None,
    ):
        super().__init__()
        if state_dim < 1:
            raise ValueError(f"state_dim must be >= 1, got {state_dim}")
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")

        self.connectome = connectome
        self.state_dim = state_dim
        self.num_steps = num_steps
        n = connectome.num_regions

        # Default I/O mapping: first 1/4 regions = input, last 1/4 = output
        quarter = max(1, n // 4)
        if input_region_indices is None:
            input_region_indices = list(range(quarter))
        if output_region_indices is None:
            output_region_indices = list(range(n - quarter, n))

        # Validate indices
        for idx in input_region_indices:
            if not 0 <= idx < n:
                raise ValueError(
                    f"input_region_indices contains {idx}, "
                    f"valid range is [0, {n})"
                )
        for idx in output_region_indices:
            if not 0 <= idx < n:
                raise ValueError(
                    f"output_region_indices contains {idx}, "
                    f"valid range is [0, {n})"
                )

        # Store as tuples (immutable)
        self.input_region_indices = tuple(input_region_indices)
        self.output_region_indices = tuple(output_region_indices)

        # Build one module per brain region
        self.regions = nn.ModuleList([
            get_module_for_region(
                connectome.labels[i],
                state_dim=state_dim,
                input_dim=state_dim,
            )
            for i in range(n)
        ])

        # Learnable edge weights initialized from connectome strengths.
        # Stored as raw parameters; we apply softplus in forward to keep positive.
        edge_src: list[int] = []
        edge_dst: list[int] = []
        edge_init: list[float] = []
        for src, dst, w in connectome.edges():
            edge_src.append(src)
            edge_dst.append(dst)
            # Initialize raw weights so that softplus(raw) ≈ w
            # softplus inverse: log(exp(w) - 1), but for small w just use w
            edge_init.append(w)

        # Register topology as buffers (serialized with model)
        self.register_buffer(
            "_edge_src", torch.tensor(edge_src, dtype=torch.long)
        )
        self.register_buffer(
            "_edge_dst", torch.tensor(edge_dst, dtype=torch.long)
        )

        self.raw_edge_weights = nn.Parameter(
            torch.tensor(edge_init, dtype=torch.float32)
        )

        # Precompute incoming edge indices for each region
        self._incoming: list[list[int]] = [[] for _ in range(n)]
        for edge_idx in range(len(edge_src)):
            self._incoming[edge_dst[edge_idx]].append(edge_idx)

        # Warn about isolated non-input regions
        isolated = [
            i for i in range(n)
            if not self._incoming[i] and i not in self.input_region_indices
        ]
        if isolated:
            labels = [connectome.labels[i] for i in isolated[:5]]
            warnings.warn(
                f"{len(isolated)} non-input regions have no incoming edges "
                f"and will always receive zero signal: {labels}"
                f"{'...' if len(isolated) > 5 else ''}",
                UserWarning,
                stacklevel=2,
            )

        # I/O interface
        self.io = IOInterface(
            task_input_dim=task_input_dim,
            task_output_dim=task_output_dim,
            state_dim=state_dim,
            num_input_regions=len(self.input_region_indices),
            num_output_regions=len(self.output_region_indices),
        )

    @property
    def edge_weights(self) -> torch.Tensor:
        """Positive edge weights (softplus of raw parameters)."""
        return F.softplus(self.raw_edge_weights)

    def _propagate(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Run message passing and return final region states.

        This is the shared implementation used by both forward() and
        get_region_states().
        """
        batch_size = x.shape[0]
        device = x.device
        n = self.connectome.num_regions

        # Initialize all region states to zero
        states = [
            self.regions[i].init_state(batch_size, device)
            for i in range(n)
        ]

        # Inject input into sensory regions
        input_signals = self.io.encode(x)
        for idx, region_i in enumerate(self.input_region_indices):
            states[region_i] = input_signals[idx]

        # Positive edge weights
        ew = self.edge_weights

        # Message passing steps
        for _step in range(self.num_steps):
            new_states: list[torch.Tensor] = [None] * n  # type: ignore[list-item]

            for j in range(n):
                # Aggregate incoming signals weighted by edge weights
                incoming = torch.zeros(batch_size, self.state_dim, device=device)
                for edge_idx in self._incoming[j]:
                    src = int(self._edge_src[edge_idx])
                    incoming = incoming + ew[edge_idx] * states[src]

                # Process through the region module
                output, new_state = self.regions[j](incoming, states[j])
                new_states[j] = new_state

            states = new_states

        return states

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the brain-structured network.

        Args:
            x: Task input [batch, task_input_dim].

        Returns:
            Task output [batch, task_output_dim].
        """
        states = self._propagate(x)
        output_states = [states[i] for i in self.output_region_indices]
        return self.io.decode(output_states)

    def get_region_states(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run forward pass and return all region states (for analysis).

        Returns:
            Dict mapping region label -> final state tensor [batch, state_dim].
        """
        states = self._propagate(x)
        return {
            self.connectome.labels[i]: states[i]
            for i in range(self.connectome.num_regions)
        }

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def __repr__(self) -> str:
        return (
            f"CortexletNetwork(\n"
            f"  regions={self.connectome.num_regions},\n"
            f"  edges={len(self._edge_src)},\n"
            f"  state_dim={self.state_dim},\n"
            f"  num_steps={self.num_steps},\n"
            f"  parameters={self.num_parameters:,},\n"
            f")"
        )
