"""Integration tests: full pipeline from connectome to training."""

import torch
import torch.nn as nn

from cortexlet.connectome import Connectome
from cortexlet.network import CortexletNetwork


def test_training_reduces_loss():
    """Build a network, run 10 training steps, verify loss decreases."""
    c = Connectome.from_bundled("toy20")
    net = CortexletNetwork(
        connectome=c,
        state_dim=32,
        num_steps=2,
        task_input_dim=64,
        task_output_dim=10,
    )

    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    # Random data
    x = torch.randn(32, 64)
    y = torch.randint(0, 10, (32,))

    losses = []
    for _ in range(10):
        optimizer.zero_grad()
        out = net(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0], (
        f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
    )
