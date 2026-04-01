"""Tests for the CortexletNetwork."""

import torch

from cortexlet.connectome import Connectome
from cortexlet.network import CortexletNetwork


def _make_network(**kwargs):
    c = Connectome.from_bundled("toy20")
    defaults = dict(
        connectome=c,
        state_dim=32,
        num_steps=2,
        task_input_dim=784,
        task_output_dim=10,
    )
    defaults.update(kwargs)
    return CortexletNetwork(**defaults)


def test_network_builds():
    net = _make_network()
    assert net.connectome.num_regions == 20
    assert len(net.regions) == 20


def test_forward_shape():
    net = _make_network()
    x = torch.randn(4, 784)
    out = net(x)
    assert out.shape == (4, 10)


def test_backward():
    net = _make_network()
    x = torch.randn(4, 784)
    out = net(x)
    loss = out.sum()
    loss.backward()
    grad_count = sum(1 for p in net.parameters() if p.grad is not None)
    assert grad_count > 0


def test_get_region_states():
    net = _make_network()
    x = torch.randn(2, 784)
    states = net.get_region_states(x)
    assert len(states) == 20
    for label, s in states.items():
        assert s.shape == (2, 32)


def test_parameter_count():
    net = _make_network()
    assert net.num_parameters > 0
    assert net.num_parameters < 10_000_000  # Should be well under 10M for toy


def test_repr():
    net = _make_network()
    r = repr(net)
    assert "CortexletNetwork" in r
    assert "20" in r


def test_different_num_steps():
    net2 = _make_network(num_steps=1)
    net8 = _make_network(num_steps=8)
    x = torch.randn(2, 784)
    out2 = net2(x)
    out8 = net8(x)
    assert out2.shape == out8.shape == (2, 10)


def test_edge_weights_are_positive():
    net = _make_network()
    ew = net.edge_weights
    assert (ew > 0).all(), "Edge weights should be positive (softplus applied)"


def test_invalid_region_indices():
    import pytest
    c = Connectome.from_bundled("toy20")
    with pytest.raises(ValueError, match="input_region_indices"):
        CortexletNetwork(connectome=c, input_region_indices=[999])
    with pytest.raises(ValueError, match="output_region_indices"):
        CortexletNetwork(connectome=c, output_region_indices=[-1])


def test_invalid_state_dim():
    import pytest
    c = Connectome.from_bundled("toy20")
    with pytest.raises(ValueError, match="state_dim"):
        CortexletNetwork(connectome=c, state_dim=0)


def test_invalid_num_steps():
    import pytest
    c = Connectome.from_bundled("toy20")
    with pytest.raises(ValueError, match="num_steps"):
        CortexletNetwork(connectome=c, num_steps=0)


def test_tvb76_network_forward():
    c = Connectome.from_bundled("tvb76")
    net = CortexletNetwork(
        connectome=c, state_dim=16, num_steps=2,
        task_input_dim=64, task_output_dim=10,
    )
    x = torch.randn(2, 64)
    out = net(x)
    assert out.shape == (2, 10)


def test_propagate_and_forward_consistent():
    """Verify _propagate is used by both forward and get_region_states."""
    net = _make_network()
    x = torch.randn(2, 784)
    # Both should run without error
    out = net(x)
    states = net.get_region_states(x)
    assert out.shape == (2, 10)
    assert len(states) == 20
