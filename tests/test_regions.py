"""Tests for brain region modules."""

import torch

from cortexlet.regions import (
    CorticalModule,
    HippocampalModule,
    ThalamicModule,
    get_module_for_region,
)


def _run_module_test(module, batch_size=4, state_dim=64, input_dim=64):
    """Shared test logic for any region module."""
    incoming = torch.randn(batch_size, input_dim)

    # Without state
    output, new_state = module(incoming)
    assert output.shape == (batch_size, state_dim)
    assert new_state.shape == (batch_size, state_dim)

    # With state
    state = torch.randn(batch_size, state_dim)
    output2, new_state2 = module(incoming, state)
    assert output2.shape == (batch_size, state_dim)
    assert new_state2.shape == (batch_size, state_dim)

    # Gradients flow
    loss = output2.sum()
    loss.backward()
    for p in module.parameters():
        assert p.grad is not None


def test_cortical_module():
    m = CorticalModule("test_cortex", state_dim=64, input_dim=64)
    _run_module_test(m)


def test_thalamic_module():
    m = ThalamicModule("test_thalamus", state_dim=64, input_dim=64)
    _run_module_test(m)


def test_hippocampal_module():
    m = HippocampalModule("test_hippo", state_dim=64, input_dim=64)
    _run_module_test(m)


def test_registry_cortical():
    m = get_module_for_region("V1_left")
    assert isinstance(m, CorticalModule)


def test_registry_thalamus():
    m = get_module_for_region("Thalamus_left")
    assert isinstance(m, ThalamicModule)


def test_registry_hippocampus():
    m = get_module_for_region("Hippocampus_right")
    assert isinstance(m, HippocampalModule)


def test_custom_dims():
    m = CorticalModule("test", state_dim=32, input_dim=16)
    incoming = torch.randn(2, 16)
    output, state = m(incoming)
    assert output.shape == (2, 32)
