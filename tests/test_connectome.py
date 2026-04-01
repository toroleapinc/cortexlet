"""Tests for connectome loading and manipulation."""

import numpy as np
import pytest

from cortexlet.connectome import Connectome


def test_toy_connectome_loads():
    c = Connectome.from_bundled("toy20")
    assert c.num_regions == 20
    assert len(c.labels) == 20
    assert c.weights.shape == (20, 20)


def test_adjacency_is_binary():
    c = Connectome.from_bundled("toy20")
    adj = c.adjacency
    assert set(np.unique(adj)).issubset({0.0, 1.0})


def test_no_self_connections():
    c = Connectome.from_bundled("toy20")
    for i in range(c.num_regions):
        assert c.weights[i, i] == 0.0


def test_get_neighbors():
    c = Connectome.from_bundled("toy20")
    neighbors = c.get_neighbors(0)
    assert isinstance(neighbors, list)
    assert all(isinstance(n, int) for n in neighbors)
    assert len(neighbors) > 0


def test_get_incoming():
    c = Connectome.from_bundled("toy20")
    incoming = c.get_incoming(0)
    assert isinstance(incoming, list)


def test_edges():
    c = Connectome.from_bundled("toy20")
    edges = c.edges()
    assert len(edges) == c.num_edges
    for src, dst, w in edges:
        assert 0 <= src < c.num_regions
        assert 0 <= dst < c.num_regions
        assert w > 0


def test_to_edge_index():
    c = Connectome.from_bundled("toy20")
    ei = c.to_edge_index()
    assert ei.shape[0] == 2
    assert ei.shape[1] == c.num_edges


def test_to_networkx():
    c = Connectome.from_bundled("toy20")
    g = c.to_networkx()
    assert g.number_of_nodes() == 20
    assert g.number_of_edges() == c.num_edges


def test_from_numpy():
    w = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float32)
    c = Connectome.from_numpy(w)
    assert c.num_regions == 3
    assert c.num_edges == 3


def test_repr():
    c = Connectome.from_bundled("toy20")
    r = repr(c)
    assert "20" in r
    assert "Connectome" in r


# --- tvb76 tests ---

def test_tvb76_connectome_loads():
    c = Connectome.from_bundled("tvb76")
    assert c.num_regions == 76
    assert c.weights.shape == (76, 76)
    assert len(c.labels) == 76


def test_tvb76_has_positions():
    c = Connectome.from_bundled("tvb76")
    assert c.positions is not None
    assert c.positions.shape == (76, 3)


def test_tvb76_weights_valid():
    c = Connectome.from_bundled("tvb76")
    assert not np.isnan(c.weights).any()
    assert not np.isinf(c.weights).any()
    assert (c.weights >= 0).all()


# --- error path tests ---

def test_rejects_non_square_weights():
    with pytest.raises(ValueError, match="square"):
        Connectome(np.zeros((3, 4)), ["a", "b", "c"])


def test_rejects_label_mismatch():
    with pytest.raises(ValueError, match="labels length"):
        Connectome(np.zeros((3, 3)), ["a", "b"])


def test_rejects_nan_weights():
    w = np.array([[0, float("nan")], [0, 0]])
    with pytest.raises(ValueError, match="NaN"):
        Connectome(w, ["a", "b"])


def test_warns_on_negative_weights():
    w = np.array([[0, -1], [0, 0]], dtype=np.float32)
    with pytest.warns(UserWarning, match="negative"):
        Connectome(w, ["a", "b"])


def test_from_numpy_autolabels():
    c = Connectome.from_numpy(np.zeros((3, 3)))
    assert c.labels == ["region_0", "region_1", "region_2"]


def test_zero_weight_connectome():
    c = Connectome.from_numpy(np.zeros((3, 3)))
    assert c.num_edges == 0
    assert c.edges() == []
    ei = c.to_edge_index()
    assert ei.shape == (2, 0)
