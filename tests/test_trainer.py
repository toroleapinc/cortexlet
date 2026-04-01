"""Tests for CortexletTrainer."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cortexlet.connectome import Connectome
from cortexlet.network import CortexletNetwork
from cortexlet.training.trainer import CortexletTrainer, TrainMetrics


def _make_simple_model():
    c = Connectome.from_bundled("toy20")
    return CortexletNetwork(
        connectome=c, state_dim=16, num_steps=1,
        task_input_dim=32, task_output_dim=5,
    )


def _make_data(n=64, input_dim=32, num_classes=5):
    x = torch.randn(n, input_dim)
    y = torch.randint(0, num_classes, (n,))
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=16)


def test_trainer_train_epoch():
    model = _make_simple_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = CortexletTrainer(model, optimizer, nn.CrossEntropyLoss(), device="cpu")
    loader = _make_data()

    loss1, acc1 = trainer.train_epoch(loader)
    loss2, acc2 = trainer.train_epoch(loader)
    assert isinstance(loss1, float)
    assert isinstance(acc1, float)
    assert 0.0 <= acc1 <= 1.0
    assert 0.0 <= acc2 <= 1.0


def test_trainer_evaluate():
    model = _make_simple_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = CortexletTrainer(model, optimizer, nn.CrossEntropyLoss(), device="cpu")
    loader = _make_data()

    loss, acc = trainer.evaluate(loader)
    assert isinstance(loss, float)
    assert 0.0 <= acc <= 1.0


def test_trainer_fit_populates_history():
    model = _make_simple_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = CortexletTrainer(model, optimizer, nn.CrossEntropyLoss(), device="cpu")
    train_loader = _make_data()
    val_loader = _make_data(n=16)

    metrics = trainer.fit(train_loader, val_loader, epochs=3, log_every=100)
    assert len(metrics.history) == 3
    assert metrics.history[0]["epoch"] == 1
    assert metrics.history[2]["epoch"] == 3


def test_trainer_default_device():
    """Trainer should not crash when device is not specified."""
    model = _make_simple_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = CortexletTrainer(model, optimizer, nn.CrossEntropyLoss())
    assert trainer.device.type in ("cpu", "cuda")


def test_train_metrics_record():
    m = TrainMetrics()
    m.epoch = 1
    m.train_loss = 0.5
    m.train_acc = 0.8
    m.val_loss = 0.6
    m.val_acc = 0.75
    m.epoch_time = 1.0
    m.record()

    assert len(m.history) == 1
    assert m.history[0]["epoch"] == 1
    assert m.history[0]["train_acc"] == 0.8
