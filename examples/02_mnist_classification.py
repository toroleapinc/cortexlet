"""MNIST classification using a brain-structured CortexletNetwork.

This experiment validates that a network wired according to real human brain
connectivity can learn to classify handwritten digits. It compares against
an MLP baseline with matched parameter count.
"""

import argparse
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from cortexlet.connectome import Connectome
from cortexlet.network import CortexletNetwork
from cortexlet.training.trainer import CortexletTrainer


class MLPBaseline(nn.Module):
    """Parameter-matched MLP baseline for fair comparison."""

    def __init__(self, input_dim: int, output_dim: int, target_params: int):
        super().__init__()
        # Calculate hidden size to roughly match target parameter count
        # params ≈ input_dim * h + h * h + h * output_dim
        # Solve for h (approximate)
        import math
        a = 1
        b = input_dim + output_dim
        c = -target_params
        hidden = int((-b + math.sqrt(b * b - 4 * a * c)) / (2 * a))
        hidden = max(32, hidden)

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, x):
        return self.net(x)

    @property
    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())


def get_mnist_loaders(batch_size: int = 128):
    """Load MNIST as flattened 784-dim vectors."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
        transforms.Lambda(lambda x: x.view(-1)),  # Flatten to 784
    ])
    train_ds = datasets.MNIST("data", train=True, download=True, transform=transform)
    val_ds = datasets.MNIST("data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, val_loader


def build_cortexlet(connectome_name: str, state_dim: int, num_steps: int):
    """Build a CortexletNetwork for MNIST."""
    connectome = Connectome.from_bundled(connectome_name)
    n = connectome.num_regions

    # Map visual regions to input, prefrontal/executive to output
    # For toy20: first 4 regions (visual), last 4 (subcortical/prefrontal)
    # For tvb76: use first ~19 regions as input, last ~19 as output
    quarter = max(1, n // 4)
    input_regions = list(range(quarter))
    output_regions = list(range(n - quarter, n))

    model = CortexletNetwork(
        connectome=connectome,
        state_dim=state_dim,
        num_steps=num_steps,
        task_input_dim=784,
        task_output_dim=10,
        input_region_indices=input_regions,
        output_region_indices=output_regions,
    )
    return model


def run_experiment(
    connectome_name: str = "tvb76",
    state_dim: int = 48,
    num_steps: int = 4,
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 1e-3,
    device: str = "cuda",
):
    """Run the full MNIST experiment."""
    print("=" * 70)
    print("CORTEXLET MNIST EXPERIMENT")
    print("=" * 70)

    # Data
    train_loader, val_loader = get_mnist_loaders(batch_size)
    print(f"Data: {len(train_loader.dataset)} train, {len(val_loader.dataset)} val")

    # Cortexlet model
    print(f"\nBuilding CortexletNetwork (connectome={connectome_name}, "
          f"state_dim={state_dim}, steps={num_steps})...")
    model = build_cortexlet(connectome_name, state_dim, num_steps)
    print(model)

    # MLP baseline
    mlp = MLPBaseline(784, 10, target_params=model.num_parameters)
    print(f"\nMLP Baseline: {mlp.num_parameters:,} params "
          f"(cortexlet: {model.num_parameters:,} params)")

    # Train Cortexlet
    print("\n" + "-" * 70)
    print("Training CortexletNetwork")
    print("-" * 70)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    trainer = CortexletTrainer(model, optimizer, nn.CrossEntropyLoss(), device)
    cortexlet_metrics = trainer.fit(train_loader, val_loader, epochs)

    # Train MLP
    print("\n" + "-" * 70)
    print("Training MLP Baseline")
    print("-" * 70)
    mlp_optimizer = torch.optim.Adam(mlp.parameters(), lr=lr)
    mlp_trainer = CortexletTrainer(mlp, mlp_optimizer, nn.CrossEntropyLoss(), device)
    mlp_metrics = mlp_trainer.fit(train_loader, val_loader, epochs)

    # Summary
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    c_best = max(cortexlet_metrics.history, key=lambda x: x["val_acc"])
    m_best = max(mlp_metrics.history, key=lambda x: x["val_acc"])
    print(f"CortexletNetwork: best val acc = {c_best['val_acc']:.4f} "
          f"(epoch {c_best['epoch']})")
    print(f"MLP Baseline:     best val acc = {m_best['val_acc']:.4f} "
          f"(epoch {m_best['epoch']})")
    print(f"Parameters:       cortexlet={model.num_parameters:,}, "
          f"mlp={mlp.num_parameters:,}")

    return cortexlet_metrics, mlp_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MNIST with brain-structured network")
    parser.add_argument("--connectome", default="tvb76", help="Connectome name")
    parser.add_argument("--state-dim", type=int, default=48)
    parser.add_argument("--num-steps", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    run_experiment(
        connectome_name=args.connectome,
        state_dim=args.state_dim,
        num_steps=args.num_steps,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
    )
