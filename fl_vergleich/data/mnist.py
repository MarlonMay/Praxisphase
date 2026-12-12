import torch
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import os

def load_mnist():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(
        root=Path(__file__).resolve().parent,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root=Path(__file__).resolve().parent,
        train=False,
        download=True,
        transform=transform
    )

    if os.environ.get("FL_BENCH_PROFILE") == "smoke":
        for dataset, limit in ((train_dataset, 64), (test_dataset, 32)):
            dataset.data = dataset.data[:limit]
            dataset.targets = dataset.targets[:limit]
    return train_dataset, test_dataset


def split_train_validation(dataset, fraction, seed):
    """Hold out fixed validation indices without changing the training RNG."""
    if len(dataset) < 2 or not 0 < fraction < 1:
        raise ValueError("Validation requires at least two examples and a fraction between zero and one.")

    indices = np.random.default_rng(seed).permutation(len(dataset))
    validation_size = max(1, int(len(dataset) * fraction))
    return Subset(dataset, indices[validation_size:]), Subset(dataset, indices[:validation_size])


# IID Partition
def iid_partition(dataset, num_clients, rng=None):
    rng = np.random if rng is None else rng
    indices = rng.permutation(len(dataset))
    split = np.array_split(indices, num_clients)
    return [Subset(dataset, idx) for idx in split]


def dirichlet_partition(dataset, num_clients, alpha, rng=None):
    """Partition shuffled examples into Dirichlet-sized clients without using labels."""
    num_samples = len(dataset)
    if not 1 <= num_clients <= num_samples:
        raise ValueError("Dirichlet partitioning needs at least one sample per client.")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Dirichlet alpha must be finite and positive.")

    rng = np.random if rng is None else rng
    proportions = rng.dirichlet(np.full(num_clients, alpha))
    # Give every client one example, then allocate the remaining examples.
    sizes = 1 + rng.multinomial(num_samples - num_clients, proportions)
    indices = rng.permutation(num_samples)
    split = np.split(indices, np.cumsum(sizes)[:-1])
    return [Subset(dataset, idx) for idx in split]
