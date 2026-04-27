import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np

def load_mnist():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    return train_dataset, test_dataset


# IID Partition
def iid_partition(dataset, num_clients):
    indices = np.random.permutation(len(dataset))
    split = np.array_split(indices, num_clients)
    return [Subset(dataset, idx) for idx in split]


# Non-IID Partition (Label skew) für später wenn fl steht
def noniid_partition(dataset, num_clients):
    targets = np.array(dataset.targets)
    indices = np.argsort(targets)

    split = np.array_split(indices, num_clients)
    return [Subset(dataset, idx) for idx in split]
