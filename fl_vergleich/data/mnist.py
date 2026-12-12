import torch
from pathlib import Path
from torchvision import datasets
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler, Subset
import numpy as np

class PreparedMNIST(Dataset):
    """CPU tensors in original MNIST order, including the channel dimension."""

    def __init__(self, dataset):
        self.images = dataset.data.unsqueeze(1).to(torch.get_default_dtype())
        self.images.div_(255).sub_(0.1307).div_(0.3081)
        self.targets = dataset.targets

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        if isinstance(index, list):
            ids = torch.as_tensor(index, dtype=torch.long)
            return self.images.index_select(0, ids), self.targets.index_select(0, ids)
        return self.images[index], self.targets[index]


def load_mnist():
    root = Path(__file__).resolve().parent
    train = PreparedMNIST(datasets.MNIST(root=root, train=True, download=True))
    test = PreparedMNIST(datasets.MNIST(root=root, train=False, download=True))
    return train, test


def minibatch_loader(dataset, batch_size, *, sampler=None, shuffle=False):
    base = dataset
    while isinstance(base, Subset):
        base = base.dataset
    if not isinstance(base, PreparedMNIST):
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler, shuffle=shuffle)

    if sampler is None:
        sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    # Subset maps the list of batch positions back to original MNIST indices.
    # Disable automatic collation: the dataset already returns a complete batch.
    batches = BatchSampler(sampler, batch_size, drop_last=False)
    return DataLoader(dataset, sampler=batches, batch_size=None)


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
