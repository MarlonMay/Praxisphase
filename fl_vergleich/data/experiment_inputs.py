"""Portable inputs for all MNIST FedAvg implementations. Indices address MNIST(train=True)."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.mnist import dirichlet_partition, iid_partition, split_train_validation
from model.cnn import MNIST_CNN


ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def _publish_once(path, write):
    """Expose a complete file atomically; concurrent preparers reuse the winner."""
    if path.exists():
        return
    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp as stream:
            write(stream)
        try:
            if os.name == "nt":
                # On Windows rename publishes atomically and refuses an existing target.
                os.rename(temp.name, path)
            else:
                os.link(temp.name, path)
        except FileExistsError:
            pass
    finally:
        Path(temp.name).unlink(missing_ok=True)


def _json_bytes(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_inputs(config, seed, dataset, root=ARTIFACTS / "inputs"):
    """Return a run manifest; weights and allocations are shared across run budgets."""
    folder = Path(root) / "mnist-cnn-v1"
    folder.mkdir(parents=True, exist_ok=True)
    split = config.PARTITION_TYPE
    if split not in ("iid", "dirichlet"):
        raise ValueError(f"Unknown partition type: {split!r}")
    fraction = getattr(config, "VALIDATION_FRACTION", 0.1)
    val_seed = getattr(config, "VALIDATION_SEED", 42)
    alpha = config.DIRICHLET_ALPHA if split == "dirichlet" else None
    if alpha is not None and (not np.isfinite(alpha) or alpha <= 0):
        raise ValueError("Dirichlet alpha must be finite and positive.")

    holdout = f"n{len(dataset)}-val{fraction}-seed{val_seed}"
    allocation = split if alpha is None else f"dirichlet-{alpha}"
    weights = folder / f"initial-seed{seed}.pt"
    validation = folder / f"{holdout}.json"
    partition = folder / f"{holdout}-{config.NUM_CLIENTS}clients-{allocation}-seed{seed}.json"

    def write_weights(stream):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            torch.save(MNIST_CNN().cpu().state_dict(), stream)

    _publish_once(weights, write_weights)
    if not validation.exists() or not partition.exists():
        train_set, val_set = split_train_validation(dataset, fraction, val_seed)
        _publish_once(validation, lambda stream: stream.write(_json_bytes(val_set.indices.tolist())))

        def write_partition(stream):
            # Match the original reference's NumPy sequence without touching global RNG state.
            rng = np.random.RandomState(seed)
            if split == "iid":
                subsets = iid_partition(train_set, config.NUM_CLIENTS, rng)
            else:
                subsets = dirichlet_partition(train_set, config.NUM_CLIENTS, alpha, rng)
            clients = [train_set.indices[subset.indices].tolist() for subset in subsets]
            payload = {"client_indices": clients, "sample_counts": list(map(len, clients))}
            if hasattr(dataset, "targets"):
                labels = np.asarray(dataset.targets)
                payload["label_histograms"] = [
                    np.bincount(labels[ids], minlength=10).tolist() for ids in clients
                ]
            stream.write(_json_bytes(payload))

        _publish_once(partition, write_partition)

    plan = {
        "version": 1, "dataset": "MNIST", "model": "MNIST_CNN", "train_size": len(dataset),
        "seed": seed, "split": split, "alpha": alpha, "num_clients": config.NUM_CLIENTS,
        "validation_fraction": fraction, "validation_seed": val_seed, "test_split": "official",
        "rounds": config.ROUNDS, "local_epochs": config.LOCAL_EPOCHS, "batch_size": config.BATCH_SIZE,
        "optimizer": {"name": "Adam", "lr": config.LEARNING_RATE, **getattr(config, "ADAM_OPTIONS", {})},
        "optimizer_reset": "each_client_each_round", "aggregation": "sample_weighted",
        "participation": "all_nonempty", "shuffle": "numpy-pcg64(seed,round,client,epoch); zero-based",
        "plateau_thresholds": list(getattr(config, "PLATEAU_THRESHOLDS", (0.01, 0.02, 0.05))),
    }
    if getattr(config, "PROFILE", None) == "smoke":
        plan["test_split"] = "official_first_32"
    plan_id = hashlib.sha256(_json_bytes(plan)).hexdigest()[:16]
    manifest = folder / f"run-{allocation}-seed{seed}-{plan_id}.json"
    plan["files"] = {key: {"path": path.name, "sha256": _digest(path)}
                     for key, path in (("weights", weights), ("validation", validation), ("partition", partition))}
    encoded = json.dumps(plan, indent=2).encode("utf-8")
    _publish_once(manifest, lambda stream: stream.write(encoded))
    if json.loads(manifest.read_bytes()) != json.loads(encoded):
        raise ValueError(f"Existing manifest no longer matches the shared inputs: {manifest}")
    return manifest


@dataclass
class ExperimentInputs:
    plan: dict
    initial_state: dict
    validation_indices: list
    client_indices: list


def load_inputs(manifest, dataset_size):
    """Load the exact saved files, verifying their hashes and original MNIST index coverage."""
    manifest = Path(manifest)
    plan = json.loads(manifest.read_text(encoding="utf-8"))
    if plan["version"] != 1 or plan["train_size"] != dataset_size:
        raise ValueError(f"Incompatible dataset size or input format in {manifest}")
    paths = {}
    for key, file in plan["files"].items():
        path = manifest.parent / file["path"]
        if _digest(path) != file["sha256"]:
            raise ValueError(f"Shared input checksum mismatch: {path}")
        paths[key] = path
    validation = json.loads(paths["validation"].read_bytes())
    partition = json.loads(paths["partition"].read_bytes())
    clients = partition["client_indices"]
    indices = validation + [i for client in clients for i in client]
    if (len(clients) != plan["num_clients"] or list(map(len, clients)) != partition["sample_counts"]
            or sorted(indices) != list(range(dataset_size))):
        raise ValueError(f"Invalid allocation of training or validation examples in {manifest}")
    state = torch.load(paths["weights"], map_location="cpu", weights_only=True)
    return ExperimentInputs(plan, state, validation, clients)


def client_loader(subset, batch_size, seed, round_index, client_id, epoch):
    """Same zero-based client/round/epoch gives the same order in every framework."""
    rng = np.random.Generator(np.random.PCG64([seed, round_index, client_id, epoch]))
    return DataLoader(subset, batch_size=batch_size, sampler=rng.permutation(len(subset)).tolist())
