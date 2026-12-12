"""Replay only the CPU reducers using the frozen installation-test client states."""
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import inspect
import json
from pathlib import Path

import torch
from fedml.simulation.sp.fedavg.fedavg_api import FedAvgAPI

from training.fedavg import fed_avg


ROOT = Path(__file__).resolve().parents[2]
SPIKE = Path.home() / "fl-benchmark-spikes"
PILOT = ROOT / "artifacts/results/pilot-bfgmvtta"


def compare(left, right):
    assert left.keys() == right.keys()
    unequal = total = 0
    largest = 0.0
    for key, tensor in left.items():
        other = right[key]
        assert tensor.shape == other.shape and tensor.dtype == other.dtype == torch.float32
        assert torch.isfinite(tensor).all() and torch.isfinite(other).all()
        total += tensor.numel()
        unequal += int((tensor != other).sum())
        largest = max(largest, float((tensor - other).abs().max()))
    return {"parameters": total, "unequal": unequal, "max_abs_difference": largest}


def replay(states, counts):
    reference = fed_avg(states, counts)
    # The installed reducer needs no trainer. It overwrites the first state,
    # so give each client its own copy even when the fixture is reused.
    updates = [(count, deepcopy(state)) for count, state in zip(counts, states)]
    native = FedAvgAPI._aggregate(FedAvgAPI.__new__(FedAvgAPI), updates)

    # Keep zero initialization and client order from the reference. Change only
    # add_(tensor, alpha=weight) into a separately rounded product and addition.
    separate = {k: torch.zeros_like(v) for k, v in states[0].items()}
    for state, count in zip(states, counts):
        weight = count / sum(counts)
        for key in separate:
            separate[key].add_(state[key] * weight)
    control = compare(separate, native)
    assert control["unequal"] == 0
    return {"counts": counts, "reference_vs_native": compare(reference, native),
            "separate_product_vs_native": control}, reference, native


def main():
    torch.set_num_threads(1)
    path = SPIKE / "mnist-one-round.pt"
    fixture = torch.load(path, map_location="cpu", weights_only=True)
    local = fixture["local"]
    counts = [len(labels) for _, labels in fixture["clients"]]
    assert len(local) == 2 and counts == [8, 24]
    spike, ref, native = replay(local, counts)
    archived = SPIKE / "fedml/global.pt"
    spike["reference_vs_archive"] = compare(ref, fixture["expected"])
    spike["native_vs_archive"] = compare(native, torch.load(archived, map_location="cpu", weights_only=True))
    result = {"torch": str(torch.__version__), "fedml": version("fedml"), "device": "cpu",
              "torch_threads": torch.get_num_threads(),
              "fixture_sha256": sha256(path.read_bytes()).hexdigest(),
              "fedml_global_sha256": sha256(archived.read_bytes()).hexdigest(),
              "native_reducer_source": inspect.getsource(FedAvgAPI._aggregate),
              "reference_reducer_source": inspect.getsource(fed_avg), "installation_replay": spike,
              "five_client_control": {}}
    for split in ("iid", "dirichlet"):
        record = json.loads((PILOT / f"FedML-{split}-seed42.json").read_bytes())
        manifest = ROOT / "artifacts" / record["input_manifest"]
        partition = json.loads(manifest.read_bytes())["files"]["partition"]
        data = (manifest.parent / partition["path"]).read_bytes()
        assert sha256(data).hexdigest() == partition["sha256"]
        counts = json.loads(data)["sample_counts"]
        assert len(counts) == 5
        indices = [0, 1, 0, 1, 0]
        row, _, _ = replay([local[i] for i in indices], counts)
        row["fixture_client_indices"] = indices
        row["input_manifest"] = record["input_manifest"]
        result["five_client_control"][split] = row
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
