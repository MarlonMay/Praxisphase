"""Flower 1.46 local CPU simulation using the benchmark's saved MNIST inputs."""

from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from torch.utils.data import DataLoader, Subset
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import ServerApp
from flwr.serverapp.strategy import FedAvg
from flwr.simulation import run_simulation

from data.experiment_inputs import client_loader, load_inputs
from data.mnist import load_mnist
from model.cnn import MNIST_CNN
from training.train import evaluate, train
from util.plateau import detect_plateaus
from util.round_metrics import RoundMetrics, collect_round_metrics


@lru_cache(maxsize=1)
def datasets():
    return load_mnist()


@lru_cache(maxsize=1)
def _inputs(manifest):
    train_set, _ = datasets()
    return load_inputs(manifest, len(train_set))


def _participants(inputs):
    return [i for i, ids in enumerate(inputs.client_indices) if ids]


def _local_model(arrays, plan):
    model = MNIST_CNN()
    model.load_state_dict(arrays.to_torch_state_dict())
    options = plan["optimizer"].copy()
    if options.pop("name") != "Adam":
        raise ValueError("This adapter implements Adam.")
    return model, torch.optim.Adam(model.parameters(), **options)


client = ClientApp()


@client.train()
def fit(msg, context):
    torch.set_num_threads(1)
    config = msg.content["config"]
    inputs = _inputs(config["manifest"])
    plan = inputs.plan
    client_id = _participants(inputs)[context.node_config["partition-id"]]
    subset = Subset(datasets()[0], inputs.client_indices[client_id])
    model, optimizer = _local_model(msg.content["arrays"], plan)
    start = perf_counter()
    for epoch in range(plan["local_epochs"]):
        batches = client_loader(subset, plan["batch_size"], plan["seed"],
                                config["server-round"] - 1, client_id, epoch)
        train(model, batches, optimizer, "cpu")
    duration = perf_counter() - start
    metrics = MetricRecord({"num-examples": len(subset), "client-id": client_id, "train-seconds": duration})
    return Message(RecordDict({"arrays": ArrayRecord(model.state_dict()), "metrics": metrics}), reply_to=msg)


def _aggregate(strategy, round_no, replies, counts):
    ordered = {}
    for reply in replies:
        if reply.has_error():
            raise RuntimeError(f"Flower client failed: {reply.error.reason}")
        metrics = reply.content["metrics"]
        i = metrics["client-id"]
        if i in ordered or i not in counts or metrics["num-examples"] != counts[i]:
            raise ValueError(f"Unexpected client or sample count in Flower reply for client {i}")
        ordered[i] = reply
    if ordered.keys() != counts.keys():
        raise RuntimeError(f"Missing Flower clients: {sorted(counts.keys() - ordered.keys())}")
    replies = [ordered[i] for i in sorted(ordered)]
    arrays, _ = strategy.aggregate_train(round_no, replies)
    return arrays, sum(reply.content["metrics"]["train-seconds"] for reply in replies)


def _server_run(grid, manifest, checkpoints=None):
    inputs = _inputs(manifest)
    plan = inputs.plan
    counts = {i: len(inputs.client_indices[i]) for i in _participants(inputs)}
    train_set, test_set = datasets()
    validation = DataLoader(Subset(train_set, inputs.validation_indices), batch_size=plan["batch_size"])
    test = DataLoader(test_set, batch_size=plan["batch_size"])
    model = MNIST_CNN()
    arrays = ArrayRecord(inputs.initial_state)
    strategy = FedAvg(fraction_train=1.0, fraction_evaluate=0.0, min_train_nodes=len(counts),
                      min_available_nodes=len(counts), weighted_by_key="num-examples")
    rounds, accuracy, losses, elapsed = [], [], [], []
    start = perf_counter()
    for round_no in range(1, plan["rounds"] + 1):
        with RoundMetrics("cpu") as measurement:
            config = ConfigRecord({"manifest": manifest})
            messages = strategy.configure_train(round_no, arrays, config, grid)
            replies = list(grid.send_and_receive(messages, timeout=3600))
            with measurement.phase("aggregation_time"):
                arrays, measurement.train_time = _aggregate(strategy, round_no, replies, counts)
                model.load_state_dict(arrays.to_torch_state_dict())
            with measurement.phase("evaluation_time"):
                acc, loss = evaluate(model, validation, "cpu")
        elapsed.append(perf_counter() - start)
        rounds.append(measurement.report())
        accuracy.append(acc)
        losses.append(loss)
        if checkpoints is not None:
            torch.save(model.state_dict(), checkpoints / f"flower-{round_no}.pt")
    total_time = elapsed[-1]
    test_accuracy, test_loss = evaluate(model, test, "cpu")
    return {
        "accuracy": accuracy, "loss": losses, "evaluation_split": "validation",
        "plateaus": detect_plateaus(losses, elapsed, plan["plateau_thresholds"]),
        "test_accuracy": test_accuracy, "test_loss": test_loss, "total_time": total_time,
        **collect_round_metrics(rounds),
    }


def check_inputs(manifest):
    """Exercise the message/optimizer boundary without dispatching any client work."""
    inputs = _inputs(str(manifest.resolve()))
    arrays = ArrayRecord(inputs.initial_state)
    model, optimizer = _local_model(arrays, inputs.plan)
    for name, value in model.state_dict().items():
        if not torch.equal(value, inputs.initial_state[name]):
            raise ValueError(f"Flower changed initial weights: {name}")
    if optimizer.state:
        raise ValueError("Expected a fresh optimizer.")
    counts = [len(inputs.client_indices[i]) for i in _participants(inputs)]
    print(f"Flower input check passed: {len(counts)} clients, {sum(counts)} training examples, "
          f"{len(inputs.validation_indices)} validation examples, zero optimizer steps.")


def run(manifest, checkpoints=None):
    manifest = str(manifest.resolve())
    count = len(_participants(_inputs(manifest)))
    server = ServerApp()
    with TemporaryDirectory() as temp:
        metrics_path = Path(temp) / "metrics.json"

        @server.main()
        def execute(grid, context):
            metrics = _server_run(grid, manifest, checkpoints)
            metrics_path.write_text(json.dumps(metrics, allow_nan=False), encoding="utf-8")

        run_simulation(server_app=server, client_app=client, num_supernodes=count,
                       backend_config={"init_args": {"num_cpus": 1},
                                       "client_resources": {"num_cpus": 1, "num_gpus": 0}})
        return json.loads(metrics_path.read_text(encoding="utf-8"))
