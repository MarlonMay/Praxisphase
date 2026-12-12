"""Flower integration checks with preset client updates and zero training steps."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset


@unittest.skipUnless(importlib.util.find_spec("flwr"), "requires the Flower environment")
class FlowerAdapterTests(unittest.TestCase):
    def setUp(self):
        from flwr.supercore.task_identity import TaskIdentity
        # A real Grid establishes this context before constructing Messages.
        identity = patch.multiple(TaskIdentity, _run_id=1, _node_id=1, _task_id=1)
        identity.start()
        self.addCleanup(identity.stop)

    def test_native_aggregate_uses_sample_counts_and_requires_all_clients(self):
        from adapters import flower
        from flwr.app import ArrayRecord, Message, MetricRecord, RecordDict
        from flwr.serverapp.strategy import FedAvg

        def reply(client_id, size, value):
            return Message(RecordDict({
                "arrays": ArrayRecord({"weight": torch.tensor([value])}),
                "metrics": MetricRecord({"client-id": client_id, "num-examples": size, "train-seconds": 0.0}),
            }), dst_node_id=1, message_type="query")

        replies = [reply(1, 24, 6.0), reply(0, 8, 2.0)]
        counts = {0: 8, 1: 24}
        arrays, duration = flower._aggregate(FedAvg(), 1, replies, counts)
        self.assertEqual(arrays.to_torch_state_dict()["weight"].item(), 5.0)
        self.assertEqual(duration, 0)
        for invalid in [replies[:1], replies + replies, [reply(0, 7, 2.0), replies[0]]]:
            with self.assertRaises((ValueError, RuntimeError)):
                flower._aggregate(FedAvg(), 1, invalid, counts)

    def test_client_dispatch_and_server_metrics_without_training(self):
        from adapters import flower
        from data.experiment_inputs import ExperimentInputs, client_loader
        from model.cnn import MNIST_CNN

        dataset = TensorDataset(torch.zeros(16, 1, 28, 28), torch.arange(16) % 10)
        ids = [[8, 7, 6, 5], [], [4, 3, 2, 1, 0]]
        plan = {"seed": 42, "batch_size": 2, "rounds": 2, "local_epochs": 2,
                "optimizer": {"name": "Adam", "lr": 0.001}, "plateau_thresholds": [0.01]}
        inputs = ExperimentInputs(plan, MNIST_CNN().state_dict(), [9, 10], ids)
        seen = []

        class Grid:
            def get_node_ids(self):
                return [101, 102]

            def send_and_receive(self, messages, timeout):
                for msg in messages:
                    partition = msg.metadata.dst_node_id - 101
                    context = SimpleNamespace(node_config={"partition-id": partition})
                    client_id = [0, 2][partition]
                    expected = [list(client_loader(ids[client_id], 2, 42,
                                     msg.content["config"]["server-round"] - 1, client_id, e).sampler)
                                for e in range(2)]

                    def inspect_batch(model, loader, optimizer, device):
                        assert not optimizer.state
                        assert loader.dataset.indices == ids[client_id]
                        assert list(loader.sampler) == expected.pop(0)
                        seen.append(client_id)

                    with patch.object(flower, "train", side_effect=inspect_batch):
                        yield flower.fit(msg, context)

        with TemporaryDirectory() as temp, patch.object(flower, "_inputs", return_value=inputs), \
                patch.object(flower, "datasets", return_value=(dataset, dataset)), \
                patch.object(torch.optim.Adam, "step", side_effect=AssertionError("training is forbidden")):
            metrics = flower._server_run(Grid(), "fixture", Path(temp))
            result = json.loads(json.dumps(metrics, allow_nan=False))
            self.assertEqual(seen.count(0), 4)
            self.assertEqual(seen.count(2), 4)
            for key in ("accuracy", "loss", "round_time", "train_time", "aggregation_time",
                        "evaluation_time", "overhead_time", "memory", "peak_gpu_memory"):
                self.assertEqual(len(result[key]), 2)
            self.assertEqual(result["peak_gpu_memory"], [None, None])
            self.assertEqual(result["evaluation_split"], "validation")
            for i in (1, 2):
                state = torch.load(Path(temp) / f"flower-{i}.pt", weights_only=True)
                for name, value in state.items():
                    torch.testing.assert_close(value, inputs.initial_state[name])
