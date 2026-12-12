import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from adapters import benchmark
from config import get_config
from data.experiment_inputs import client_loader, prepare_inputs


class SharedAdapterTests(unittest.TestCase):
    def test_round_inputs_optimizer_lifetime_and_results_without_training(self):
        examples = TensorDataset(torch.zeros(50, 1, 28, 28), torch.arange(50) % 10)
        settings = get_config(split="dirichlet", seeds=(42,))
        settings.ROUNDS = 2
        optimizers = []

        with TemporaryDirectory() as temp, patch.object(benchmark, "datasets", return_value=(examples, examples)), \
                patch.object(torch.optim.Adam, "step", side_effect=AssertionError("unexpected optimizer step")):
            path = prepare_inputs(settings, 42, examples, temp)
            bench = benchmark.Benchmark(path)

            def step(model, rnd, meter):
                client = bench.ids[-1]
                epochs = []

                def inspect(local_model, loader, optimizer, device):
                    expected = client_loader(bench.clients[client], settings.BATCH_SIZE, 42,
                                             rnd, client, len(epochs))
                    self.assertEqual(list(loader.sampler), list(expected.sampler))
                    self.assertIs(loader.dataset, bench.clients[client])
                    self.assertEqual(optimizer.param_groups[0]["lr"], settings.LEARNING_RATE)
                    self.assertIs(local_model, model)
                    epochs.append(optimizer)

                with patch.object(benchmark, "train", side_effect=inspect), meter.phase("train_time"):
                    bench.local_update(model, client, rnd)
                self.assertEqual(len(epochs), settings.LOCAL_EPOCHS)
                self.assertTrue(all(opt is epochs[0] for opt in epochs))
                optimizers.append(epochs[0])
                with meter.phase("aggregation_time"):
                    return model.state_dict()

            metrics = bench.execute(step, "fixture", Path(temp))
            self.assertIsNot(optimizers[0], optimizers[1])
            self.assertEqual(metrics["evaluation_split"], "validation")
            for key in ("accuracy", "loss", "memory", "round_time", "train_time", "aggregation_time",
                        "evaluation_time", "overhead_time", "peak_gpu_memory"):
                self.assertEqual(len(metrics[key]), 2)
            self.assertEqual(metrics["peak_gpu_memory"], [None, None])
            json.dumps(metrics, allow_nan=False)
            for rnd in (1, 2):
                state = torch.load(Path(temp) / f"fixture-{rnd}.pt", weights_only=True)
                for key, tensor in bench.initial_state.items():
                    torch.testing.assert_close(state[key], tensor)
