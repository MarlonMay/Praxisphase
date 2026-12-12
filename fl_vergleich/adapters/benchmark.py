"""Shared inputs, local optimizer, evaluation and diagnostics for framework adapters."""
from functools import lru_cache
import os
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import Subset

from data.experiment_inputs import client_loader, load_inputs
from data.mnist import load_mnist, minibatch_loader
from model.cnn import MNIST_CNN
from training.train import evaluate, train
from util.plateau import detect_plateaus
from util.run_results import save_round
from util.round_metrics import RoundMetrics, collect_round_metrics


datasets = lru_cache(maxsize=1)(load_mnist)


class Benchmark:
    def __init__(self, manifest, probe=False):
        self.manifest = Path(manifest).resolve()
        train_set, test_set = datasets()
        inputs = load_inputs(self.manifest, len(train_set))
        self.plan = inputs.plan
        self.initial_state = inputs.initial_state
        self.probe = probe
        self.device = "cpu" if probe else os.environ.get("FL_BENCH_DEVICE", "cpu")
        self.clients = {i: Subset(train_set, ids) for i, ids in enumerate(inputs.client_indices) if ids}
        self.ids = list(self.clients)
        if probe:
            # Use two fixed unequal contributions for the arithmetic/transport check.
            self.ids = self.ids[:2]
        self.counts = [len(self.clients[i]) for i in self.ids]
        if probe:
            self.counts = [8, 24][:len(self.ids)]
        self.rounds = 2 if probe else self.plan["rounds"]
        batch = self.plan["batch_size"]
        self.validation = minibatch_loader(Subset(train_set, inputs.validation_indices), batch_size=batch)
        self.test = minibatch_loader(test_set, batch_size=batch)

    def model(self):
        model = MNIST_CNN()
        model.load_state_dict(self.initial_state)
        return model

    def optimizer(self, model):
        options = self.plan["optimizer"].copy()
        if options.pop("name") != "Adam":
            raise ValueError("Expected Adam in the manifest")
        return torch.optim.Adam(model.parameters(), **options)

    def loader(self, client, rnd, epoch):
        return client_loader(self.clients[client], self.plan["batch_size"], self.plan["seed"], rnd, client, epoch)

    def probe_update(self, model, client, rnd):
        # A different increment per client tests both weighting and round-to-round broadcast.
        with torch.no_grad():
            for value in model.parameters():
                value.add_(2 + 4 * self.ids.index(client))

    def local_update(self, model, client, rnd):
        if self.probe:
            self.probe_update(model, client, rnd)
            return
        model.to(self.device)
        opt = self.optimizer(model)
        for epoch in range(self.plan["local_epochs"]):
            train(model, self.loader(client, rnd, epoch), opt, self.device)
        # Native model exchange uses host tensors, including FATE's secure sum.
        model.cpu()

    def execute(self, step, name, checkpoints=None, progress=None):
        model = self.model()
        rounds, accuracy, loss, elapsed = [], [], [], []
        start = perf_counter()
        for rnd in range(self.rounds):
            with RoundMetrics(self.device) as meter:
                state = step(model, rnd, meter)
                model.load_state_dict(state, strict=True)
                if self.probe:
                    increment = 5 if len(self.ids) == 2 else 2
                    for key, tensor in state.items():
                        torch.testing.assert_close(tensor, self.initial_state[key] + increment * (rnd + 1),
                                                   atol=1e-5, rtol=1e-4)
                else:
                    with meter.phase("evaluation_time"):
                        acc, val_loss = evaluate(model.to(self.device), self.validation, self.device)
                        model.cpu()
                    accuracy.append(acc)
                    loss.append(val_loss)
            elapsed.append(perf_counter() - start)
            rounds.append(meter.report())
            if not self.probe:
                save_round(progress, rnd + 1, acc, val_loss, rounds[-1])
            if checkpoints is not None:
                torch.save(model.state_dict(), checkpoints / f"{name}-{rnd + 1}.pt")
        if self.probe:
            print(f"{name}: verified manifest and two native aggregations; zero optimizer steps.", flush=True)
            return
        test_accuracy, test_loss = evaluate(model.to(self.device), self.test, self.device)
        return {"accuracy": accuracy, "loss": loss, "evaluation_split": "validation",
                "plateaus": detect_plateaus(loss, elapsed, self.plan["plateau_thresholds"]),
                "test_accuracy": test_accuracy, "test_loss": test_loss, "total_time": elapsed[-1],
                **collect_round_metrics(rounds)}
