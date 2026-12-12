"""FedML's native single-process FedAvg orchestration with independent CPU snapshots."""
from copy import deepcopy
from importlib.metadata import version
from types import SimpleNamespace

import torch
from fedml.core.mlops import MLOpsStore
from fedml.simulation.sp.fedavg.fedavg_api import FedAvgAPI

from adapters.benchmark import Benchmark, datasets


class Simulation(FedAvgAPI):
    def _aggregate(self, updates):
        if [count for count, _ in updates] != self.expected_counts:
            raise ValueError("FedML sample counts do not match the client allocation")
        with self.meter.phase("aggregation_time"):
            return super()._aggregate(updates)

    def _local_test_on_all_clients(self, round_idx):
        # The coordinator evaluates the aggregate once on the shared validation set.
        pass


def _execute(manifest, checkpoints, probe, progress=None):
    bench = Benchmark(manifest, probe)
    n = len(bench.ids)
    args = SimpleNamespace(dataset="mnist", model="cnn", comm_round=1, client_num_in_total=n,
                           client_num_per_round=n, client_optimizer="adam", learning_rate=bench.plan["optimizer"]["lr"],
                           weight_decay=bench.plan["optimizer"]["weight_decay"], epochs=bench.plan["local_epochs"],
                           batch_size=bench.plan["batch_size"], frequency_of_the_test=1, enable_wandb=False,
                           using_mlops=False, is_mobile=0, federated_optimizer="FedAvg")
    local = {rank: bench.clients[i] for rank, i in enumerate(bench.ids)}
    data = [sum(bench.counts), len(bench.validation.dataset), None, bench.validation,
            dict(enumerate(bench.counts)), local, dict.fromkeys(local, bench.validation), 10]
    MLOpsStore.mlops_args = args
    simulation = Simulation(args, torch.device(bench.device), data, bench.model())
    simulation.expected_counts = bench.counts
    trainer = simulation.model_trainer
    export = trainer.get_model_params
    trainer.get_model_params = lambda: deepcopy(export())

    def step(model, rnd, meter):
        trainer.set_model_params(model.state_dict())
        simulation.meter = meter

        def local_train(subset, device, args):
            client_id = bench.ids[trainer.id]
            if subset is not bench.clients[client_id]:
                raise ValueError("FedML passed an unexpected local dataset")
            with meter.phase("train_time"):
                bench.local_update(trainer.model, client_id, rnd)

        trainer.train = local_train
        simulation.train()
        return trainer.get_model_params()

    return bench.execute(step, "fedml", checkpoints, progress)


def run(manifest, checkpoints=None, progress=None):
    return _execute(manifest, checkpoints, False, progress)


def check_inputs(manifest):
    _execute(manifest, None, True)


def runtime(manifest):
    return {"fedml": version("fedml"), "backend": "single-process FedAvgAPI",
            "concurrent_clients": 1, "torch_threads": 1, "weight_export": "deepcopy"}
