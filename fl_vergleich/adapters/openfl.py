"""OpenFL TaskRunner workspace with a loopback TLS aggregator and one role per client."""
from functools import lru_cache
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import yaml
from openfl.component.aggregator import Aggregator
from openfl.federated import PyTorchDataLoader, PyTorchTaskRunner
from openfl.utilities import Metric

from adapters.benchmark import Benchmark, datasets
from adapters.roles import Roles, publish, wait_for
from training.train import train
from util.gpu_metrics import observe_cuda


@lru_cache(maxsize=1)
def _bench():
    torch.set_num_threads(1)
    return Benchmark(os.environ["FL_BENCH_MANIFEST"], os.environ["FL_BENCH_PROBE"] == "1")


class Digits(PyTorchDataLoader):
    def __init__(self, data_path=None, batch_size=32, **kwargs):
        super().__init__(batch_size, **kwargs)
        self.client = int(data_path or 0)

    def get_train_data_size(self):
        bench = _bench()
        return bench.counts[bench.ids.index(self.client)]

    def get_valid_data_size(self):
        return len(_bench().validation.dataset)

    def get_feature_shape(self):
        return [1, 28, 28]

    def get_num_classes(self):
        return 10

    def get_train_loader(self, **kwargs):
        batches = _bench().loader(self.client, self.rnd, self.epoch)
        self.epoch += 1
        return batches


class Runner(PyTorchTaskRunner):
    def __init__(self, device="cpu", **kwargs):
        super().__init__(device=_bench().device, **kwargs)
        self.model = _bench().model()
        self.optimizer = _bench().optimizer(self.model)

    def reset_opt_vars(self):
        self.optimizer = _bench().optimizer(self.model)

    def train_task(self, col_name, round_num, input_tensor_dict, **kwargs):
        work = Path(os.environ["FL_BENCH_WORK"])
        wait_for(work / f"go-{round_num}")
        self.device = _bench().device
        self.model.to(self.device)
        self.data_loader.rnd, self.data_loader.epoch = round_num, 0
        self.started = None
        result = super().train_task(col_name, round_num, input_tensor_dict, **kwargs)
        publish(work / f"train-{round_num}-{self.data_loader.client}.json", [self.started, self.ended])
        return result

    def train_(self, train_dataloader):
        if self.started is None:
            self.started = perf_counter()
        if _bench().probe:
            _bench().probe_update(self.model, self.data_loader.client, self.data_loader.rnd)
            loss = 0.0
        else:
            loss = train(self.model, train_dataloader, self.optimizer, self.device)
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.ended = perf_counter()
        return Metric(name="loss", value=np.array(loss))


class CheckpointAggregator(Aggregator):
    def _compute_validation_related_task_metrics(self, task_name):
        start = perf_counter()
        metrics = super()._compute_validation_related_task_metrics(task_name)
        if task_name == "train":
            publish(Path(os.environ["FL_BENCH_WORK"]) / f"aggregate-{self.round_number}.json", perf_counter() - start)
        return metrics

    def _save_model(self, round_number, file_path):
        super()._save_model(round_number, file_path)
        if file_path == self.last_state_path:
            tensors = self.tensor_db.get_tensors_by_round_and_tags(round_number + 1, ("model",))
            state = {k.tensor_name.removeprefix("model."): torch.from_numpy(v.copy()) for k, v in tensors.items()}
            publish(Path(os.environ["FL_BENCH_WORK"]) / f"global-{round_number}.pt", state)


def _workspace(roles):
    bench, work = roles.bench, roles.work / "mnist"
    command = [sys.executable, "-m", "adapters.openfl"]

    def fx(*args, cwd=work):
        res = subprocess.run([*command, *args], cwd=cwd, env=roles.env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, timeout=180)
        if res.returncode:
            raise RuntimeError(f"OpenFL {args} failed:\n{res.stdout[-3000:]}")

    fx("workspace", "create", "--prefix", str(work), "--template", "torch/mnist", cwd=roles.work)
    path = work / "plan/plan.yaml"
    plan = yaml.safe_load(path.read_text())
    plan["aggregator"].update(template="adapters.openfl.CheckpointAggregator")
    # OpenFL 1.9's SQLite recovery requires an internal validation score.
    # Our coordinator evaluates centrally and exports the post-aggregation state.
    plan["aggregator"]["settings"].update(rounds_to_train=bench.rounds, persist_checkpoint=False)
    plan["data_loader"]["template"] = "adapters.openfl.Digits"
    plan["data_loader"]["settings"].update(batch_size=bench.plan["batch_size"], collaborator_count=len(bench.ids))
    plan["task_runner"]["template"] = "adapters.openfl.Runner"
    plan["collaborator"]["settings"]["opt_treatment"] = "RESET"
    plan["tasks"]["train"]["kwargs"]["epochs"] = 1 if bench.probe else bench.plan["local_epochs"]
    plan["assigner"].setdefault("settings", {})["task_groups"] = [
        {"name": "learning", "percentage": 1.0, "tasks": ["train"]}
    ]
    path.write_text(yaml.safe_dump(plan))
    fx("plan", "initialize", "-a", "localhost")
    fx("workspace", "certify")
    fx("aggregator", "generate-cert-request", "--fqdn", "localhost")
    fx("aggregator", "certify", "--fqdn", "localhost", "--silent")
    for i in bench.ids:
        name = f"client{i}"
        fx("collaborator", "create", "--data_path", str(i), "-n", name, "--silent")
        fx("collaborator", "generate-cert-request", "-n", name, "--silent")
        fx("collaborator", "certify", "--request-pkg", f"col_{name}_to_agg_cert_request.zip", "--silent")
        fx("collaborator", "certify", "--import", f"agg_to_col_{name}_signed_cert.zip")
    roles.start("aggregator", [*command, "aggregator", "start"], work)
    for i in bench.ids:
        roles.start(f"client{i}", [*command, "collaborator", "start", "-n", f"client{i}"], work)


def _execute(manifest, checkpoints, probe, progress=None):
    bench = Benchmark(manifest, probe)
    with TemporaryDirectory(prefix="openfl-benchmark-") as tmp, Roles(Path(tmp), bench) as roles:
        _workspace(roles)
        return bench.execute(roles.step, "openfl", checkpoints, progress)


def run(manifest, checkpoints=None, progress=None):
    return _execute(manifest, checkpoints, False, progress)


def check_inputs(manifest):
    _execute(manifest, None, True)


def runtime(manifest):
    return {"openfl": version("openfl"), "backend": "TaskRunner gRPC/TLS",
            "client_schedule": "one collaborator per nonempty client", "torch_threads_per_process": 1}


if __name__ == "__main__":
    # fx.entry discovers bare module names including "model", which collides
    # with this repository. Register the installed commands by qualified name.
    from openfl.interface.cli import cli
    from openfl.interface.aggregator import aggregator
    from openfl.interface.collaborator import collaborator
    from openfl.interface.plan import plan
    from openfl.interface.workspace import workspace

    for group in (aggregator, collaborator, plan, workspace):
        cli.add_command(group)
    if sys.argv[1:3] == ["collaborator", "start"]:
        with observe_cuda():
            cli()
    else:
        cli()
