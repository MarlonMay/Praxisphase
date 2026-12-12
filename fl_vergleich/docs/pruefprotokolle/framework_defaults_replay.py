"""CPU controls for the audited entry points. No dataset, gradients or optimizer steps."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch


def fate_parties(ctx):
    from fate.ml.aggregator.secure_aggregator import SecureAggregatorClient, SecureAggregatorServer

    for mode, expected in (("default", 4.), ("weighted_mean", 5.)):
        channel = ctx.sub_ctx(mode)
        if ctx.is_on_arbiter:
            server = SecureAggregatorServer(channel, aggregator_name="fedavg")
            server.model_aggregation(channel)
            continue
        count, value = (8, 2.) if ctx.is_on_guest else (24, 6.)
        options = {} if mode == "default" else {"aggregate_type": mode}
        aggregator = SecureAggregatorClient(channel, aggregator_name="fedavg", sample_num=count, **options)
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(value)
        aggregator.model_aggregation(channel, model)
        result = model.weight.item()
        assert abs(result - expected) < 1e-5, (mode, result)
        print(f"FATE {ctx.local.party}: {mode}={result:.8f}", flush=True)


def openfl_reset():
    import openfl
    from adapters import openfl as adapter
    from adapters.benchmark import Benchmark
    from config import get_config

    template = Path(openfl.__file__).resolve().parent.parent / "openfl-workspace/torch/mnist"
    sys.path.insert(0, str(template))
    from src.taskrunner import TemplateTaskRunner

    settings = get_config("benchmark")
    bench = Benchmark.__new__(Benchmark)
    bench.plan = {"optimizer": dict(name="Adam", lr=settings.LEARNING_RATE, **settings.ADAM_OPTIONS)}
    for name, runner, expected in (("template", TemplateTaskRunner, 1), ("adapter", adapter.Runner, 0)):
        model = torch.nn.Linear(1, 1, bias=False)
        obj = SimpleNamespace(model=model, optimizer=bench.optimizer(model))
        obj.optimizer.state[model.weight] = {
            "step": torch.tensor(1.), "exp_avg": torch.ones_like(model.weight),
            "exp_avg_sq": torch.ones_like(model.weight)}
        with patch.object(adapter, "_bench", return_value=bench):
            runner.reset_opt_vars(obj)
        remaining = len(obj.optimizer.state)
        assert remaining == expected, (name, remaining)
        print(f"OpenFL {name}: Adam state entries before=1 after={remaining}")


def fedml_reduce():
    from fedml.simulation.sp.fedavg.fedavg_api import FedAvgAPI
    from training.fedavg import fed_avg

    states = [{"w": torch.tensor([v])} for v in (2., 6.)]
    counts = [8, 24]
    reference = fed_avg(states, counts)["w"].item()
    result = FedAvgAPI._aggregate(FedAvgAPI.__new__(FedAvgAPI), list(zip(counts, states)))["w"].item()
    assert result == reference == 5.
    print(f"FedML default={result}, FedAvg reference={reference}")


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode == "fate":
        from fate.arch.launchers.multiprocess_launcher import launch
        launch(fate_parties)
    elif mode == "openfl":
        openfl_reset()
    elif mode == "fedml":
        fedml_reduce()
    else:
        raise SystemExit("Expected fate, openfl or fedml")
