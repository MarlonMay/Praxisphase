"""FATE standalone guest/hosts/arbiter with native weighted secure model aggregation."""
from importlib.metadata import version
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from fate.ml.aggregator.secure_aggregator import SecureAggregatorClient, SecureAggregatorServer

from adapters.benchmark import Benchmark, datasets
from adapters.roles import Roles, publish, wait_for
from util.gpu_metrics import observe_cuda


def party(ctx):
    torch.set_num_threads(1)
    work = Path(os.environ["FL_BENCH_WORK"])
    bench = Benchmark(os.environ["FL_BENCH_MANIFEST"], os.environ["FL_BENCH_PROBE"] == "1")
    if ctx.is_on_arbiter:
        server = SecureAggregatorServer(ctx, aggregator_name="fedavg")
        for rnd in range(bench.rounds):
            channel = ctx.sub_ctx(f"round_{rnd}")
            channel.guest.get("ready")
            channel.hosts.get("ready")
            start = perf_counter()
            server.model_aggregation(channel)
            publish(work / f"aggregate-{rnd}.json", perf_counter() - start)
        return

    with observe_cuda():
        client_rounds(ctx, work, bench)


def client_rounds(ctx, work, bench):
    rank = int(ctx.local.party[1]) - 10000
    client = bench.ids[rank]
    aggregator = SecureAggregatorClient(ctx, aggregator_name="fedavg", aggregate_type="weighted_mean",
                                        sample_num=bench.counts[rank])
    model = bench.model()
    for rnd in range(bench.rounds):
        wait_for(work / f"go-{rnd}")
        start = perf_counter()
        bench.local_update(model, client, rnd)
        publish(work / f"train-{rnd}-{client}.json", [start, perf_counter()])
        channel = ctx.sub_ctx(f"round_{rnd}")
        channel.arbiter.put("ready", True)
        aggregator.model_aggregation(channel, model)
        if ctx.is_on_guest:
            publish(work / f"global-{rnd}.pt", model.state_dict())


def _execute(manifest, checkpoints, probe, progress=None):
    bench = Benchmark(manifest, probe)
    parties = [f"{'guest' if rank == 0 else 'host'}:{10000 + rank}" for rank in range(len(bench.ids))]
    with TemporaryDirectory(prefix="fate-benchmark-") as tmp, Roles(Path(tmp), bench) as roles:
        cmd = [sys.executable, "-m", "adapters.fate", "--parties", *parties, "arbiter:9999", "--log_level", "INFO"]
        roles.start("fate", cmd, tmp)
        return bench.execute(roles.step, "fate", checkpoints, progress)


def run(manifest, checkpoints=None, progress=None):
    return _execute(manifest, checkpoints, False, progress)


def check_inputs(manifest):
    _execute(manifest, None, True)


def runtime(manifest):
    return {"pyfate": version("pyfate"), "backend": "standalone multiprocess secure FedAvg",
            "client_schedule": "one process per nonempty client", "torch_threads_per_process": 1}


if __name__ == "__main__":
    from fate.arch.launchers.multiprocess_launcher import launch
    launch(party)
