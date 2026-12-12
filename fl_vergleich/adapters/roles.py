"""Local subprocess lifetime and round handoff shared by OpenFL and FATE."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep

import torch


def publish(path, value):
    temp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(value, temp)
    else:
        temp.write_text(json.dumps(value), encoding="utf-8")
    temp.replace(path)


def wait_for(path, processes=(), timeout=3600):
    deadline = monotonic() + timeout
    while not path.exists():
        for proc, log in processes:
            if proc.poll() is not None and (proc.returncode or all(p.poll() is not None for p, _ in processes)):
                if path.exists():
                    return
                raise RuntimeError(f"Role exited before {path.name}: {log.read_text(errors='replace')[-2500:]}")
        if monotonic() > deadline:
            raise TimeoutError(f"Timed out waiting for {path.name}")
        sleep(0.05)


class Roles:
    def __init__(self, work, bench):
        self.work = work
        self.bench = bench
        repo = Path(__file__).resolve().parents[1]
        self.env = dict(os.environ, FL_BENCH_MANIFEST=str(bench.manifest), FL_BENCH_WORK=str(work),
                        FL_BENCH_PROBE=str(int(bench.probe)), PYTHONPATH=os.pathsep.join([str(repo), str(repo.parent)]),
                        PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
                        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        if bench.device == "cpu":
            self.env["CUDA_VISIBLE_DEVICES"] = ""
        self.processes = []

    def start(self, name, cmd, cwd):
        log = self.work / f"{name}.log"
        with log.open("w") as stream:
            proc = subprocess.Popen(cmd, cwd=cwd, env=self.env, stdout=stream, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        self.processes.append((proc, log))

    def step(self, model, rnd, meter):
        (self.work / f"go-{rnd}").touch()
        state = self.work / f"global-{rnd}.pt"
        wait_for(state, self.processes, timeout=120 if self.bench.probe else 3600)
        intervals = []
        for client in self.bench.ids:
            path = self.work / f"train-{rnd}-{client}.json"
            wait_for(path, self.processes)
            intervals.append(json.loads(path.read_bytes()))
        # Wall-clock union; concurrent clients must not count twice.
        end = 0
        for begin, stop in sorted(intervals):
            meter.train_time += max(0, stop - max(begin, end))
            end = max(end, stop)
        timing = self.work / f"aggregate-{rnd}.json"
        wait_for(timing, self.processes)
        meter.aggregation_time = json.loads(timing.read_bytes())
        return torch.load(state, map_location="cpu", weights_only=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, tb):
        try:
            if exc_type is None:
                for proc, log in self.processes:
                    if proc.wait(timeout=90):
                        raise RuntimeError(log.read_text(errors="replace")[-2500:])
        finally:
            for proc, _ in self.processes:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
