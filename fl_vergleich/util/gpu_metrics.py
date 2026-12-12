"""Time-aligned PyTorch allocation samples from the coordinator and CUDA workers."""
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic_ns, perf_counter
from uuid import uuid4

import torch


INTERVAL = 0.02
_sample = None
_steps = 0


def sample_allocations():
    if _sample is not None:
        _sample()


def cuda_optimizer_step():
    global _steps
    if _sample is not None:
        _steps += 1
        _sample()


@contextmanager
def observe_cuda(device_usage=False, directory=None):
    global _sample, _steps
    if directory is None:
        directory = os.environ.get("FL_GPU_TRACE")
    if not directory or _sample is not None:
        yield
        return
    device = torch.cuda.current_device()
    stop, lock = Event(), Lock()
    path = Path(directory) / f"{os.getpid()}-{uuid4().hex}.samples"
    with path.open("w") as log:
        previous = None

        def sample():
            nonlocal previous
            with lock:
                used = torch.cuda.memory_allocated(device)
                if used != previous:
                    log.write(f"{monotonic_ns()} {used}\n")
                    previous = used

        baseline = None
        device_peak = 0

        def sample_device():
            nonlocal baseline, device_peak
            free, total = torch.cuda.mem_get_info(device)
            used = total - free
            if baseline is None:
                baseline = used
            device_peak = max(device_peak, used)

        def poll():
            while not stop.wait(INTERVAL):
                sample()
                if device_usage:
                    sample_device()

        sample()
        if device_usage:
            sample_device()
        _steps = 0
        _sample = sample
        thread = Thread(target=poll, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()
            sample()
            if device_usage:
                sample_device()
                (Path(directory) / "device_bytes").write_text(f"{baseline} {device_peak}")
            log.write(f"{monotonic_ns()} 0\n")
            path.with_suffix(".steps").write_text(str(_steps))
            _sample = None


def record_round(start, end):
    directory = os.environ.get("FL_GPU_TRACE")
    if directory:
        with (Path(directory) / "rounds").open("a") as out:
            out.write(f"{start} {end}\n")


def peak_usage(directory):
    # Sum concurrent allocations. Boundaries also observe allocations carried
    # across rounds when no worker changed its allocation at the boundary.
    events = []
    active_pids = set()
    for path in directory.glob("*.samples"):
        previous = 0
        for line in path.read_text().splitlines():
            time, used = map(int, line.split())
            events.append((time, 1, used - previous))
            previous = used
            if used:
                active_pids.add(path.name.split("-")[0])
    windows = (directory / "rounds").read_text().splitlines()
    peaks = [0] * len(windows)
    for i, line in enumerate(windows):
        begin, end = map(int, line.split())
        events.extend([(begin, 0, i), (end, 2, i)])
    current = peak = 0
    rnd = None
    for _, kind, value in sorted(events):
        if kind == 0:
            rnd = value
        elif kind == 2:
            rnd = None
        else:
            current += value
        peak = max(peak, current)
        if rnd is not None:
            peaks[rnd] = max(peaks[rnd], current)
    return peak / 2**20, [p / 2**20 for p in peaks], len(active_pids)


def measure_run(device, run):
    if torch.device(device).type != "cuda":
        start = perf_counter()
        metrics = run()
        metrics.update(end_to_end_time=perf_counter() - start, run_peak_gpu_memory=None)
        return metrics
    with TemporaryDirectory(prefix="fl-gpu-") as tmp:
        os.environ["FL_GPU_TRACE"] = tmp
        try:
            start = perf_counter()
            with observe_cuda(device_usage=True):
                metrics = run()
                torch.cuda.synchronize(device)
            metrics["end_to_end_time"] = perf_counter() - start
        finally:
            os.environ.pop("FL_GPU_TRACE", None)
        peak, rounds, processes = peak_usage(Path(tmp))
        baseline, device_peak = map(int, (Path(tmp) / "device_bytes").read_text().split())
        steps_by_pid = {}
        for path in Path(tmp).glob("*.steps"):
            pid = path.name.split("-")[0]
            steps_by_pid[pid] = steps_by_pid.get(pid, 0) + int(path.read_text())
    if len(rounds) != len(metrics["round_time"]) or not peak:
        raise RuntimeError("Incomplete CUDA allocation measurements")
    metrics.update(run_peak_gpu_memory=peak, coordinator_peak_gpu_memory=metrics["peak_gpu_memory"],
                   peak_gpu_memory=rounds, cuda_processes_observed=processes,
                   device_used_baseline_mib=baseline / 2**20, device_used_peak_mib=device_peak / 2**20,
                   cuda_training_steps=sum(steps_by_pid.values()),
                   cuda_training_processes=sum(n > 0 for n in steps_by_pid.values()),
                   gpu_sample_interval_seconds=INTERVAL, gpu_model=torch.cuda.get_device_name(device),
                   cuda_runtime=torch.version.cuda,
                   gpu_memory_scope="sampled sum of live PyTorch tensor allocations in benchmark processes (MiB)")
    return metrics
