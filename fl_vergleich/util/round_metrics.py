from contextlib import contextmanager
from time import monotonic_ns, perf_counter

import torch

from util.memory import BYTES_PER_MIB, PeakRAM
from util.gpu_metrics import record_round, sample_allocations


class RoundMetrics:
    """Time one round and report sampled RAM and peak PyTorch CUDA allocation.

    Phase times are synchronized wall-clock time. Other round time includes
    work between phases, such as client setup and state collection.
    """

    def __init__(self, device):
        self.device = torch.device(device)
        self.ram = PeakRAM()
        self.train_time = 0.0
        self.aggregation_time = None
        self.evaluation_time = 0.0
        self.peak_gpu_memory = None

    def _timestamp(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            sample_allocations()
        return perf_counter()

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            self.gpu_start = monotonic_ns()
            sample_allocations()
        self.ram.__enter__()
        self._start = perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if exc_type is None:
                self.round_time = self._timestamp() - self._start
                if self.device.type == "cuda":
                    peak_bytes = torch.cuda.max_memory_allocated(self.device)
                    self.peak_gpu_memory = peak_bytes / BYTES_PER_MIB
                    sample_allocations()
                    record_round(self.gpu_start, monotonic_ns())
        finally:
            self.ram.__exit__(exc_type, exc_value, traceback)

    @contextmanager
    def phase(self, name):
        start = self._timestamp()
        yield
        elapsed = self._timestamp() - start
        previous = getattr(self, name)
        setattr(self, name, elapsed if previous is None else previous + elapsed)

    def report(self):
        overhead_time = self.round_time - (
            self.train_time + (self.aggregation_time or 0) + self.evaluation_time
        )
        return {
            "round_time": self.round_time,
            "train_time": self.train_time,
            "aggregation_time": self.aggregation_time,
            "evaluation_time": self.evaluation_time,
            "overhead_time": overhead_time,
            "memory": self.ram.peak_bytes / BYTES_PER_MIB,
            "peak_gpu_memory": self.peak_gpu_memory,
        }


def collect_round_metrics(rounds):
    keys = (
        "round_time", "train_time", "aggregation_time", "evaluation_time",
        "overhead_time", "memory", "peak_gpu_memory",
    )
    return {key: [metrics[key] for metrics in rounds] for key in keys}


def format_round_metrics(metrics):
    aggregation = metrics["aggregation_time"]
    gpu = metrics["peak_gpu_memory"]
    return " | ".join([
        f"Round: {metrics['round_time']:.3f}s",
        f"Train: {metrics['train_time']:.3f}s",
        "Aggregate: n/a" if aggregation is None else f"Aggregate: {aggregation:.6f}s",
        f"Eval: {metrics['evaluation_time']:.3f}s",
        f"Other: {metrics['overhead_time']:.3f}s",
        f"Peak RAM: {metrics['memory']:.2f} MiB",
        "Peak GPU: n/a" if gpu is None else f"Peak GPU: {gpu:.2f} MiB",
    ])
