from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from util.gpu_metrics import measure_run, peak_usage


class GpuMetricsTests(unittest.TestCase):
    def test_round_boundaries_and_overlapping_worker_allocations(self):
        mib = 2 ** 20
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "1-a.samples").write_text(f"1 {4*mib}\n8 {mib}\n15 0\n")
            (root / "2-b.samples").write_text(f"3 {2*mib}\n7 0\n10 {6*mib}\n14 0\n")
            (root / "rounds").write_text("2 5\n9 13\n")
            self.assertEqual(peak_usage(root), (7, [6, 7], 2))

    def test_cpu_timing_does_not_initialize_cuda(self):
        result = measure_run("cpu", lambda: {"total_time": 0.0})
        self.assertGreaterEqual(result["end_to_end_time"], 0)
        self.assertIsNone(result["run_peak_gpu_memory"])
