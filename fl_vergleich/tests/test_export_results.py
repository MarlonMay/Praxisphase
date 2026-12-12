import json
from datetime import datetime
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from config import get_config
from util.export_results import build_report, main as export_main
from util.html_report import render
from util.run_results import create_run_directory, run_attempt, save_round, validate_metrics, write_record


class ExportTests(unittest.TestCase):
    def test_run_directory_order_and_collision(self):
        with patch("util.run_results.datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 14, 17, 8)
            first = create_run_directory(self.root, "pilot")
            second = create_run_directory(self.root, "pilot")
        self.assertEqual(first.name, "pilot-17-08-14-12-2026")
        self.assertEqual(second.name, "pilot-17-08-14-12-2026-2")

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def fixture(self, method, seed, *, split="iid", alpha=0.5):
        config = vars(get_config("benchmark", split=split, alpha=alpha, seeds=[seed]))
        config.update(PROFILE="benchmark", DEVICE="cpu")
        rnd = {"accuracy": 0.9, "loss": 0.1, "round_time": seed - 40,
               "train_time": 1, "evaluation_time": 0.1, "aggregation_time": 0.1,
               "overhead_time": 0.2, "memory": 500}
        metrics = {k: [v] * 20 for k, v in rnd.items()}
        plateau = {"round": None, "elapsed_seconds": None, "recovery_round": None}
        metrics.update(evaluation_split="validation", test_accuracy=0.8, test_loss=0.2,
                       end_to_end_time=110, total_time=100, peak_gpu_memory=[None] * 20,
                       plateaus={str(t): plateau.copy() for t in config["PLATEAU_THRESHOLDS"]})
        return {"config": config, "method": f"{method}-{split}", "seed": seed, "torch": "cpu-test",
                "device": "cpu", "input_manifest": f"inputs/{split}-{seed}.json", "metrics": metrics}

    def put(self, record, folder="benchmark-first"):
        directory = self.root / folder
        directory.mkdir(exist_ok=True)
        path = directory / f"{record['method']}-seed{record['seed']}.json"
        write_record(path, record)
        return path

    def test_complete_groups_paired_math_and_threshold_counts(self):
        for seed in range(42, 47):
            reference = self.fixture("FedAvg", seed)
            self.put(reference)
            candidate = self.fixture("Flower", seed, alpha=seed)  # IID ignores alpha.
            candidate["metrics"]["round_time"] = [reference["metrics"]["round_time"][0] + seed - 41] * 20
            if seed < 44:
                candidate["metrics"]["plateaus"]["0.01"].update(round=10, elapsed_seconds=seed)
            self.put(candidate)
        result = build_report([self.root])
        self.assertEqual(result["issues"], [])
        self.assertEqual(len(result["groups"]), 2)
        flower = next(g for g in result["groups"] if g["group"]["method"] == "Flower-iid")
        self.assertEqual(flower["status"], "complete")
        self.assertEqual(flower["final"]["test_accuracy"]["n"], 5)
        self.assertEqual(flower["rounds"][0]["peak_gpu_memory"]["n"], 0)
        plateau = flower["plateaus"]["0.01"]
        self.assertEqual((plateau["reached"], plateau["not_reached"], plateau["elapsed_seconds"]["n"]), (2, 3, 2))
        pair, = result["paired_differences"]
        # Five paired differences [1,2,3,4,5]: sum of squared deviations = 10.
        self.assertEqual(pair["rounds"][19]["round_time"], {"mean": 3, "sd": sqrt(10 / 4), "n": 5})
        page = render(result)
        self.assertIn('<th scope="col">Runde</th><th scope="col">Mittelwert über Seeds</th>', page)
        self.assertIn("Gepaarter Vergleich", page)
        self.assertIn("<td>20</td><td>3 s</td><td>1,581 s</td><td>5 von 5</td>", page)
        self.assertIn("<td>1 %</td><td>Zeit bis Plateau</td><td>42,5 s</td><td>0,707 s</td><td>2 von 5</td>", page)
        self.assertIn("<td>Finale Testgenauigkeit</td><td>0 Prozentpunkte</td>", page)

    def test_html_export_cli_separates_single_example_from_benchmark(self):
        source = self.put(self.fixture("Flower", 42))
        json_path, example = self.root / "summary.json", self.root / "example.html"
        with patch("sys.argv", ["export", str(source), "--output", str(json_path)]):
            export_main()
        group, = json.loads(json_path.read_bytes())["groups"]
        self.assertEqual(group["status"], "incomplete")
        overview = json_path.with_suffix(".html").read_text(encoding="utf-8")
        self.assertIn("<td>Offen</td>", overview)
        self.assertNotIn("Finale Testgenauigkeit", overview)
        with patch("sys.argv", ["export", str(source), "--example-html", str(example)]):
            export_main()
        page = example.read_text(encoding="utf-8")
        self.assertIn('<th scope="col">Runde</th><th scope="col">Messwert</th>', page)
        self.assertIn("Einzelbeispiel", page)
        self.assertIn("<td>Finale Testgenauigkeit</td><td>80 %</td><td>—</td><td>1 von 1</td>", page)
        self.assertIn("<td>1 %</td><td>Plateau-Runde</td><td>—</td><td>—</td><td>0 von 1</td>", page)

    def test_abort_and_retry(self):
        for seed in range(42, 46):
            self.put(self.fixture("FedAvg", seed))
        record = self.fixture("FedAvg", 46)
        path = self.put(record)

        def abort():
            save_round(path, 1, 0.9, 0.1, {"round_time": 4})
            raise RuntimeError("interrupted during round 2")

        with self.assertRaisesRegex(RuntimeError, "round 2"):
            run_attempt(path, record, abort)
        failed = json.loads(path.read_bytes())
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["last_completed_round"], 1)
        self.assertEqual(failed["metrics"]["round_time"], [4])
        self.assertIn("round 2", failed["error"]["message"])
        group, = build_report([self.root])["groups"]
        self.assertEqual(group["missing_seeds"], [46])
        self.assertNotIn("rounds", group)
        retry = self.fixture("FedAvg", 46)
        result = retry["metrics"]
        retry_path = self.put(retry, "benchmark-retry")
        run_attempt(retry_path, retry, lambda: result)
        report = build_report([self.root])
        group, = report["groups"]
        self.assertEqual(group["status"], "complete")
        self.assertEqual(group["rounds"][0]["round_time"], {"mean": 4, "sd": sqrt(2.5), "n": 5})
        self.assertEqual(len(report["raw_runs"]), 6)

    def test_missing_invalid_or_duplicate_excludes_entire_seed(self):
        for seed in range(42, 47):
            record = self.fixture("FedAvg", seed)
            if seed == 43:
                record["metrics"]["loss"].pop()
            if seed == 44:
                del record["metrics"]["test_loss"]
            if seed == 45:
                del record["metrics"]["plateaus"]["0.02"]
            if seed == 46:
                self.put(record, "duplicate")
            self.put(record)
        report = build_report([self.root])
        group, = report["groups"]
        self.assertEqual(group["seeds"], [42])
        self.assertEqual(group["status"], "incomplete")
        self.assertNotIn("final", group)
        self.assertEqual(len(report["issues"]), 4)

    def test_diagnostics_alpha_and_manifest_mismatch(self):
        for seed in range(42, 47):
            self.put(self.fixture("FedAvg", seed, split="dirichlet"))
            ext = self.fixture("OpenFL", seed, split="dirichlet")
            if seed == 43:
                ext["input_manifest"] = "different.json"
            self.put(ext)
        self.put(self.fixture("OpenFL", 42, split="dirichlet", alpha=0.1), "alpha")
        pilot = self.fixture("Flower", 42)
        pilot["config"]["PROFILE"] = "pilot"
        self.put(pilot)
        report = build_report([self.root])
        self.assertEqual(len(report["groups"]), 4)
        self.assertEqual(report["paired_differences"], [])
        statuses = sorted(g["status"] for g in report["groups"])
        self.assertEqual(statuses, ["complete", "complete", "diagnostic", "incomplete"])

    def test_cuda_requires_gpu_metrics_and_central_has_no_aggregation(self):
        record = self.fixture("FedAvg", 42)
        record["device"] = "cuda"
        with self.assertRaisesRegex(ValueError, "peak_gpu_memory"):
            validate_metrics(record)
        record.update(device="cpu", method="Central")
        record["metrics"]["aggregation_time"] = [None] * 20
        validate_metrics(record)
        record["metrics"]["plateaus"]["0.05"]["elapsed_seconds"] = 2
        with self.assertRaisesRegex(ValueError, "invalid plateau"):
            validate_metrics(record)

    def test_runner_rejects_missing_metric_after_last_round(self):
        import main

        measured = self.fixture("FedAvg", 42)["metrics"]
        del measured["test_loss"]

        def fake_run(*, manifest, checkpoints, progress):
            for rnd in range(1, 21):
                save_round(progress, rnd, 0.9, 0.1, {"round_time": 2})
            return measured

        args = ["main", "--profile", "benchmark", "--framework", "fedavg",
                "--device", "cpu", "--seeds", "42", "--no-plots"]
        with patch("sys.argv", args), patch.dict("os.environ"), patch.object(main, "ARTIFACTS", self.root), \
                patch.object(main, "load_mnist", return_value=(None, None)), \
                patch.object(main, "prepare_inputs", return_value=self.root / "inputs" / "fixture.json"), \
                patch.object(main.FLExperiment, "run", side_effect=fake_run):
            with self.assertRaisesRegex(ValueError, "test_loss"):
                main.main()
        attempt, = self.root.rglob("*-seed42.json")
        failed = json.loads(attempt.read_bytes())
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["last_completed_round"], 20)
        self.assertEqual(failed["input_manifest"], "inputs/fixture.json")
        self.assertEqual(failed["metrics"]["test_accuracy"], 0.8)
        group, = build_report([self.root])["groups"]
        self.assertEqual(group["n_valid"], 0)
        html, = attempt.parent.glob("*.html")
        self.assertIn("Fehlgeschlagen", html.read_text(encoding="utf-8"))

    def test_pilot_writes_timestamped_html_for_requested_seeds_without_plots(self):
        import main

        args = ["main", "--profile", "pilot", "--framework", "fedavg", "--device", "cpu",
                "--seeds", "42", "91", "--rounds", "20", "--no-plots"]
        metrics = self.fixture("FedAvg", 42)["metrics"]
        with patch("sys.argv", args), patch.dict("os.environ"), patch.object(main, "ARTIFACTS", self.root), \
                patch.object(main, "load_mnist", return_value=(None, None)), \
                patch.object(main, "prepare_inputs", return_value=self.root / "fixture.json"), \
                patch.object(main.FLExperiment, "run", return_value=metrics):
            main.main()
        html, = self.root.rglob("*.html")
        for suffix in ("accuracy", "loss", "round_time", "peak_ram"):
            self.assertTrue((html.parent / f"plot_{suffix}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertRegex(html.name, r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}Z_pilot_FedAvg_cpu_iid_")
        self.assertIn("20r_2ep_batch32_lr0.001_seeds-42-91", html.name)
        page = html.read_text(encoding="utf-8")
        self.assertIn("<title>Pilot · FedAvg · CPU · iid", page)
        self.assertIn("Seeds 42, 91", page)
        self.assertIn("<td>Finale Testgenauigkeit</td><td>80 %</td><td>0 Prozentpunkte</td><td>2 von 2</td>", page)


if __name__ == "__main__":
    unittest.main()
