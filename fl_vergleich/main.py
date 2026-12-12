from time import perf_counter
PROCESS_START = perf_counter()

import argparse
import os
import sys
import json
from pathlib import Path
from tempfile import mkdtemp
from importlib import import_module
from importlib.metadata import version

import torch

import config
from data.experiment_inputs import ARTIFACTS, prepare_inputs
from data.mnist import load_mnist
from training.experiment_central import CExperiment
from training.experiment_fedavg import FLExperiment
from util.gpu_metrics import measure_run
from util.run_results import run_attempt, write_record


def main():
    parser = argparse.ArgumentParser(description="Prepare shared MNIST inputs or run a benchmark implementation.")
    parser.add_argument("--profile", choices=("smoke", "pilot", "benchmark"), default="pilot")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Explicit training device; CUDA must be available.")
    parser.add_argument("--split", choices=("iid", "dirichlet", "both"), default=config.PARTITION_TYPE)
    parser.add_argument("--alpha", type=float, default=config.DIRICHLET_ALPHA)
    parser.add_argument("--seeds", type=int, nargs="+", help="Override the profile's ordered seed list.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Write input manifests without training.")
    mode.add_argument("--check-only", action="store_true", help="Check the selected framework without training.")
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument("--framework", choices=("fedavg", "flower", "fedml", "openfl", "fate", "compare"),
                         help="Use compare to run reference and Flower on the same CPU and save round checkpoints.")
    methods.add_argument("--fedavg-only", action="store_true", help="Skip the centralized baseline.")
    parser.add_argument("--rounds", type=int, help="Override the profile's round count for a short pilot.")
    parser.add_argument("--compare-reference", action="store_true", help="Also run the reference and compare round checkpoints.")
    parser.add_argument("--no-plots", action="store_true", help="Save run results without opening plots.")
    args = parser.parse_args()
    framework = "flower" if args.framework == "compare" else args.framework
    names = {"flower": "Flower", "fedml": "FedML", "openfl": "OpenFL", "fate": "FATE"}
    external = framework in names
    compare = args.framework == "compare" or args.compare_reference
    if (args.check_only or compare) and not external:
        parser.error("Choose an external framework for checking or comparison")
    if args.rounds is not None and args.rounds < 1:
        parser.error("--rounds must be positive")
    if external and not args.prepare_only:
        from adapters.runtime import enter_framework_environment
        enter_framework_environment(framework, args.device)
        adapter = import_module(f"adapters.{framework}")
        torch.set_num_threads(1)
    elif args.device == "cuda" and not args.prepare_only and not torch.cuda.is_available():
        from adapters.runtime import enter_framework_environment
        enter_framework_environment("fedml", "cuda")
    if args.device == "cuda":
        torch.set_num_threads(1)
    if args.device == "cuda" and not args.prepare_only and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable in this PyTorch environment")
    os.environ["FL_BENCH_PROFILE"] = args.profile
    splits = ("iid", "dirichlet") if args.split == "both" else (args.split,)
    configs = [config.get_config(args.profile, split=split, alpha=args.alpha, seeds=args.seeds)
               for split in splits]
    for settings in configs:
        if args.rounds is not None:
            settings.ROUNDS = args.rounds
        settings.PROFILE = args.profile
        settings.DEVICE = args.device or ("cpu" if external else settings.DEVICE)
    os.environ["FL_BENCH_DEVICE"] = "cpu" if args.check_only else configs[0].DEVICE
    if external and not args.prepare_only:
        train_dataset, test_dataset = adapter.datasets()
    else:
        train_dataset, test_dataset = load_mnist()
    plotter = None
    training = not (args.prepare_only or args.check_only)
    if training:
        device = torch.device(configs[0].DEVICE if torch.cuda.is_available() else "cpu")
        results_root = ARTIFACTS / "results"
        results_root.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix=args.profile + "-", dir=results_root))
        print(f"Saving results in {run_dir}", flush=True)
        if not args.no_plots:
            try:
                from util.plotter import FLPlotter
            except ModuleNotFoundError as exc:
                if exc.name != "matplotlib":
                    raise
                print("Matplotlib is unavailable. Metrics will be saved as JSON.")
            else:
                plotter = FLPlotter()

    def run_and_record(label, seed, settings, execute, manifest=None):
        path = run_dir / f"{label}-seed{seed}.json"
        record = {"method": label, "seed": seed, "device": str(device), "torch": torch.__version__,
                  "config": vars(settings)}
        if label.startswith("FedAvg-"):
            record["reference_context"] = [names[framework]] if compare else []

        def measured():
            nonlocal manifest
            if label != "Central":
                if manifest is None:
                    manifest = prepare_inputs(settings, seed, train_dataset)
                record["input_manifest"] = manifest.relative_to(ARTIFACTS).as_posix()
                print(f"Seed {seed} | {label} | {manifest}", flush=True)
            if label.startswith("Flower-"):
                record["runtime"] = {"flwr": version("flwr"), "ray": version("ray"),
                                     "backend": "ray", "concurrent_clients": 1, "torch_threads": 1}
            elif external and label.startswith(names[framework] + "-"):
                record["runtime"] = adapter.runtime(manifest)
            write_record(path, record)
            return measure_run(device, lambda: execute(manifest, path))

        def verify(metrics):
            if manifest is not None and device.type == "cuda":
                plan = json.loads(manifest.read_bytes())
                counts = json.loads((manifest.parent / plan["files"]["partition"]["path"]).read_bytes())["sample_counts"]
                batch = plan["batch_size"]
                expected = sum((n + batch - 1) // batch for n in counts) * plan["local_epochs"] * plan["rounds"]
                if metrics["cuda_training_steps"] != expected:
                    raise RuntimeError(f"CUDA measurement captured {metrics['cuda_training_steps']} "
                                       f"optimizer steps, expected {expected}")
        metrics = run_attempt(path, record, measured, verify)
        if metrics.get("run_peak_gpu_memory") is not None:
            print(f"{label} | end-to-end {metrics['end_to_end_time']:.3f}s | "
                  f"sampled PyTorch peak {metrics['run_peak_gpu_memory']:.2f} MiB | "
                  f"CUDA optimizer steps {metrics['cuda_training_steps']}", flush=True)
        if plotter is not None:
            plotter.add_run(label, metrics["accuracy"], metrics["loss"], metrics["round_time"], metrics["memory"])
        return manifest

    for seed in configs[0].SEEDS:
        if training and args.framework is None and not args.fedavg_only:
            central = config.get_config(args.profile, split="iid", seeds=configs[0].SEEDS)
            central.ROUNDS = configs[0].ROUNDS
            central.DEVICE, central.PROFILE = str(device), args.profile
            run_and_record("Central", seed, central, lambda _, progress:
                           CExperiment(central, train_dataset, test_dataset, device).run(seed=seed, progress=progress))
        for settings in configs:
            if not training:
                manifest = prepare_inputs(settings, seed, train_dataset)
                print(f"Seed {seed} | {settings.PARTITION_TYPE} | {manifest}", flush=True)
                if args.check_only:
                    adapter.check_inputs(manifest)
                continue
            manifest = None
            checkpoints = None
            if compare:
                checkpoints = run_dir / f"checkpoints-{settings.PARTITION_TYPE}-seed{seed}"
                checkpoints.mkdir()
            if not external or compare:
                manifest = run_and_record(f"FedAvg-{settings.PARTITION_TYPE}", seed, settings,
                    lambda plan, progress: FLExperiment(settings, train_dataset, test_dataset, device).run(
                        manifest=plan, checkpoints=checkpoints, progress=progress))
            if external:
                run_and_record(f"{names[framework]}-{settings.PARTITION_TYPE}", seed, settings,
                               lambda plan, progress: adapter.run(plan, checkpoints, progress=progress), manifest)
            if checkpoints is not None:
                compare_checkpoints(checkpoints, settings.ROUNDS, framework)

    if training:
        (run_dir / "invocation.json").write_text(json.dumps({
            "elapsed_seconds": perf_counter() - PROCESS_START,
            "scope": "benchmark Python module entry through persisted run results, before plots",
            "arguments": sys.argv[1:],
        }, indent=2), encoding="utf-8")
    if plotter is not None:
        plotter.plot_accuracy()
        plotter.plot_loss()
        plotter.plot_training_time()
        plotter.plot_memory_usage()


def compare_checkpoints(directory, rounds, framework="flower"):
    comparisons = []
    for round_no in range(1, rounds + 1):
        reference, candidate = [torch.load(directory / f"{name}-{round_no}.pt", map_location="cpu", weights_only=True)
                                for name in ("reference", framework)]
        if reference.keys() != candidate.keys():
            raise ValueError(f"Different model parameters after round {round_no}")
        errors = [(candidate[k] - reference[k]).abs().max().item() for k in reference]
        matches = all(torch.allclose(candidate[k], reference[k], atol=1e-5, rtol=1e-4) for k in reference)
        comparisons.append({"round": round_no, "max_abs_error": max(errors), "within_tolerance": matches})
    (directory / "comparison.json").write_text(json.dumps(comparisons, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
