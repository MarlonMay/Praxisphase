from time import perf_counter
PROCESS_START = perf_counter()

import argparse
import os
import sys
import json
from importlib import import_module
from importlib.metadata import version

import torch

import config
from data.experiment_inputs import ARTIFACTS, prepare_inputs
from data.mnist import load_mnist
from training.experiment_central import CExperiment
from training.experiment_fedavg import FLExperiment
from util.gpu_metrics import measure_run
from util.run_results import create_run_directory, run_attempt, split_folder, write_record


def main():
    parser = argparse.ArgumentParser(description="Prepare shared MNIST inputs or run a benchmark implementation.")
    parser.add_argument("--profile", choices=("pilot", "benchmark"), default="pilot")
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
    parser.add_argument("--no-plots", action="store_true", help="Save plot PNGs without opening plot windows.")
    args = parser.parse_args()
    framework = "flower" if args.framework == "compare" else args.framework
    names = {"flower": "Flower", "fedml": "FedML", "openfl": "OpenFL", "fate": "FATE"}
    external = framework in names
    compare = args.framework == "compare" or args.compare_reference
    include_central = args.framework is None and not args.fedavg_only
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
    training = not (args.prepare_only or args.check_only)
    if training:
        device = torch.device(configs[0].DEVICE if torch.cuda.is_available() else "cpu")
        run_methods = []
        if include_central:
            run_methods.append("Central")
        if not external or compare:
            run_methods.append("FedAvg")
        if external:
            run_methods.append(names[framework])
        run_dir = create_run_directory(ARTIFACTS / "results", args.profile, "+".join(run_methods))
        print(f"Saving results in {run_dir}", flush=True)

    def run_and_record(label, seed, settings, execute, manifest=None):
        directory = run_dir / split_folder(settings.PARTITION_TYPE, settings.DIRICHLET_ALPHA)
        directory.mkdir(exist_ok=True)
        path = directory / f"{label}-seed{seed}.json"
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
        return manifest

    try:
        for seed in configs[0].SEEDS:
            if training and include_central:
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
                    checkpoints = run_dir / split_folder(settings.PARTITION_TYPE, settings.DIRICHLET_ALPHA) / f"checkpoints-seed{seed}"
                    checkpoints.mkdir(parents=True)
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
    finally:
        if training:
            training_error = sys.exc_info()[1]
            try:
                from util.export_results import write_run_html
                print(f"HTML: {write_run_html(run_dir)}", flush=True)
                from util.plotter import export_run_plots
                export_run_plots(run_dir, show=not args.no_plots and training_error is None)
            except Exception as report_error:
                if training_error is None:
                    raise
                print(f"Could not finish run report: {report_error}", file=sys.stderr, flush=True)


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
