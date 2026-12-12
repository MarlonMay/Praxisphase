import argparse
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


def main():
    parser = argparse.ArgumentParser(description="Prepare shared MNIST inputs or run a benchmark implementation.")
    parser.add_argument("--profile", choices=("pilot", "benchmark"), default="pilot")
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
        enter_framework_environment(framework)
        adapter = import_module(f"adapters.{framework}")
        torch.set_num_threads(1)
    splits = ("iid", "dirichlet") if args.split == "both" else (args.split,)
    configs = [config.get_config(args.profile, split=split, alpha=args.alpha, seeds=args.seeds)
               for split in splits]
    for settings in configs:
        if args.rounds is not None:
            settings.ROUNDS = args.rounds
        if external:
            settings.DEVICE = "cpu"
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

    def record(label, seed, settings, metrics, manifest=None):
        record = {"method": label, "seed": seed, "device": str(device), "torch": torch.__version__,
                  "config": vars(settings), "metrics": metrics}
        if manifest is not None:
            record["input_manifest"] = manifest.relative_to(ARTIFACTS).as_posix()
        if label.startswith("Flower-"):
            record["runtime"] = {"flwr": version("flwr"), "ray": version("ray"),
                                 "backend": "ray", "concurrent_clients": 1, "torch_threads": 1}
        elif external and label.startswith(names[framework] + "-"):
            record["runtime"] = adapter.runtime(manifest)
        path = run_dir / f"{label}-seed{seed}.json"
        # A partial write should never appear as a finished result.
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(path)
        if plotter is not None:
            plotter.add_run(label, metrics["accuracy"], metrics["loss"], metrics["round_time"], metrics["memory"])

    for seed in configs[0].SEEDS:
        if training and args.framework is None and not args.fedavg_only:
            central = config.get_config(args.profile, split="iid", seeds=configs[0].SEEDS)
            central.ROUNDS = configs[0].ROUNDS
            metrics = CExperiment(central, train_dataset, test_dataset, device).run(seed=seed)
            record("Central", seed, central, metrics)
        for settings in configs:
            manifest = prepare_inputs(settings, seed, train_dataset)
            print(f"Seed {seed} | {settings.PARTITION_TYPE} | {manifest}", flush=True)
            if args.check_only:
                adapter.check_inputs(manifest)
            if not training:
                continue
            checkpoints = None
            if compare:
                checkpoints = run_dir / f"checkpoints-{settings.PARTITION_TYPE}-seed{seed}"
                checkpoints.mkdir()
            if not external or compare:
                metrics = FLExperiment(settings, train_dataset, test_dataset, device).run(
                    manifest=manifest, checkpoints=checkpoints)
                record(f"FedAvg-{settings.PARTITION_TYPE}", seed, settings, metrics, manifest)
            if external:
                metrics = adapter.run(manifest, checkpoints)
                record(f"{names[framework]}-{settings.PARTITION_TYPE}", seed, settings, metrics, manifest)
            if checkpoints is not None:
                compare_checkpoints(checkpoints, settings.ROUNDS, framework)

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
