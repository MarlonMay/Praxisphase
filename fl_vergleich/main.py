import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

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
    mode.add_argument("--check-only", action="store_true", help="Check shared inputs inside Flower without training.")
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument("--framework", choices=("fedavg", "flower", "compare"),
                         help="Use compare to run reference and Flower on the same CPU and save round checkpoints.")
    methods.add_argument("--fedavg-only", action="store_true", help="Skip the centralized baseline.")
    parser.add_argument("--rounds", type=int, help="Override the profile's round count for a short pilot.")
    parser.add_argument("--no-plots", action="store_true", help="Save run results without opening plots.")
    args = parser.parse_args()
    use_flower = args.framework in ("flower", "compare")
    if args.check_only and not use_flower:
        parser.error("--check-only requires --framework flower or compare")
    if args.rounds is not None and args.rounds < 1:
        parser.error("--rounds must be positive")
    if use_flower and not args.prepare_only:
        from adapters.flower_runtime import enter_flower_environment
        enter_flower_environment()
        from adapters import flower
        torch.set_num_threads(1)
    splits = ("iid", "dirichlet") if args.split == "both" else (args.split,)
    configs = [config.get_config(args.profile, split=split, alpha=args.alpha, seeds=args.seeds)
               for split in splits]
    for settings in configs:
        if args.rounds is not None:
            settings.ROUNDS = args.rounds
        if use_flower:
            settings.DEVICE = "cpu"
    if use_flower and not args.prepare_only:
        train_dataset, test_dataset = flower.datasets()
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
            from importlib.metadata import version
            record["runtime"] = {"flwr": version("flwr"), "ray": version("ray"),
                                 "backend": "ray", "concurrent_clients": 1, "torch_threads": 1}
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
                flower.check_inputs(manifest)
            if not training:
                continue
            checkpoints = None
            if args.framework == "compare":
                checkpoints = run_dir / f"checkpoints-{settings.PARTITION_TYPE}-seed{seed}"
                checkpoints.mkdir()
            if args.framework != "flower":
                metrics = FLExperiment(settings, train_dataset, test_dataset, device).run(
                    manifest=manifest, checkpoints=checkpoints)
                record(f"FedAvg-{settings.PARTITION_TYPE}", seed, settings, metrics, manifest)
            if use_flower:
                metrics = flower.run(manifest, checkpoints)
                record(f"Flower-{settings.PARTITION_TYPE}", seed, settings, metrics, manifest)
            if checkpoints is not None:
                compare_checkpoints(checkpoints, settings.ROUNDS)

    if plotter is not None:
        plotter.plot_accuracy()
        plotter.plot_loss()
        plotter.plot_training_time()
        plotter.plot_memory_usage()


def compare_checkpoints(directory, rounds):
    comparisons = []
    for round_no in range(1, rounds + 1):
        reference, flower = [torch.load(directory / f"{name}-{round_no}.pt", map_location="cpu", weights_only=True)
                             for name in ("reference", "flower")]
        if reference.keys() != flower.keys():
            raise ValueError(f"Different model parameters after round {round_no}")
        errors = [(flower[k] - reference[k]).abs().max().item() for k in reference]
        matches = all(torch.allclose(flower[k], reference[k], atol=1e-5, rtol=1e-4) for k in reference)
        comparisons.append({"round": round_no, "max_abs_error": max(errors), "within_tolerance": matches})
    (directory / "comparison.json").write_text(json.dumps(comparisons, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
