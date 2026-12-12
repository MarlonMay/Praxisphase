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
    parser = argparse.ArgumentParser(description="Prepare shared MNIST inputs or run the PyTorch reference.")
    parser.add_argument("--profile", choices=("pilot", "benchmark"), default="pilot")
    parser.add_argument("--split", choices=("iid", "dirichlet", "both"), default=config.PARTITION_TYPE)
    parser.add_argument("--alpha", type=float, default=config.DIRICHLET_ALPHA)
    parser.add_argument("--seeds", type=int, nargs="+", help="Override the profile's ordered seed list.")
    parser.add_argument("--prepare-only", action="store_true", help="Write input manifests without training.")
    parser.add_argument("--fedavg-only", action="store_true", help="Skip the centralized baseline.")
    parser.add_argument("--no-plots", action="store_true", help="Save run results without opening plots.")
    args = parser.parse_args()
    splits = ("iid", "dirichlet") if args.split == "both" else (args.split,)
    configs = [config.get_config(args.profile, split=split, alpha=args.alpha, seeds=args.seeds)
               for split in splits]
    train_dataset, test_dataset = load_mnist()
    plotter = None
    if not args.prepare_only:
        device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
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
        path = run_dir / f"{label}-seed{seed}.json"
        # A partial write should never appear as a finished result.
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(path)
        if plotter is not None:
            plotter.add_run(label, metrics["accuracy"], metrics["loss"], metrics["round_time"], metrics["memory"])

    for seed in configs[0].SEEDS:
        if not args.prepare_only and not args.fedavg_only:
            central = config.get_config(args.profile, split="iid", seeds=configs[0].SEEDS)
            metrics = CExperiment(central, train_dataset, test_dataset, device).run(seed=seed)
            record("Central", seed, central, metrics)
        for settings in configs:
            manifest = prepare_inputs(settings, seed, train_dataset)
            print(f"Seed {seed} | {settings.PARTITION_TYPE} | {manifest}", flush=True)
            if not args.prepare_only:
                metrics = FLExperiment(settings, train_dataset, test_dataset, device).run(manifest=manifest)
                record(f"FedAvg-{settings.PARTITION_TYPE}", seed, settings, metrics, manifest)

    if plotter is not None:
        plotter.plot_accuracy()
        plotter.plot_loss()
        plotter.plot_training_time()
        plotter.plot_memory_usage()


if __name__ == "__main__":
    main()
