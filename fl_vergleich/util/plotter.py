import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


# metric, y-axis, title, filename suffix, show sample SD band
PLOTS = (
    ("accuracy", "Accuracy", "Validation Accuracy vs Rounds", "accuracy", True),
    ("loss", "Loss", "Validation Loss vs Rounds", "loss", True),
    ("round_time", "Time (s)", "End-to-End Time per Round", "round_time", False),
    ("memory", "Resident memory (MiB)", "Sampled Peak RAM per Round", "peak_ram", False),
)


class FLPlotter:
    def __init__(self):
        self.results = {}

    def add_run(self, framework_name, accuracy_list, loss_list, round_times=None, memory=None):
        data = self.results.setdefault(framework_name, {metric: [] for metric, *_ in PLOTS})
        for metric, values in (("accuracy", accuracy_list), ("loss", loss_list),
                               ("round_time", round_times), ("memory", memory)):
            if values is not None:
                data[metric].append(values)

    def _figure(self, metric, ylabel, title, band):
        from matplotlib import pyplot as plt
        fig, ax = plt.subplots()
        for framework, data in self.results.items():
            runs = data[metric]
            if not runs:
                continue
            mean = np.mean(runs, axis=0)
            rounds = range(1, len(mean) + 1)
            ax.plot(rounds, mean, label=framework, marker="o" if len(mean) == 1 else None)
            if band and len(runs) > 1:
                sd = np.std(runs, axis=0, ddof=1)
                ax.fill_between(rounds, mean - sd, mean + sd, alpha=0.2)
        ax.set(xlabel="Rounds", ylabel=ylabel, title=title)
        ax.legend()
        ax.grid()
        return fig

    def _show_metric(self, spec):
        from matplotlib import pyplot as plt
        metric, ylabel, title, _, band = spec
        self._figure(metric, ylabel, title, band)
        plt.show()

    def plot_accuracy(self):
        self._show_metric(PLOTS[0])

    def plot_loss(self):
        self._show_metric(PLOTS[1])

    def plot_training_time(self):
        self._show_metric(PLOTS[2])

    def plot_memory_usage(self):
        self._show_metric(PLOTS[3])

    def save_plots(self, prefix="plot", *, show=False):
        from matplotlib import pyplot as plt
        figures = []
        try:
            for metric, ylabel, title, suffix, band in PLOTS:
                fig = self._figure(metric, ylabel, title, band)
                figures.append(fig)
                fig.savefig(f"{prefix}_{suffix}.png", dpi=150, bbox_inches="tight")
            if show:
                plt.show()
        finally:
            for fig in figures:
                plt.close(fig)


def export_run_plots(directory, *, show=False):
    plotter = FLPlotter()
    for path in sorted(directory.glob("*-seed*.json")):
        record = json.loads(path.read_bytes())
        if record.get("status", "complete") == "complete":
            m = record["metrics"]
            plotter.add_run(record["method"], m["accuracy"], m["loss"], m["round_time"], m["memory"])
    if not plotter.results:
        return

    if importlib.util.find_spec("matplotlib") is None:
        # Some framework environments only contain the training dependencies.
        # Render the saved JSON in an existing plotting environment on the same host.
        candidates = [[sys.base_prefix + "/python.exe"], ["py", "-3.11"]] if os.name == "nt" else [
            [str(Path.home() / "fl-benchmark-spikes/fedml/.venv-cuda/bin/python")], ["/usr/bin/python3"]]
        for command in candidates:
            if not shutil.which(command[0]):
                continue
            probe = subprocess.run([*command, "-c", "import matplotlib.pyplot, numpy"], capture_output=True)
            if probe.returncode == 0:
                subprocess.run([*command, "-m", "util.plotter", str(directory.resolve()),
                                *(["--show"] if show else [])], cwd=Path(__file__).resolve().parents[1], check=True)
                return
        raise RuntimeError(f"Matplotlib is required to export plots. In an environment with Matplotlib run: "
                           f'python -m util.plotter "{directory}"')
    if not show:
        import matplotlib
        matplotlib.use("Agg")
    plotter.save_plots(directory / "plot", show=show)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export four PNG plots from a saved run.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    export_run_plots(args.directory, show=args.show)
