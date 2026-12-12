"""Draw round histories from saved measurements, independently of training."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
from itertools import accumulate
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from util.export_results import build_report, key, observations, summarize
from util.html_report import title
from util.plateau import DEFAULT_THRESHOLDS, PATIENCE, SMOOTHING_WINDOW, detect_plateaus


FRAMEWORKS = ("FedAvg", "Flower", "FedML", "OpenFL", "FATE")
METRICS = {
    "accuracy": ("Validierungs-Accuracy", "Accuracy (%)"),
    "loss": ("Validierungsverlust", "Verlust"),
    "peak_ram": ("Peak-RAM pro Runde", "Residenter Speicher (MiB)"),
    "peak_gpu": ("Peak-GPU-Speicher pro Runde", "PyTorch-Speicher der Benchmarkprozesse (MiB)"),
    "round_time": ("Rundenzeit", "Zeit (s)"),
    "train_time": ("Lokale Trainingszeit pro Runde", "Zeit (s)"),
}
FIELDS = {"peak_ram": "memory", "peak_gpu": "peak_gpu_memory"}


def local_plans(report, directory):
    records = {row["source"]: row["record"] for row in report["raw_runs"]}
    groups = [item for item in report["groups"] if item["sources"]]
    parents = [Path(item["sources"][0]).parent.relative_to(directory.resolve()) for item in groups]
    counts = Counter(parents)
    plans = []
    for item, parent in zip(groups, parents):
        group = item["group"]
        rows = item.get("rounds")
        if rows is None:
            rows = summarize([observations(records[path]) for path in item["sources"]],
                             group["config"]["ROUNDS"])["rounds"]
        prefix = "plot"
        if counts[parent] > 1:
            digest = hashlib.sha256(key(group).encode()).hexdigest()[:8]
            prefix += f"_{group['method']}_{digest}"
        if parent != Path("."):
            prefix = (parent / "plots" / prefix).as_posix()
        plans.append((prefix, title(group), [(group["method"], rows, len(item["seeds"]))]))
    return plans


def comparison_plans(report):
    records = {row["source"]: row["record"] for row in report["raw_runs"]}
    buckets = defaultdict(lambda: defaultdict(list))
    for item in report["groups"]:
        group = item["group"]
        framework = group["method"].split("-")[0]
        if item["status"] != "complete" or framework not in FRAMEWORKS:
            continue
        manifests = sorted((records[path]["seed"], records[path]["input_manifest"]) for path in item["sources"])
        environment = {k: v for k, v in group["measurement"].items() if k != "cuda_runtime"}
        signature = key([group["config"], group["device"], group["evaluation_split"], environment, manifests])
        buckets[signature][framework].append(item)
    plans, notices = [], []
    for signature, methods in sorted(buckets.items()):
        group = next(iter(methods.values()))[0]["group"]
        split = group["config"]["PARTITION_TYPE"]
        if split == "dirichlet":
            split += f"-alpha{group['config']['DIRICHLET_ALPHA']:g}"
        label = f"{split} · {group['device'].upper()}"
        missing = [method for method in FRAMEWORKS if method not in methods]
        ambiguous = [method for method, matches in methods.items() if len(matches) > 1]
        if missing or ambiguous:
            notices.append(f"{label}: fehlend {', '.join(missing) or '—'}, mehrdeutig {', '.join(ambiguous) or '—'}")
            continue
        series = [(name, methods[name][0]["rounds"], methods[name][0]["n_valid"]) for name in FRAMEWORKS]
        digest = hashlib.sha256(signature.encode()).hexdigest()[:8]
        plans.append((f"vergleich_{split}_{digest}", label, series))
    return plans, notices


def specs(comparison):
    if comparison:
        return [(metric, metric, name, None) for metric, (name, _) in METRICS.items()]
    accuracy = [("accuracy" if t == .01 else f"accuracy_{t * 100:g}pct", "accuracy",
                 f"{METRICS['accuracy'][0]} · Plateau {t * 100:g} %", t) for t in DEFAULT_THRESHOLDS]
    return accuracy + [(metric, metric, name, None) for metric, (name, _) in METRICS.items()
                       if metric not in ("accuracy", "train_time")]


def plot_links(plans, comparison):
    return [(label, [(name, f"{prefix}_{suffix}.png") for suffix, _, name, _ in specs(comparison)])
            for prefix, label, _ in plans]


def draw_metric(ax, rows, field, label):
    field = FIELDS.get(field, field)
    scale = 100 if field == "accuracy" else 1
    if not any(row[field]["n"] for row in rows):
        return False
    rounds = [row["round"] for row in rows]
    means = [row[field]["mean"] * scale if row[field]["n"] else float("nan") for row in rows]
    ax.plot(rounds, means, marker="o" if len(rows) == 1 else None, label=label)
    return True


def figure(series, metric, heading, context, threshold=None, *, comparison=False):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FormatStrFormatter
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    notes = []
    for framework, rows, n in series:
        label = framework if comparison else METRICS[metric][0]
        draw_metric(ax, rows, metric, label)
        if not comparison and metric == "round_time":
            draw_metric(ax, rows, "train_time", "davon lokales Training")
        if threshold is not None:
            losses = [row["loss"]["mean"] for row in rows]
            elapsed = list(accumulate(row["round_time"]["mean"] for row in rows))
            event = detect_plateaus(losses, elapsed, [threshold])[threshold]
            confirmed = event["round"]
            if confirmed is not None:
                start = confirmed - PATIENCE + 1
                ax.axvline(start, color="red", label=f"Plateau beginnt (Runde {start})")
                end = event["recovery_round"]
                if end is not None:
                    ax.axvline(end, color="red", linestyle="--", label=f"Plateau endet (Runde {end})")
            criterion = f"{SMOOTHING_WINDOW}-Runden-Mittel des Verlusts · {PATIENCE} Runden Geduld"
            notes.append(f"Kein bestätigtes Plateau · {criterion}" if confirmed is None else criterion)
    rounds = len(series[0][1])
    margin = min(.25, max(.05, rounds * .01))
    ax.set_xlim(1 - margin, rounds + margin)
    ax.set_xticks(range(1, rounds + 1))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set(xlabel="Runde", ylabel=METRICS[metric][1], title=heading + "\n" + context)
    ax.grid(False)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize="small")
    else:
        ax.text(.5, .5, "Keine GPU-Messwerte verfügbar", ha="center", transform=ax.transAxes)
        ax.set_yticks([])
    n = series[0][2]
    notes.append(f"Mittelwert über {n} Seeds" if n > 1 else "Messwerte eines Seeds")
    fig.supxlabel("\n".join(notes), fontsize=9)
    return fig


def render_plans(directory, plans, *, comparison=False, show=False, fallback_args=()):
    if not plans:
        return
    if importlib.util.find_spec("matplotlib") is None:
        candidates = [[sys.base_prefix + "/python.exe"], ["py", "-3.11"]] if os.name == "nt" else [
            [str(Path.home() / "fl-benchmark-spikes/fedml/.venv-cuda/bin/python")], ["/usr/bin/python3"]]
        for command in candidates:
            if shutil.which(command[0]) and subprocess.run(
                    [*command, "-c", "import matplotlib.pyplot, numpy"], capture_output=True).returncode == 0:
                subprocess.run([*command, "-m", "util.plotter", *fallback_args, *(["--show"] if show else [])],
                               cwd=Path(__file__).resolve().parents[1], check=True)
                return
        raise RuntimeError("Matplotlib fehlt. Gespeicherte Daten mit python -m util.plotter erneut auswerten.")
    if not show:
        import matplotlib
        matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    directory.mkdir(parents=True, exist_ok=True)
    opened = []
    try:
        for prefix, context, series in plans:
            (directory / prefix).parent.mkdir(parents=True, exist_ok=True)
            for suffix, metric, heading, threshold in specs(comparison):
                fig = figure(series, metric, heading, context, threshold, comparison=comparison)
                opened.append(fig)
                fig.savefig(directory / f"{prefix}_{suffix}.png", dpi=150)
                if not show:
                    plt.close(opened.pop())
        if show:
            plt.show()
    finally:
        for fig in opened:
            plt.close(fig)


def export_run_plots(directory, *, show=False):
    report = build_report([directory], run_details=True)
    render_plans(directory, local_plans(report, directory), show=show, fallback_args=[str(directory.resolve())])


def export_comparison_plots(report, report_path):
    plans, notices = comparison_plans(report)
    for notice in notices:
        print("Kein vollständiger Frameworkvergleich:", notice)
    directory = report_path.with_name(report_path.stem + "-plots")
    render_plans(directory, plans, comparison=True, fallback_args=[str(report_path.resolve()), "--comparison"])
    return [(label, [(name, f"{directory.name}/{path}") for name, path in files])
            for label, files in plot_links(plans, True)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PNG-Diagramme aus gespeicherten Ergebnissen erzeugen.")
    parser.add_argument("source", type=Path)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--comparison", action="store_true", help="Quelle ist ein Multi-Run-JSON.")
    args = parser.parse_args()
    if args.comparison:
        export_comparison_plots(json.loads(args.source.read_bytes()), args.source)
    else:
        export_run_plots(args.source, show=args.show)
