"""Summarize saved main.py results without importing the training stack."""

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile


from config import get_config
from util import html_report
from util.run_results import FINAL, ROUND, numeric, validate_metrics

ENVIRONMENT = ("gpu_model", "cuda_runtime", "gpu_memory_scope", "gpu_sample_interval_seconds")
SUMMARY_FINAL = FINAL + ("run_peak_ram", "total_train_time", "total_aggregation_time")


def key(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def stats(values):
    values = [value for value in values if numeric(value)]
    return {"n": len(values), "mean": mean(values) if values else None,
            "sd": stdev(values) if len(values) >= 2 else None}


def read_record(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    key(data)  # Reject non-finite numbers, including overflowing JSON exponents.
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def invocation_dir(path):
    folder = path.parent
    if folder.name == "iid" or folder.name.startswith("dirichlet-alpha-"):
        return folder.parent
    return folder


def load_results(sources):
    paths = set()
    logs = set()
    directories = set()
    for source in sources:
        if source.is_file():
            (paths if "-seed" in source.stem else logs).add(source.resolve())
        elif source.is_dir():
            directories.add(source.resolve())
            paths.update(p.resolve() for p in source.rglob("*-seed*.json"))
            if "suite-" in source.name:
                logs.update(p.resolve() for p in source.glob("*.json"))
            logs.update(p.resolve() for p in source.glob("**/*suite-*/*.json"))
        else:
            raise ValueError(f"input does not exist: {source}")
    directories.update(invocation_dir(p) for p in paths)
    nearby = {p for parent in {d.parent for d in directories} for p in parent.glob("*suite-*/*.json")}
    runs, issues, failed_dirs = {}, [], set()
    for path in sorted(logs | nearby):
        try:
            log = read_record(path)
            if log.get("exit_code") not in (0, None):
                run_dir = (path.parent.parent / log["run"]).resolve() if log.get("run") else None
                if path not in logs and run_dir not in directories:
                    continue
                issues.append({"reason": "failed_invocation", "source": str(path), "details": log})
                if run_dir:
                    failed_dirs.add(run_dir)
        except (ValueError, OSError) as exc:
            if path in logs:
                issues.append({"reason": "invalid_log", "source": str(path), "details": str(exc)})
    for path in sorted(paths):
        try:
            data = read_record(path)
            config = data["config"]
            if (not isinstance(config, dict) or type(config.get("ROUNDS")) is not int
                    or config["ROUNDS"] < 1 or type(data.get("seed")) is not int
                    or not isinstance(data.get("method"), str)
                    or not isinstance(data.get("device"), str)
                    or not isinstance(data.get("metrics"), dict)):
                raise ValueError("invalid method, seed, config, rounds or metrics")
            runs[path] = data
        except (ValueError, KeyError, OSError) as exc:
            issues.append({"reason": "invalid_run", "source": str(path), "details": str(exc)})
    return runs, issues, failed_dirs


def settings(data):
    config = {k: v for k, v in data["config"].items() if k not in ("SEED", "SEEDS")}
    if config.get("PARTITION_TYPE") == "iid":
        config["DIRICHLET_ALPHA"] = None
    metrics = data["metrics"]
    return {"config": config, "device": data.get("device"), "torch": data.get("torch"),
            "evaluation_split": metrics.get("evaluation_split"),
            "measurement": {k: metrics[k] for k in ENVIRONMENT if k in metrics}}


def observations(data):
    """Address values by (metric, round); None denotes a run-level value."""
    metrics = data["metrics"]
    histories = {name: metrics[name] for name in ROUND if isinstance(metrics.get(name), list)}
    values = {(name, i): v for name, history in histories.items()
              for i, v in enumerate(history, 1) if numeric(v)}
    values.update({(name, None): metrics[name] for name in FINAL if numeric(metrics.get(name))})
    for name, field, reduce in (("run_peak_ram", "memory", max), ("total_train_time", "train_time", sum),
                                ("total_aggregation_time", "aggregation_time", sum)):
        history = histories.get(field)
        if history and len(history) == data["config"]["ROUNDS"] and all(map(numeric, history)):
            values[name, None] = reduce(history)
    return values


def summarize(series, rounds):
    def summary(name, index):
        return stats(values.get((name, index)) for values in series)
    return {"rounds": [dict(round=i, **{name: summary(name, i) for name in ROUND})
                       for i in range(1, rounds + 1)],
            "final": {name: summary(name, None) for name in SUMMARY_FINAL}}


def summarize_plateaus(config, eligible, runs):
    reports = [runs[path]["metrics"]["plateaus"] for path in eligible]
    thresholds = {str(t) for t in config.get("PLATEAU_THRESHOLDS", [])}
    result = {}
    for threshold in sorted(thresholds):
        entries = [report[threshold] for report in reports]
        reached = [entry for entry in entries if entry["round"] is not None]
        result[threshold] = {
            "n": len(entries), "reached": len(reached), "not_reached": len(entries) - len(reached),
            **{name: stats(entry.get(name) for entry in reached)
               for name in ("round", "elapsed_seconds", "recovery_round")}}
    return result


def build_report(sources, *, run_details=False):
    runs, issues, failed_dirs = load_results(sources)
    grouped = defaultdict(lambda: defaultdict(list))
    available, group_ids = {}, {}
    benchmark = get_config("benchmark")
    expected = set(benchmark.SEEDS)
    companions = defaultdict(set)
    for path, data in runs.items():
        framework = data["method"].split("-")[0]
        if framework not in ("Central", "FedAvg"):
            companions[path.parent].add(framework)
    for path, data in runs.items():
        context = data.get("reference_context", sorted(companions[path.parent])) if data["method"].startswith("FedAvg-") else []
        group = key(dict(settings(data), method=data["method"], runtime=data.get("runtime"),
                         reference_context=context))
        group_ids[path] = group
        status = data.get("status")
        if status not in (None, "complete") or status is None and invocation_dir(path) in failed_dirs:
            issues.append({"reason": status or "failed_invocation_without_run_status", "source": str(path),
                           "last_completed_round": data.get("last_completed_round"), "error": data.get("error")})
            continue
        try:
            validate_metrics(data)
            if data["method"] != "Central" and not data.get("input_manifest"):
                raise ValueError("missing input manifest")
            available[path] = observations(data)
        except (ValueError, KeyError) as exc:
            issues.append({"reason": "invalid_run", "source": str(path), "details": str(exc)})

    # A failed attempt can lack runtime or GPU metadata collected at shutdown.
    # Attach it only to an unambiguous compatible group for that configuration.
    def base(group):
        return key({k: group[k] for k in ("method", "config", "device", "torch", "reference_context")})

    finished_groups = defaultdict(set)
    for path in available:
        group = group_ids[path]
        finished_groups[base(json.loads(group))].add(group)
    for path, group in group_ids.items():
        if path not in available:
            desc = json.loads(group)
            compatible = []
            for other in finished_groups[base(desc)]:
                target = json.loads(other)
                if (desc["runtime"] in (None, target["runtime"]) and
                        all(target["measurement"].get(k) == v for k, v in desc["measurement"].items())):
                    compatible.append(other)
            if len(compatible) == 1:
                group = compatible[0]
        grouped[group][runs[path]["seed"]].append(path)

    groups, eligible = [], []
    for group, by_seed in grouped.items():
        descriptor = json.loads(group)
        config = descriptor["config"]
        requested = expected
        if run_details:
            requested = {seed for paths in by_seed.values() for p in paths for seed in runs[p]["config"]["SEEDS"]}
        selected = []
        for seed, paths in sorted(by_seed.items()):
            valid = [path for path in paths if path in available]
            manifests = {runs[p]["input_manifest"] for p in paths if runs[p].get("input_manifest")}
            if len(manifests) > 1:
                issues.append({"reason": "conflicting_inputs", "seed": seed, "sources": list(map(str, paths))})
            elif len(valid) == 1 and seed in requested:
                selected.extend(valid)
            elif len(valid) > 1:
                issues.append({"reason": "duplicate_seed", "seed": seed, "sources": list(map(str, paths))})
        seeds = [runs[p]["seed"] for p in selected]
        status = "complete" if set(seeds) == expected else "incomplete"
        if config.get("PROFILE") != "benchmark" or config["ROUNDS"] != benchmark.ROUNDS:
            status = "diagnostic"
        item = {"group": descriptor, "status": status, "sources": list(map(str, selected)),
                "seeds": seeds, "n_valid": len(seeds), "missing_seeds": sorted(requested - set(seeds))}
        if status == "complete":
            eligible.extend(selected)
        if status == "complete" or (run_details and set(seeds) == requested):
            item.update(summarize([available[p] for p in selected], config["ROUNDS"]))
            item["plateaus"] = summarize_plateaus(config, selected, runs)
        groups.append(item)

    def pair_key(data):
        common = settings(data)
        common.pop("torch")
        common["measurement"].pop("cuda_runtime", None)
        return (key(common), data["seed"], data.get("input_manifest"))

    references = defaultdict(list)
    for path in eligible:
        data = runs[path]
        if data["method"].startswith("FedAvg-") and data.get("input_manifest"):
            references[pair_key(data)].append(path)
    pairs = defaultdict(list)
    for path in eligible:
        data = runs[path]
        if data["method"] == "Central" or data["method"].startswith("FedAvg-"):
            continue
        candidates = references[pair_key(data)]
        local = [p for p in candidates if p.parent == path.parent]
        method = data["method"].split("-")[0]
        same_context = [p for p in candidates if method in json.loads(group_ids[p])["reference_context"]]
        matches = local or same_context or [p for p in candidates if not json.loads(group_ids[p])["reference_context"]]
        same_versions = [p for p in matches if runs[p].get("torch") == data.get("torch")
                         and runs[p]["metrics"].get("cuda_runtime") == data["metrics"].get("cuda_runtime")]
        matches = same_versions or matches
        if len(matches) != 1:
            issues.append({"reason": "no_unique_matching_reference", "source": str(path)})
            continue
        ref = matches[0]
        diffs = {k: v - available[ref][k] for k, v in available[path].items() if k in available[ref]}
        pairs[group_ids[path], group_ids[ref]].append((path, ref, diffs))
    comparisons = []
    for (candidate, reference), matches in pairs.items():
        if {runs[p]["seed"] for p, _, _ in matches} != expected:
            issues.append({"reason": "incomplete_pairs", "sources": [str(p) for p, _, _ in matches]})
            continue
        candidate, reference = json.loads(candidate), json.loads(reference)
        rounds = candidate["config"]["ROUNDS"]
        details = []
        for path, ref, diffs in matches:
            details.append({"seed": runs[path]["seed"], "candidate": str(path), "reference": str(ref),
                            "rounds": [dict(round=i, **{k: diffs.get((k, i)) for k in ROUND})
                                       for i in range(1, rounds + 1)],
                            "final": {k: diffs.get((k, None)) for k in SUMMARY_FINAL}})
        comparisons.append({"candidate": candidate, "reference": reference,
                            "same_torch_version": candidate["torch"] == reference["torch"],
                            "same_cuda_runtime": candidate["measurement"].get("cuda_runtime")
                            == reference["measurement"].get("cuda_runtime"),
                            "n_pairs": len(matches),
                            "pairs": details,
                            **summarize([diffs for _, _, diffs in matches], rounds)})
    return {"raw_runs": [{"source": str(p), "record": d} for p, d in runs.items()],
            "groups": groups, "paired_differences": comparisons, "issues": issues}


def write_export(path, content):
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        temp.write_text(content, encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def summary_csv(report):
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("method", "split", "alpha", "device", "seeds", "metric", "unit", "mean", "sample_sd",
                     "n", "group_settings"))
    for item in report["groups"]:
        group = item["group"]
        cfg = group["config"]
        for metric, stat in item.get("final", {}).items():
            unit = html_report.METRICS[metric][1]
            scale = 100 if unit == "%" else 1
            writer.writerow((group["method"], cfg["PARTITION_TYPE"], cfg.get("DIRICHLET_ALPHA"), group["device"],
                             " ".join(map(str, item["seeds"])), metric, unit,
                             stat["mean"] * scale if stat["n"] else None,
                             stat["sd"] * scale if stat["sd"] is not None else None, stat["n"], key(group)))
    return buffer.getvalue()


def write_run_html(directory):
    """Write one report next to the raw records, dated at the last saved result."""
    report = build_report([directory], run_details=True)
    records = [row["record"] for row in report["raw_runs"]]
    paths = [Path(row["source"]) for row in report["raw_runs"]]
    paths.extend(directory.glob("invocation.json"))
    latest = max((p.stat().st_mtime for p in paths), default=directory.stat().st_mtime)
    stamp = datetime.fromtimestamp(latest, timezone.utc)
    parameters = [directory.name.split("-")[0]]
    labels = parameters
    if records:
        cfg = records[0]["config"]
        methods = sorted({r["method"].split("-")[0] for r in records})
        splits = {r["config"]["PARTITION_TYPE"] for r in records}
        split_labels = ["iid"] if "iid" in splits else []
        alphas = sorted({r["config"]["DIRICHLET_ALPHA"] for r in records
                         if r["config"]["PARTITION_TYPE"] == "dirichlet"})
        split_labels.extend(f"dirichlet-alpha{alpha:g}" for alpha in alphas)
        split = "+".join(split_labels)
        seeds = "-".join(map(str, cfg["SEEDS"]))
        parameters = [cfg["PROFILE"], "+".join(methods), records[0]["device"], split,
                      f"{cfg['NUM_CLIENTS']}clients", f"{cfg['ROUNDS']}r", f"{cfg['LOCAL_EPOCHS']}ep",
                      f"batch{cfg['BATCH_SIZE']}", f"lr{cfg['LEARNING_RATE']:g}", f"seeds-{seeds}"]
        labels = [cfg["PROFILE"].capitalize(), " + ".join(methods), records[0]["device"].upper(), split,
                  f"{cfg['NUM_CLIENTS']} Clients", f"{cfg['ROUNDS']} Runden", f"{cfg['LOCAL_EPOCHS']} lokale Epochen",
                  f"Batchgröße {cfg['BATCH_SIZE']}", f"Lernrate {cfg['LEARNING_RATE']:g}",
                  "Seeds " + ", ".join(map(str, cfg["SEEDS"]))]
    heading = " · ".join(labels + [stamp.strftime("%Y-%m-%d %H:%M:%S UTC")])
    # Keep arbitrarily long seed lists in the page title and within filesystem limits on disk.
    if records and len(parameters[-1]) > 50:
        parameters[-1] = f"{len(cfg['SEEDS'])}seeds"
    filename = "_".join([stamp.strftime("%Y-%m-%d_%H-%M-%SZ"), *parameters]) + ".html"
    path = directory / filename
    from util.plotter import local_plans, plot_links
    plots = plot_links(local_plans(report, directory), comparison=False)
    write_export(path.with_suffix(".csv"), summary_csv(report))
    write_export(path, html_report.render(report, run_title=heading, plots=plots))
    return path


def example_group(report):
    if len(report["raw_runs"]) != 1 or report["issues"]:
        raise ValueError("the example needs one valid, completed run")
    raw, = report["raw_runs"]
    path, data = raw["source"], raw["record"]
    item, = report["groups"]
    return dict(item, sources=[path], seeds=[data["seed"]], n_valid=1,
                **summarize([observations(data)], data["config"]["ROUNDS"]),
                plateaus=summarize_plateaus(data["config"], [path], {path: data}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+", help="Result directories or individual run files")
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--output", type=Path, help="JSON output with HTML, CSV and matched framework plots")
    outputs.add_argument("--example-html", type=Path, metavar="FILE", help="HTML preview from a single saved run")
    args = parser.parse_args()
    if args.example_html and (len(args.sources) != 1 or not args.sources[0].is_file()):
        parser.error("--example-html expects exactly one raw run file")
    output = args.output or Path("artifacts/exports/multi-run.json")
    if not args.example_html and output.suffix.lower() != ".json":
        parser.error("--output requires a .json filename")
    html = args.example_html or output.with_suffix(".html")
    if html.suffix.lower() != ".html" or (not args.example_html and html.resolve() == output.resolve()):
        parser.error("use separate .html and JSON output files")
    if html.exists():
        with html.open(encoding="utf-8") as previous_html:
            if previous_html.read(len(html_report.MARKER)) != html_report.MARKER:
                parser.error("HTML output exists and is not a benchmark report")
    if not args.example_html and output.exists():
        try:
            previous = read_record(output)
        except (ValueError, OSError) as exc:
            parser.error(f"cannot replace existing output: {exc}")
        if not {"raw_runs", "groups", "paired_differences", "issues"} <= previous.keys():
            parser.error("output exists and is not a multi-run export")
    try:
        report = build_report(args.sources)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if not report["raw_runs"] and not report["issues"]:
        parser.error("no saved results or failure records found")
    plots = []
    if not args.example_html:
        from util.plotter import export_comparison_plots
        write_export(output, json.dumps(report, indent=2, allow_nan=False))
        write_export(output.with_suffix(".csv"), summary_csv(report))
        plots = export_comparison_plots(report, output)
        print(f"{len(report['raw_runs'])} runs, {len(report['groups'])} groups, "
              f"{len(report['paired_differences'])} paired groups, {len(report['issues'])} issues -> {output}")
    try:
        page = html_report.render(report, example_group(report) if args.example_html else None, plots=plots)
    except ValueError as exc:
        parser.error(str(exc))
    write_export(html, page)
    print(f"HTML -> {html}")


if __name__ == "__main__":
    main()
