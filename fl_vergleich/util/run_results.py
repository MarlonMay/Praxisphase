"""Persistence and completeness rules shared by the runner and offline export."""
import json
import math
from datetime import datetime
from itertools import count
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def split_folder(split, alpha):
    if split == "dirichlet":
        return f"dirichlet-alpha-{alpha}"
    if split == "iid":
        return "iid"
    raise ValueError(f"Unknown partition type: {split}")


def create_run_directory(root, profile, methods):
    try:
        start = datetime.now(ZoneInfo("Europe/Berlin"))
    except ZoneInfoNotFoundError:  # Windows installations without an IANA database
        start = datetime.now().astimezone()
    name = f"{profile}-{start:%H-%M-%d-%m-%Y}-{methods}"
    for attempt in count(1):
        directory = root / (name if attempt == 1 else f"{name}-{attempt}")
        try:
            directory.mkdir(parents=True)
        except FileExistsError:
            continue
        return directory


ROUND = ("accuracy", "loss", "round_time", "train_time", "aggregation_time",
         "evaluation_time", "overhead_time", "memory", "peak_gpu_memory",
         "coordinator_peak_gpu_memory")
FINAL = ("test_accuracy", "test_loss", "total_time", "end_to_end_time",
         "run_peak_gpu_memory", "device_used_baseline_mib", "device_used_peak_mib",
         "cuda_training_steps", "cuda_training_processes", "cuda_processes_observed")


def numeric(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate_metrics(record):
    config, metrics = record["config"], record["metrics"]
    rounds = config["ROUNDS"]
    thresholds = config.get("PLATEAU_THRESHOLDS")
    if not isinstance(thresholds, (list, tuple)) or not thresholds:
        raise ValueError("missing plateau thresholds")
    if record.get("status") == "complete" and record.get("last_completed_round") != rounds:
        raise ValueError("last_completed_round does not match ROUNDS")
    cuda = record["device"].split(":")[0] == "cuda"
    if metrics.get("evaluation_split") != "validation":
        raise ValueError("expected evaluation_split=validation")
    for field in ROUND:
        if field in ("peak_gpu_memory", "coordinator_peak_gpu_memory") and not cuda:
            continue
        if field == "aggregation_time" and record["method"] == "Central":
            continue
        series = metrics.get(field)
        if not isinstance(series, list) or len(series) != rounds or not all(map(numeric, series)):
            raise ValueError(f"{field}: expected {rounds} finite round values")
    for field in FINAL if cuda else FINAL[:4]:
        if not numeric(metrics.get(field)):
            raise ValueError(f"{field}: missing or invalid final metric")
    reports = metrics.get("plateaus")
    for threshold in thresholds:
        entry = reports.get(str(threshold), reports.get(threshold)) if isinstance(reports, dict) else None
        if not isinstance(entry, dict) or not {"round", "elapsed_seconds", "recovery_round"} <= entry.keys():
            raise ValueError(f"missing plateau report for {threshold}")
        rnd, elapsed, recovery = entry["round"], entry["elapsed_seconds"], entry["recovery_round"]
        if rnd is None and elapsed is None and recovery is None:
            continue
        if (type(rnd) is not int or not 1 <= rnd <= rounds or not numeric(elapsed) or elapsed < 0
                or recovery is not None and (type(recovery) is not int or not rnd < recovery <= rounds)):
            raise ValueError(f"invalid plateau report for {threshold}")


def write_record(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def save_round(path, rnd, accuracy, loss, measurement):
    if path is None:
        return
    record = json.loads(path.read_bytes())
    if record["status"] != "running" or record["last_completed_round"] + 1 != rnd:
        raise ValueError(f"unexpected progress for round {rnd}")
    values = dict(measurement, accuracy=accuracy, loss=loss)
    if record["device"].startswith("cuda"):
        # Combined process peaks become available after measure_run finishes.
        values["coordinator_peak_gpu_memory"] = values.pop("peak_gpu_memory")
    for field, value in values.items():
        record["metrics"].setdefault(field, []).append(value)
    record["last_completed_round"] = rnd
    write_record(path, record)


def run_attempt(path, record, execute, verify=None):
    record.update(status="running", last_completed_round=0, metrics={"evaluation_split": "validation"})
    write_record(path, record)
    metrics = None
    try:
        metrics = execute()
        validate_metrics(dict(record, metrics=metrics))
        if verify is not None:
            verify(metrics)
        write_record(path, dict(record, metrics=metrics, status="complete",
                                last_completed_round=record["config"]["ROUNDS"]))
    except BaseException as exc:
        progress = json.loads(path.read_bytes())
        progress.update({k: v for k, v in record.items() if k not in ("metrics", "last_completed_round")})
        if metrics is not None:
            try:
                json.dumps(metrics, allow_nan=False)
            except (TypeError, ValueError):
                pass  # The journal still holds all previously persisted rounds.
            else:
                progress["metrics"].update(metrics)
        progress.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        write_record(path, progress)
        raise
    return metrics
