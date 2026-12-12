"""Self-contained German HTML presentation of the offline benchmark export."""
from html import escape
import json

from config import get_config
from util.run_results import ROUND


MARKER = "<!doctype html>\n<!-- fl-vergleich: benchmark report -->"
METRICS = {
    "test_accuracy": ("Finale Test-Accuracy", "%"), "test_loss": ("Finaler Testverlust", ""),
    "end_to_end_time": ("Gesamtlaufzeit", "s"), "total_time": ("Zeit der Rundenschleife", "s"),
    "run_peak_gpu_memory": ("Peak-GPU-Speicher im Lauf", "MiB"),
    "run_peak_ram": ("Höchster gemessener Runden-Peak-RAM", "MiB"),
    "total_train_time": ("Lokale Trainingszeit über alle Runden", "s"),
    "total_aggregation_time": ("Aggregationszeit über alle Runden", "s"),
    "device_used_baseline_mib": ("Geräteweiter GPU-Speicher zu Beginn", "MiB"),
    "device_used_peak_mib": ("Geräteweiter Peak-GPU-Speicher", "MiB"),
    "cuda_training_steps": ("Optimizer-Schritte auf der GPU", ""),
    "cuda_training_processes": ("Trainierende GPU-Prozesse", ""),
    "cuda_processes_observed": ("Beobachtete GPU-Prozesse", ""),
    "accuracy": ("Validierungs-Accuracy", "%"), "loss": ("Validierungsverlust", ""),
    "round_time": ("Rundenzeit", "s"), "train_time": ("Trainingszeit", "s"),
    "aggregation_time": ("Aggregationszeit", "s"), "evaluation_time": ("Evaluationszeit", "s"),
    "overhead_time": ("Übrige Rundenzeit", "s"), "memory": ("Peak-RAM", "MiB"),
    "peak_gpu_memory": ("Peak-GPU-Speicher der Benchmarkprozesse", "MiB"),
    "coordinator_peak_gpu_memory": ("Peak-GPU-Speicher des Koordinators", "MiB"),
    "round": ("Plateau-Runde", ""), "elapsed_seconds": ("Zeit bis Plateau", "s"),
    "recovery_round": ("Erneute Verbesserung in Runde", ""),
}
STAT_HEADERS = ("Mittelwert über Seeds", "Standardabweichung", "Beitragende Seeds")
PRIMARY = ("test_accuracy", "test_loss", "run_peak_ram", "run_peak_gpu_memory", "total_train_time",
           "total_aggregation_time", "total_time", "end_to_end_time")
CSS = """
:root{font:16px/1.5 "Source Sans 3","Segoe UI",sans-serif;color:#172e35;background:#f1f5f4}
*{box-sizing:border-box}body{margin:0}main{max-width:70rem;margin:auto;padding:2rem clamp(1rem,4vw,3rem) 4rem}
header{border-top:5px solid #08786d;padding:1.6rem 0 1rem}h1,h2,h3,p{margin:0 0 .65rem}
h1{font-size:clamp(2rem,4vw,3.2rem);line-height:1.1;letter-spacing:-.04em}h2{font-size:1.4rem}
h3{font-size:1.06rem;margin-top:1.2rem}section{margin:1rem 0;padding:clamp(1rem,2.5vw,1.8rem);border:1px solid #ccd9d6;
background:white;border-radius:.65rem}summary{cursor:pointer;color:#075e56;font-weight:650;padding:.55rem 0}
details{border-top:1px solid #dce5e2;margin-top:.7rem}details>details{margin-left:1rem}
.scroll{overflow-x:auto;margin:.5rem 0 1rem}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:.55rem .75rem;border-bottom:1px solid #dce5e2;white-space:nowrap}
th{background:#e9f2ef;font-weight:600}th:first-child,td:first-child{text-align:left}
caption{text-align:left;font-weight:650;margin-bottom:.3rem}small{color:#405b62}pre,li{white-space:pre-wrap;overflow-wrap:anywhere}
a{color:#075e56}a:focus-visible,summary:focus-visible{outline:2px solid #075e56}ul{padding-left:1.3rem}
@media print{body,main{background:white;padding:0}section{border:0}tr{break-inside:avoid}summary{color:black}}
"""


def h(value):
    return escape(str(value))


def number(value):
    digits = ".3g" if 0 < abs(value) < 0.01 else ".3f"
    text = format(value, digits)
    if "." in text and "e" not in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(".", ",")


def table(headers, rows, caption=""):
    head = "".join(f'<th scope="col">{h(label)}</th>' for label in headers)
    body = "".join("<tr>" + "".join(f"<td>{h(cell)}</td>" for cell in row) + "</tr>" for row in rows)
    title = f"<caption>{h(caption)}</caption>" if caption else ""
    return f'<div class="scroll"><table>{title}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def fold(label, content):
    return f"<details><summary>{h(label)}</summary>{content}</details>"


def metric_value(metric, value, difference=False):
    if value is None:
        return "—"
    unit = METRICS[metric][1]
    suffix = "Prozentpunkte" if unit == "%" and difference else unit
    return (number(value * 100 if unit == "%" else value) + " " + suffix).strip()


def stat_cells(metric, stat, total, paired=False):
    return (metric_value(metric, stat["mean"], paired), metric_value(metric, stat["sd"], True),
            f"{stat['n']} von {total}")


def title(group):
    config = group["config"]
    split = config.get("PARTITION_TYPE", "unbekannt")
    split = (f"Dirichlet (α = {number(config['DIRICHLET_ALPHA'])})"
             if split == "dirichlet" and config.get("DIRICHLET_ALPHA") is not None else split.upper())
    method = group["method"].split("-")[0]
    method = {"FedAvg": "FedAvg-Referenz", "Central": "Zentral"}.get(method, method)
    context = ", ".join(group.get("reference_context", []))
    if context:
        method += f" ({context})"
    return f"{method} · {split} · {group['device'].upper()}"


def measurements(item, total, paired=False):
    headers = STAT_HEADERS
    if total == 1:
        headers = ("Messwert", *STAT_HEADERS[1:])
    elif paired:
        headers = ("Mittlere Differenz über Seed-Paare", "Standardabweichung", "Beitragende Seed-Paare")
    rows = [(METRICS[k][0], *stat_cells(k, item["final"][k], total, paired))
            for k in PRIMARY if k in item["final"]]
    content = table(("Messgröße", *headers), rows)
    gpu = [(METRICS[k][0], *stat_cells(k, stat, total, paired)) for k, stat in item["final"].items()
           if k not in PRIMARY and stat["n"]]
    if gpu:
        content += fold("Weitere GPU-Messwerte", table(("Messgröße", *headers), gpu))
    if "plateaus" in item:
        rows = []
        for threshold, values in sorted(item["plateaus"].items(), key=lambda entry: float(entry[0])):
            label = f"{number(100 * float(threshold))} %"
            for metric in ("round", "elapsed_seconds", "recovery_round"):
                rows.append((label, METRICS[metric][0], *stat_cells(metric, values[metric], total, paired)))
        content += "<h3>Plateauerkennung</h3><p>Runde und Zeit beziehen sich auf die Seeds mit erkanntem Plateau. " \
                   "Eine spätere Verbesserung zählt nur, wenn sie beobachtet wurde.</p>"
        if not any(v["reached"] for v in item["plateaus"].values()):
            content += f"<p>Bis Runde {len(item['rounds'])} hat kein Seed eine der Plateauschwellen erreicht.</p>"
        content += table(("Schwelle", "Messgröße", *headers), rows)
    histories = []
    for metric in ROUND:
        if any(r[metric]["n"] for r in item["rounds"]):
            rows = [(r["round"], *stat_cells(metric, r[metric], total, paired)) for r in item["rounds"]]
            histories.append(fold(METRICS[metric][0], table(("Runde", *headers), rows)))
    return content + fold("Rundenverlauf", "".join(histories))


def issue_list(issues, runs):
    labels = {"failed": "Fehlgeschlagen", "running": "Ohne Abschluss", "invalid_run": "Ungültiger Lauf",
              "failed_invocation": "Aufruf abgebrochen", "duplicate_seed": "Mehrere gültige Versuche",
              "conflicting_inputs": "Abweichende Eingaben", "incomplete_pairs": "Unvollständige Seed-Paare",
              "no_unique_matching_reference": "Keine eindeutige Referenz"}
    entries = []
    for issue in issues:
        source = issue.get("source", "")
        run = runs.get(source, {})
        label = labels.get(issue["reason"], issue["reason"])
        if run:
            label += f" · {run['method']} · Seed {run['seed']}"
        if issue.get("last_completed_round") is not None:
            label += f" · letzte vollständige Runde {issue['last_completed_round']}"
        detail = issue.get("error") or issue.get("details") or ""
        if isinstance(detail, dict):
            detail = detail.get("message") or json.dumps(detail, ensure_ascii=False)
        paths = issue.get("sources", [source])
        entries.append(f"<li><strong>{h(label)}</strong> {h(detail)}<br><small>{h(', '.join(paths))}</small></li>")
    return fold(f"Fehlversuche und Hinweise ({len(entries)})", "<ul>" + "".join(entries) + "</ul>")


def render(report, example=None, *, run_title=None, plots=()):
    benchmark = get_config("benchmark")
    headline = "Einzelbeispiel · MNIST" if example else "Frameworkvergleich · MNIST"
    pilot = bool(run_title) and any(g["group"]["config"].get("PROFILE") == "pilot" for g in report["groups"])
    if pilot:
        headline = "Pilotbericht · MNIST"
    intro = ("Ein gespeicherter Lauf zeigt den Aufbau des Berichts. Bei einem Seed bleibt die "
             "Standardabweichung offen." if example else
             f"Finale Ergebnisse erfordern {len(benchmark.SEEDS)} gültige Seeds mit jeweils {benchmark.ROUNDS} Runden. "
             "Die Standardabweichung beschreibt die Streuung zwischen den Seeds (ddof = 1).")
    if pilot:
        intro = "Die Pilotstatistik umfasst die vollständig abgeschlossenen Seeds dieses Aufrufs (Stichproben-SD, ddof = 1)."
    subtitle = f"<p>{h(run_title)}</p>" if run_title else ""
    parts = [MARKER, f'<html lang="de"><head><meta charset="utf-8"><meta name="viewport" '
             f'content="width=device-width, initial-scale=1"><title>{h(run_title or headline)}</title><style>{CSS}</style></head>'
             f'<body><main><header><h1>{headline}</h1>{subtitle}<p>{intro}</p></header>']
    if plots:
        parts.append("<section><h2>Diagramme</h2>")
        for label, files in plots:
            parts.append("<h3>" + h(label) + "</h3><ul>" + "".join(
                f'<li><a href="{h(path)}">{h(name)}</a></li>' for name, path in files) + "</ul>")
        parts.append("</section>")
    groups = [example] if example else report["groups"]
    raw = {r["source"]: r["record"] for r in report["raw_runs"]}
    if not example:
        statuses = {"complete": "Vollständig", "incomplete": "Offen", "diagnostic": "Diagnose"}
        overview = [(title(g["group"]), statuses[g["status"]], f"{g['n_valid']} von {len(benchmark.SEEDS)}",
                     ", ".join(map(str, g["missing_seeds"])) or "—")
                    for g in groups if g["status"] != "diagnostic"]
        parts.append("<section><h2>" + ("Pilotübersicht" if pilot else "Benchmarkübersicht") + "</h2>")
        if pilot:
            rows = [(title(g["group"]), "Vollständig" if "final" in g else "Offen", g["n_valid"],
                     ", ".join(map(str, g["missing_seeds"])) or "—") for g in groups]
            parts.append(table(("Konfiguration", "Status", "Gültige Seeds", "Fehlende Seeds"), rows))
        elif overview:
            parts.append(table(("Konfiguration", "Status", "Gültige Seeds", "Fehlende Seeds"), overview))
        else:
            parts.append("<p>Die Auswahl enthält noch keine Läufe für den Hauptbenchmark.</p>")
        diagnostics = [(title(g["group"]), g["group"]["config"]["ROUNDS"], g["n_valid"]) for g in groups
                       if g["status"] == "diagnostic"]
        if diagnostics and not pilot:
            parts.append(fold("Diagnoseläufe", table(("Konfiguration", "Runden", "Gültige Seeds"), diagnostics)))
        if report["issues"]:
            parts.append(issue_list(report["issues"], raw))
        parts.append("</section>")
        complete = [g for g in groups if g["status"] == "complete"]
        if complete:
            parts.append("<section><h2>Ergebnisse im Vergleich</h2>")
            for metric in PRIMARY:
                rows = [(title(g["group"]), *stat_cells(metric, g["final"][metric], g["n_valid"]))
                        for g in complete if g["final"][metric]["n"]]
                if rows:
                    parts.append(table(("Konfiguration", *STAT_HEADERS), rows, METRICS[metric][0]))
            parts.append("</section>")
    for item in groups:
        if "final" not in item:
            continue
        group = item["group"]
        cfg = group["config"]
        seeds = ", ".join(map(str, item["seeds"]))
        parts.extend(["<section><h2>" + h(title(group)) + "</h2>",
                      f"<p>Seeds: {h(seeds)} · Runden: {h(cfg['ROUNDS'])} · Clients: {h(cfg.get('NUM_CLIENTS', '—'))} · "
                      f"Lokale Epochen: {h(cfg.get('LOCAL_EPOCHS', '—'))}</p>",
                      measurements(item, item["n_valid"])])
        sources = "<ul>" + "".join(f"<li>Seed {h(raw[p]['seed'])} · {h(p)}</li>" for p in item["sources"]) + "</ul>"
        if not example:
            parts.append(seed_results([(raw[p]["seed"], raw[p]["metrics"]) for p in item["sources"]]))
        parts.append(fold("Konfiguration und Quelldateien",
                          "<pre>" + h(json.dumps(group, indent=2, ensure_ascii=False)) + "</pre>" + sources))
        parts.append("</section>")
    for pair in report["paired_differences"]:
        parts.append("<section><h2>Gepaarter Vergleich</h2><p>" + h(title(pair["candidate"])) + " minus " +
                     h(title(pair["reference"])) + ". Jede Differenz stammt aus Läufen mit demselben Seed "
                     "und Eingabemanifest.</p>")
        if not pair["same_torch_version"] or not pair["same_cuda_runtime"]:
            parts.append("<p>Die PyTorch- oder CUDA-Versionen der beiden Implementierungen unterscheiden sich.</p>")
        parts.append(measurements(pair, pair["n_pairs"], paired=True))
        parts.append(seed_results([(p["seed"], p["final"]) for p in pair["pairs"]], paired=True) + "</section>")
    parts.append("</main></body></html>")
    return "\n".join(parts)


def seed_results(records, paired=False):
    fields = ("test_accuracy", "test_loss", "end_to_end_time")
    rows = []
    for seed, metrics in records:
        cells = [metric_value(k, metrics[k], paired) for k in fields]
        rows.append((seed, *cells))
    return fold("Einzelwerte nach Seed", table(("Seed", *(METRICS[k][0] for k in fields)), rows))
