from math import isfinite
from statistics import mean

SMOOTHING_WINDOW = 3
PATIENCE = 5
DEFAULT_THRESHOLDS = (0.01, 0.02, 0.05)


def smoothed_losses(validation_losses):
    return [mean(validation_losses[end - SMOOTHING_WINDOW:end])
            for end in range(SMOOTHING_WINDOW, len(validation_losses) + 1)]


def detect_plateaus(validation_losses, elapsed_times, thresholds=DEFAULT_THRESHOLDS):
    """Report when each threshold first goes five rounds without improvement."""
    if len(validation_losses) != len(elapsed_times):
        raise ValueError("Provide one elapsed time per validation loss.")
    if any(not isfinite(loss) or loss < 0 for loss in validation_losses):
        raise ValueError("Validation losses must be finite and nonnegative.")

    smoothed = smoothed_losses(validation_losses)

    reports = {}
    for threshold in thresholds:
        if not 0 < threshold < 1:
            raise ValueError("Plateau thresholds must be fractions between zero and one.")
        plateau_round = elapsed_seconds = recovery_round = None
        if smoothed:
            best = smoothed[0]
            rounds_without_improvement = 0
            for round_number, loss in enumerate(smoothed[1:], SMOOTHING_WINDOW + 1):
                if loss < best and loss <= best * (1 - threshold):
                    if plateau_round is not None:
                        recovery_round = round_number
                        break
                    best = loss
                    rounds_without_improvement = 0
                else:
                    rounds_without_improvement += 1
                    if rounds_without_improvement == PATIENCE:
                        plateau_round = round_number
                        elapsed_seconds = elapsed_times[round_number - 1]

        reports[threshold] = {
            "round": plateau_round,
            "elapsed_seconds": elapsed_seconds,
            "recovery_round": recovery_round,
        }
    return reports


def format_plateaus(reports):
    summaries = []
    for threshold, report in reports.items():
        label = f"{threshold * 100:g}%"
        if report["round"] is None:
            summaries.append(f"{label} not reached")
            continue
        summary = f"{label} round {report['round']} ({report['elapsed_seconds']:.2f}s)"
        if report["recovery_round"] is not None:
            summary += f", improved again in round {report['recovery_round']}"
        summaries.append(summary)
    return "Plateau | " + " | ".join(summaries)
