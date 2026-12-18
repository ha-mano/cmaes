"""
Usage:
  compare.py BASE PR [--csv CSV]

Compare two records created by record.py, and print a report in Markdown.
Exit with status 1 if an error exceeds the largest tolerance.

Example:
  python3 tools/equivalence/compare.py base.npz pr.npz --csv errors.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

import numpy as np

from typing import Any

# An error is measured in units of the standard deviation of the base distribution.
TOLERANCES = [0.0, 1e-6, 1e-3]
PARAM_NAMES = ["mean", "sigma", "cov"]

LOG_ERROR_MIN = -17  # An error of zero is drawn here.
LOG_ERROR_MAX = 3
ERROR_COLOR = "#1f77b4"
TOLERANCE_COLOR = "#999999"

parser = argparse.ArgumentParser()
parser.add_argument("base")
parser.add_argument("pr")
parser.add_argument("--csv")
args = parser.parse_args()


def compute_errors(base: Any, pr: Any, scenario: str, item: str) -> np.ndarray:
    """Return the maximum error of an item at each iteration"""
    x_base, x_pr = base[f"{scenario}/{item}"], pr[f"{scenario}/{item}"]
    if x_base.shape != x_pr.shape:
        return np.full(len(x_base), np.inf)

    sigma = base[f"{scenario}/sigma"]
    C_diag = np.diagonal(base[f"{scenario}/cov"], axis1=1, axis2=2)
    std = sigma[:, np.newaxis] * np.sqrt(C_diag)

    diff = np.abs(x_pr - x_base)
    if item == "mean":
        errors = np.max(diff / std, axis=1)
    elif item == "sigma":
        errors = diff / sigma
    elif item == "cov":
        scale = np.sqrt(C_diag[:, :, np.newaxis] * C_diag[:, np.newaxis, :])
        errors = np.max(diff / scale, axis=(1, 2))
    else:
        # Solutions of an iteration are sampled from the distribution of the previous one.
        errors = np.max(diff / std[:-1, np.newaxis, :], axis=(1, 2))
    return np.where(np.isnan(errors), np.inf, errors)


def get_first_iteration(item: str) -> int:
    # The parameters are also recorded before the first iteration.
    return 0 if item in PARAM_NAMES else 1


def format_number(x: float) -> str:
    return "0" if x == 0 else f"{x:.1e}".replace("e-0", "e-").replace("e+0", "e+")


def format_first_violation(errors: np.ndarray, tolerance: float, first_iteration: int) -> str:
    violations = np.flatnonzero(errors > tolerance)
    if len(violations) == 0:
        return "✅"
    return f"❌ {violations[0] + first_iteration}"


def format_table(errors: dict[tuple[str, str], np.ndarray]) -> list[str]:
    headers = ["scenario", "item"]
    headers += ["identical" if t == 0 else f"≤ {t:.0e}".replace("e-0", "e-") for t in TOLERANCES]
    headers += ["max error"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---|---|" + ":-:|" * len(TOLERANCES) + "--:|",
    ]

    prev_scenario = None
    for (scenario, item), e in errors.items():
        cells = ["" if scenario == prev_scenario else scenario, item]
        cells += [format_first_violation(e, t, get_first_iteration(item)) for t in TOLERANCES]
        cells += [format_number(np.max(e))]
        lines.append("| " + " | ".join(cells) + " |")
        prev_scenario = scenario
    lines += ["", "✅: never violated, ❌ n: first violated at iteration n"]
    return lines


def format_chart(scenario: str, item: str, errors: np.ndarray) -> list[str]:
    first_iteration = get_first_iteration(item)
    with np.errstate(divide="ignore"):
        log_errors = np.clip(np.log10(errors), LOG_ERROR_MIN, LOG_ERROR_MAX)

    # Tolerances are drawn as horizontal lines behind the errors.
    log_tolerances = [np.log10(t) for t in TOLERANCES if t > 0]
    colors = [TOLERANCE_COLOR] * len(log_tolerances) + [ERROR_COLOR]
    config = {
        "xyChart": {"height": 300},
        "themeVariables": {"xyChart": {"plotColorPalette": ", ".join(colors)}},
    }

    lines = [
        "```mermaid",
        "%%{init: " + json.dumps(config) + "}%%",
        "xychart-beta",
        f'    title "{scenario} / {item}"',
        f'    x-axis "iteration" {first_iteration} --> {first_iteration + len(errors) - 1}',
        f'    y-axis "log10(error)" {LOG_ERROR_MIN - 1} --> {LOG_ERROR_MAX}',
    ]
    lines += [f"    line [{t:g}, {t:g}]" for t in log_tolerances]
    lines += ["    line [" + ", ".join([f"{v:.2f}" for v in log_errors]) + "]", "```"]
    return lines


def write_csv(path: str, errors: dict[tuple[str, str], np.ndarray]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "item", "iteration", "error"])
        for (scenario, item), e in errors.items():
            for i, error in enumerate(e):
                writer.writerow([scenario, item, i + get_first_iteration(item), error])


def main() -> None:
    base = np.load(args.base)
    pr = np.load(args.pr)
    assert base.files == pr.files, "Both records must be created from the same scenarios"

    errors = {}
    for key in base.files:
        if key == "algorithm":
            continue
        scenario, item = key.split("/")
        errors[(scenario, item)] = compute_errors(base, pr, scenario, item)

    lines = [f"### Equivalence check: {base['algorithm']}", ""]
    lines += format_table(errors)
    lines += [
        "",
        f"Charts: an error of 0 is drawn at {LOG_ERROR_MIN}, and gray lines are the tolerances",
    ]
    for (scenario, item), e in errors.items():
        lines += [""] + format_chart(scenario, item, e)
    print("\n".join(lines))

    if args.csv is not None:
        write_csv(args.csv, errors)

    if max(np.max(e) for e in errors.values()) > TOLERANCES[-1]:
        sys.exit(1)


if __name__ == "__main__":
    main()
