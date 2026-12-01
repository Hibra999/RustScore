"""Combine benchmark CSV files and render the documentation figures."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]
FIELDS = (
    "language", "implementation", "metric", "n", "dtype", "rounds",
    "calls_per_round", "median_ms", "p95_ms", "value", "reference",
    "abs_error", "abs_tol", "rel_tol", "within_tolerance",
)
METRICS = {
    "mean_absolute_error": "MAE",
    "root_mean_squared_error": "RMSE",
    "r_squared": "R²",
    "accuracy_score": "Accuracy",
}
SIZES = (1_000, 100_000)
SOURCES = {
    ("Rust", "RustScore core"): ("Rust · core", "#32469e"),
    ("Python", "RustScore"): ("Python · RustScore", "#176d99"),
    ("Python", "scikit-learn"): ("Python · scikit-learn", "#a84720"),
    ("R", "RustScore"): ("R · RustScore", "#097b62"),
    ("R", "base R"): ("R · base R", "#7950a2"),
}
INK = "#1b2940"
SECONDARY = "#48586d"
GRID = "#dbe3ed"


def read_rows(directory):
    rows = []
    for name in ("rust", "python", "r"):
        path = directory / f"bench-{name}.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError(f"Unexpected CSV columns in {path}")
            for row in reader:
                row["within_tolerance"] = row["within_tolerance"].lower()
                rows.append(row)
    return rows


def comparable_dtype(source, metric):
    if metric != "accuracy_score":
        return "float64"
    return "int32" if source[0] == "R" else "int64"


def index_rows(rows):
    cases = {}
    expected = set()
    for source in SOURCES:
        for size in SIZES:
            for metric in METRICS:
                expected.add((source, size, metric, comparable_dtype(source, metric)))
                if source[0] == "Python" and metric != "accuracy_score":
                    expected.add((source, size, metric, "float32"))
    for row in rows:
        key = ((row["language"], row["implementation"]), int(row["n"]), row["metric"], row["dtype"])
        median = float(row["median_ms"])
        p95 = float(row["p95_ms"])
        error = float(row["abs_error"])
        if key in cases or key not in expected:
            raise ValueError(f"Duplicate or unexpected benchmark case {key}")
        if not (0 < median <= p95 < math.inf and 0 <= error < math.inf):
            raise ValueError(f"Invalid timing or absolute error for {key}")
        if int(row["rounds"]) != 15 or int(row["calls_per_round"]) < 1:
            raise ValueError(f"Invalid number of rounds or calls for {key}")
        cases[key] = (median, p95, error)
    missing = expected - cases.keys()
    if missing:
        raise ValueError(f"Missing benchmark cases: {sorted(missing)}")
    return cases


def style_axis(axis):
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(axis="both", length=0, colors=SECONDARY, labelsize=9)


def heading(figure, title, subtitle):
    figure.text(0.043, 0.965, title, size=23, weight="bold", color=INK, va="top")
    figure.text(0.043, 0.923, subtitle, size=10.5, color=SECONDARY, va="top")


def runtime_chart(cases, target):
    figure, axes = plt.subplots(4, 2, figsize=(14, 10), sharex=True)
    figure.subplots_adjust(left=0.17, right=0.975, top=0.849, bottom=0.096, hspace=0.45, wspace=0.13)
    heading(figure, "Metric latency across language entry points",
            "Milliseconds per call on dense inputs · Lower is faster · Common logarithmic scale")
    figure.legend(
        handles=[Patch(color="#667991", label="Median"),
                 Line2D([0], [0], color=INK, marker="|", label="p95", markersize=9)],
        loc="upper right", bbox_to_anchor=(0.975, 0.914), frameon=False, ncol=2, fontsize=10,
    )

    timings = [value for (_, _, _, dtype), value in cases.items() if dtype != "float32"]
    floor = math.floor(math.log10(min(median for median, _, _ in timings)))
    ceiling = math.ceil(math.log10(max(p95 for _, p95, _ in timings)))
    ticks = [10.0 ** exponent for exponent in range(floor, ceiling + 1)]
    for i, (metric, label) in enumerate(METRICS.items()):
        for j, n in enumerate(SIZES):
            axis = axes[i, j]
            style_axis(axis)
            axis.set_xscale("log")
            axis.set_xlim(ticks[0], ticks[-1])
            axis.set_xticks(ticks, labels=[f"{tick:g}" for tick in ticks])
            axis.tick_params(axis="x", which="minor", length=0)
            axis.set_ylim(len(SOURCES) - 0.5, -0.5)
            axis.set_yticks(range(len(SOURCES)), labels=[name for name, _ in SOURCES.values()] if j == 0 else [])
            axis.set_title(f"{label}  ·  n = {n:,}", loc="left", fontsize=11, weight="bold", color=INK, pad=8)
            for k, (source, (_, color)) in enumerate(SOURCES.items()):
                median, p95, _ = cases[source, n, metric, comparable_dtype(source, metric)]
                axis.barh(k, median - ticks[0], left=ticks[0], height=0.58, color=color)
                axis.hlines(k, median, p95, color=INK, linewidth=1.2)
                axis.plot(p95, k, "|", color=INK, markersize=8, markeredgewidth=1.25)

    figure.text(0.17, 0.056, "Milliseconds per call (log scale)", size=11, weight="bold", color=INK)
    figure.text(0.17, 0.032, "Regression uses float64. Accuracy uses int64 in Rust and Python and int32 in R.",
                size=9, color=SECONDARY)
    figure.savefig(target, dpi=170, facecolor="white")
    plt.close(figure)


def precision_chart(cases, target):
    figure = plt.figure(figsize=(13, 8.4))
    grid = figure.add_gridspec(2, 2, height_ratios=(1, 1.35), left=0.18, right=0.97,
                               top=0.812, bottom=0.135, wspace=0.20, hspace=0.58)
    heading(figure, "Input precision and numerical agreement",
            "Python float32 versus float64 timings · Absolute error from a direct formula on the same inputs")

    python = [source for source in SOURCES if source[0] == "Python"]
    regression = [metric for metric in METRICS if metric != "accuracy_score"]
    ratios = {(source, n, metric): cases[source, n, metric, "float32"][0] / cases[source, n, metric, "float64"][0]
              for source in python for n in SIZES for metric in regression}
    left, right = min(ratios.values()), max(ratios.values())
    for j, n in enumerate(SIZES):
        axis = figure.add_subplot(grid[0, j])
        style_axis(axis)
        axis.axvline(1.0, color="#7a8a9f", linestyle="--", linewidth=1.1)
        axis.set_xlim(min(left * 0.92, 0.9), max(right * 1.08, 1.1))
        for i, source in enumerate(python):
            _, color = SOURCES[source]
            axis.scatter([ratios[source, n, metric] for metric in regression],
                         [k + (i - 0.5) * 0.24 for k in range(len(regression))],
                         s=60, color=color, marker=("o", "s")[i], zorder=3)
        axis.set_ylim(len(regression) - 0.5, -0.5)
        axis.set_yticks(range(len(regression)), labels=[METRICS[key] for key in regression] if j == 0 else [])
        axis.set_title(f"Python timing ratio · n = {n:,}", loc="left", fontsize=11, weight="bold", color=INK)
        axis.set_xlabel("Median float32 time ÷ median float64 time", fontsize=9, color=SECONDARY)
    figure.legend(
        handles=[Line2D([0], [0], marker=("o", "s")[i], linestyle="none", markersize=7,
                        color=SOURCES[source][1], label=SOURCES[source][0]) for i, source in enumerate(python)],
        loc="upper right", bbox_to_anchor=(0.975, 0.906), ncol=2, frameon=False, fontsize=9,
    )

    axis = figure.add_subplot(grid[1, :])
    style_axis(axis)
    errors = {}
    for (source, _, _, dtype), (_, _, error) in cases.items():
        group = "integer" if dtype.startswith("int") else dtype
        errors[source, group] = max(error, errors.get((source, group), 0.0))
    positives = [error for error in errors.values() if error > 0]
    floor = math.floor(math.log10(min(positives, default=1e-16)))
    ceiling = math.ceil(math.log10(max(positives, default=1e-12)))
    linear = 10.0 ** floor
    ticks = [10.0 ** value for value in range(floor, ceiling + 1, 2)]
    axis.set_xscale("symlog", linthresh=linear)
    axis.set_xlim(-0.22 * linear, 10.0 ** ceiling)
    axis.set_xticks([0.0, *ticks], labels=["0", *[f"{tick:.0e}" for tick in ticks]])
    axis.set_ylim(len(SOURCES) - 0.5, -0.5)
    axis.set_yticks(range(len(SOURCES)), labels=[label for label, _ in SOURCES.values()])
    axis.set_title("Maximum absolute error by input dtype", loc="left", fontsize=11, weight="bold", color=INK, pad=9)
    styles = {"float32": ("s", -0.20), "float64": ("o", 0.0), "integer": ("D", 0.20)}
    for i, (source, (_, color)) in enumerate(SOURCES.items()):
        for dtype, (marker, offset) in styles.items():
            if (source, dtype) in errors:
                axis.scatter(errors[source, dtype], i + offset, color=color, marker=marker, s=54, zorder=3)
    axis.legend(
        handles=[Line2D([0], [0], marker=marker, linestyle="none", color=INK, label=dtype)
                 for dtype, (marker, _) in styles.items()],
        loc="lower right", ncol=3, frameon=False, fontsize=9,
    )
    figure.text(0.18, 0.075, "Absolute error (linear near zero, logarithmic above)",
                size=10, weight="bold", color=INK)
    figure.text(0.18, 0.044, "Exact matches appear at zero.",
                size=9, color=SECONDARY)
    figure.savefig(target, dpi=170, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / ".work")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs/assets/benchmarks")
    args = parser.parse_args()
    rows = read_rows(args.input_dir)
    cases = index_rows(rows)
    environment = json.loads((args.input_dir / "bench-environment.json").read_text(encoding="utf-8-sig"))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "benchmarks.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    runtime_chart(cases, args.output_dir / "runtime.png")
    precision_chart(cases, args.output_dir / "precision.png")
    print(f"Rendered {len(rows)} benchmark rows in {args.output_dir}")


if __name__ == "__main__":
    main()
