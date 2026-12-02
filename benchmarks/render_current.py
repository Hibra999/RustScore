"""Render the expanded RustScore benchmark figures from published CSV data."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import quantiles

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator


ASSETS = Path(__file__).resolve().parents[1] / "docs/assets/benchmarks"
KEY_FIELDS = ("language", "implementation", "family", "metric", "n", "dtype", "input_shape")
DTYPES = ("float64", "float32", "integer")
INK = "#182b44"
SECONDARY = "#425773"
GRID = "#d9e3ed"
BAND = "#f2f6fa"
LABELS = {
    "mean_absolute_error": "MAE",
    "root_mean_squared_error": "RMSE",
    "r_squared": "R²",
    "accuracy_score": "Accuracy",
    "normalized_mutual_info_score": "Normalized mutual information",
    "sklearn_normalized_mutual_info_score": "Normalized mutual information",
    "roc_auc_score": "ROC AUC",
    "euclidean_distances": "Pairwise Euclidean",
    "box_iou": "Box IoU",
    "intersection_over_union": "Box IoU",
    "video_psnr": "Video PSNR",
    "hinge_loss": "Hinge loss",
    "binary_hinge_loss": "Binary hinge loss",
}
STYLES = {
    ("Rust", "RustScore core"): ("#3c528f", "D"),
    ("Python", "RustScore"): ("#00758d", "o"),
    ("Python", "scikit-learn"): ("#9a430e", "s"),
    ("Python", "NumPy"): ("#6053a0", "^"),
    ("Python", "SciPy"): ("#98547d", "P"),
    ("Python", "TorchMetrics"): ("#45664a", "v"),
    ("R", "RustScore"): ("#236849", "o"),
    ("R", "base R"): ("#803d74", "s"),
}


@dataclass(frozen=True, order=True)
class Case:
    family: str
    metric: str
    n: int
    shape: str

    @property
    def label(self):
        name = LABELS.get(self.metric, self.metric.replace("_", " ").capitalize())
        return f"{name} · {self.n:,}"


@dataclass(frozen=True)
class Result:
    source: tuple[str, str]
    case: Case
    dtype: str
    median_ms: float
    p25_ms: float
    p75_ms: float
    p95_ms: float
    absolute_error: float
    relative_error: float
    timings: tuple[float, ...]

    @property
    def group(self):
        return "integer" if self.dtype.startswith(("int", "uint")) else self.dtype


def rows(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(columns) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        yield from reader


def key(row):
    return tuple(row[field] for field in KEY_FIELDS)


def read_measurements(summary_path, rounds_path):
    raw = defaultdict(dict)
    for row in rows(rounds_path, (*KEY_FIELDS, "round", "ms_per_call")):
        number, timing = int(row["round"]), float(row["ms_per_call"])
        samples = raw[key(row)]
        if number in samples or not 0 < timing < math.inf:
            raise ValueError(f"Duplicate round or invalid timing: {key(row)}, round {number}")
        samples[number] = timing

    columns = (*KEY_FIELDS, "median_ms", "p25_ms", "p75_ms", "p95_ms", "rounds",
               "max_abs_error", "max_rel_error")
    results = []
    for row in rows(summary_path, columns):
        series = key(row)
        language, implementation, family, metric, size, dtype, shape = series
        measured = raw.pop(series, {})
        count = int(row["rounds"])
        ordered_rounds = sorted(measured)
        if count < 2 or ordered_rounds not in (list(range(count)), list(range(1, count + 1))):
            raise ValueError(f"Round IDs do not match summary for {series}")
        timings = tuple(measured[round_number] for round_number in ordered_rounds)
        p25, center, p75, p95 = (float(row[field]) for field in ("p25_ms", "median_ms", "p75_ms", "p95_ms"))
        actual_p25, actual_median, actual_p75 = quantiles(timings, n=4, method="inclusive")
        actual_p95 = sorted(timings)[math.ceil(0.95 * count) - 1]
        observed = (p25, center, p75, p95)
        expected = (actual_p25, actual_median, actual_p75, actual_p95)
        if not (
            0 < p25 <= center <= p75 <= p95 < math.inf
            and all(math.isclose(a, b, rel_tol=1e-8) for a, b in zip(observed, expected))
        ):
            raise ValueError(f"Summary timings do not match rounds for {series}")
        absolute, relative = (float(row[field]) for field in ("max_abs_error", "max_rel_error"))
        if not (0 <= absolute < math.inf and 0 <= relative < math.inf):
            raise ValueError(f"Invalid numerical error for {series}")
        result = Result((language, implementation), Case(family, metric, int(size), shape), dtype,
                        center, p25, p75, p95, absolute, relative, timings)
        if result.case.n < 1 or result.group not in DTYPES:
            raise ValueError(f"Invalid workload size or dtype for {series}")
        results.append(result)
    if raw or not results:
        raise ValueError("Benchmark summary and round data contain different cases")
    return results


def styles_for(sources):
    remaining = sorted(sources - STYLES.keys())
    colors = ("#ac4c38", "#4b6590", "#71652a", "#855f98", "#3b7570", "#9b5b6f")
    markers = ("X", "h", "d", "v", "p", "<")
    return {**STYLES, **{source: (colors[i % len(colors)], markers[i % len(markers)])
                        for i, source in enumerate(remaining)}}


def source_label(source):
    language, implementation = source
    label = "core" if implementation == "RustScore core" else implementation
    return f"{language} · {label}"


def source_order(source):
    return ("Rust", "Python", "R").index(source[0]), not source[1].startswith("RustScore"), source[1]


def style_axis(axis):
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(axis="both", length=0, labelsize=10, colors=SECONDARY, pad=7)


def heading(figure, title, subtitle):
    height = figure.get_figheight()
    figure.text(0.045, 1 - 0.30 / height, title, color=INK, fontsize=22, weight="bold", va="top")
    figure.text(0.045, 1 - 0.70 / height, subtitle, color=SECONDARY, fontsize=10.5, va="top")


def legend(figure, sources, styles):
    handles = [
        Line2D([], [], color=styles[source][0], marker=styles[source][1], linestyle="none",
               markersize=6.5, label=source_label(source))
        for source in sorted(sources, key=source_order)
    ]
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.042, 1 - 1.02 / figure.get_figheight()),
                  ncol=min(len(handles), 4), frameon=False, fontsize=9, columnspacing=1.4,
                  handletextpad=0.4, labelspacing=0.5)


def footer(figure, text):
    figure.text(0.045, 0.20 / figure.get_figheight(), text, fontsize=9, color=SECONDARY)


def save(figure, target):
    figure.savefig(target, dpi=160, facecolor="white", metadata={"Software": "RustScore benchmark renderer"})
    plt.close(figure)


def grouped_cases(axis, groups):
    positions = []
    labels = []
    cursor = 0.0
    for index, (case, items) in enumerate(sorted(groups.items())):
        if index % 2 == 0:
            axis.axhspan(cursor - 0.59, cursor + len(items) - 0.41, color=BAND, zorder=0)
        positions.extend((cursor + offset, item) for offset, item in enumerate(items))
        label = case.label
        if sum(other.label == label for other in groups) > 1:
            label += f" ({case.shape})"
        labels.append((cursor + (len(items) - 1) / 2, label))
        cursor += len(items) + 0.24
    axis.set_ylim(cursor - 0.6, -0.6)
    axis.set_yticks([position for position, _ in labels], labels=[label for _, label in labels])
    return positions


def log_ticks(axis, low, high, *, ratios=False):
    axis.set_xscale("log", base=2 if ratios else 10)
    axis.set_xlim(low, high)
    axis.xaxis.set_minor_locator(NullLocator())
    axis.xaxis.set_major_locator(LogLocator(base=2 if ratios else 10, numticks=12))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}" + ("×" if ratios else "")))


def runtime_chart(results, group, styles, target):
    groups = defaultdict(list)
    for result in sorted(results, key=lambda result: source_order(result.source)):
        groups[result.case].append(result)
    height = max(4.1, 2.35 + len(results) * 0.215 + len(groups) * 0.07)
    figure, axis = plt.subplots(figsize=(12, height))
    figure.subplots_adjust(left=0.28, right=0.962, top=1 - 1.76 / height, bottom=0.93 / height)
    heading(figure, f"Latency with {group} inputs",
            "Median marker · 25th–75th percentile band · p95 tick · Lower is faster")
    legend(figure, {result.source for result in results}, styles)
    style_axis(axis)
    lower = min(result.p25_ms for result in results)
    upper = max(result.p95_ms for result in results)
    log_ticks(axis, lower / 1.5, upper * 1.5)
    axis.set_xlabel("Milliseconds per call (log scale)", color=INK, labelpad=8)
    for position, result in grouped_cases(axis, groups):
        color, marker = styles[result.source]
        axis.hlines(position, result.p25_ms, result.p95_ms, color=color, linewidth=1.0)
        axis.hlines(position, result.p25_ms, result.p75_ms, color=color, linewidth=6, alpha=0.35)
        axis.plot(result.median_ms, position, marker=marker, color=color, markersize=5.7, zorder=3)
        axis.plot(result.p95_ms, position, marker="|", color=color, markersize=8, markeredgewidth=1.25)
    note = "Input shapes and per-round timings are in the accompanying CSV files."
    if group == "integer":
        note = "Integer storage is int64 in Python and Rust and int32 in R. The CSV records each input shape and dtype."
    footer(figure, note)
    save(figure, target)


def paired_ratios(results):
    references = defaultdict(list)
    wrappers = []
    for result in results:
        language, implementation = result.source
        if implementation == "RustScore":
            wrappers.append(result)
        elif implementation != "RustScore core":
            references[language, result.case, result.dtype].append(result)
    grouped = defaultdict(list)
    for wrapper in wrappers:
        for reference in references[wrapper.source[0], wrapper.case, wrapper.dtype]:
            grouped[wrapper.group].append((wrapper.case, reference.source, wrapper.median_ms / reference.median_ms))
    return grouped


def ratio_chart(results, styles, target):
    pairs = paired_ratios(results)
    if not pairs:
        raise ValueError("No same-language, same-dtype comparisons are available")
    groups = [group for group in DTYPES if pairs[group]]
    height = 2.1 + sum(0.95 + len(pairs[group]) * 0.235 for group in groups)
    figure, axes = plt.subplots(len(groups), 1, squeeze=False, figsize=(12, height), sharex=True,
                                gridspec_kw={"height_ratios": [len(pairs[group]) + 3 for group in groups]})
    figure.subplots_adjust(left=0.28, right=0.962, top=1 - 1.83 / height, bottom=0.77 / height, hspace=0.32)
    heading(figure, "RustScore latency relative to its references",
            "RustScore median ÷ reference median for the same language, workload and input dtype")
    legend(figure, {source for group in groups for _, source, _ in pairs[group]}, styles)
    ratios = [ratio for group in groups for _, _, ratio in pairs[group]]
    low, high = min(min(ratios) / 1.25, 0.85), max(max(ratios) * 1.25, 1.2)
    for axis, group in zip(axes[:, 0], groups):
        style_axis(axis)
        log_ticks(axis, low, high, ratios=True)
        axis.axvline(1.0, color="#697f96", linestyle="--", linewidth=1)
        axis.set_title(group, loc="left", fontsize=12, weight="bold", color=INK, pad=9)
        cases = defaultdict(list)
        for case, source, ratio in sorted(pairs[group], key=lambda pair: source_order(pair[1])):
            cases[case].append((source, ratio))
        for position, (source, ratio) in grouped_cases(axis, cases):
            color, marker = styles[source]
            axis.barh(position, ratio - 1, left=1, height=0.63, color=color, alpha=0.78, zorder=2)
            axis.plot(ratio, position, marker=marker, markersize=5.5, color=color, zorder=3)
    axes[-1, 0].set_xlabel("Latency ratio (log scale)", color=INK)
    footer(figure, "Below 1× means lower median latency for RustScore. Above 1× means lower median latency for the reference.")
    save(figure, target)


def grouped_sources(results):
    panels = defaultdict(lambda: defaultdict(list))
    for result in results:
        panels[result.group][result.source].append(result)
    return {group: {source: panels[group][source] for source in sorted(panels[group], key=source_order)}
            for group in DTYPES if panels[group]}


def source_ticks(axis, sources):
    style_axis(axis)
    axis.set_ylim(len(sources) - 0.55, -0.55)
    axis.set_yticks(range(len(sources)), labels=[source_label(source) for source in sources])
    for position in range(0, len(sources), 2):
        axis.axhspan(position - 0.49, position + 0.49, color=BAND, zorder=0)


def variability_chart(results, styles, target):
    panels = grouped_sources(results)
    height = 2.7 + sum(0.9 + 0.31 * len(sources) for sources in panels.values())
    figure, axes = plt.subplots(len(panels), 1, squeeze=False, figsize=(12, height), sharex=True,
                                gridspec_kw={"height_ratios": [len(sources) + 2 for sources in panels.values()]})
    figure.subplots_adjust(left=0.22, right=0.962, top=1 - 1.32 / height, bottom=0.8 / height, hspace=0.40)
    heading(figure, "Variation across measured rounds",
            "Each dot is one round’s per-call time divided by the median for its own benchmark case")
    all_ratios = [timing / result.median_ms for result in results for timing in result.timings]
    low, high = min(min(all_ratios) / 1.08, 0.8), max(max(all_ratios) * 1.08, 1.2)
    for axis, (group, sources) in zip(axes[:, 0], panels.items()):
        source_ticks(axis, sources)
        log_ticks(axis, low, high, ratios=True)
        ticks = (0.125, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 4.0, 8.0, 16.0)
        axis.set_xticks([tick for tick in ticks if low <= tick <= high])
        axis.axvline(1, color="#697f96", linewidth=1, linestyle="--")
        axis.set_title(group, loc="left", fontsize=12, weight="bold", color=INK, pad=8)
        for position, (source, cases) in enumerate(sources.items()):
            color, _ = styles[source]
            ratios = [timing / result.median_ms for result in cases for timing in result.timings]
            offsets = [position + (((i * 89) % 257) / 256 - 0.5) * 0.66 for i in range(len(ratios))]
            axis.scatter(ratios, offsets, s=12, color=color, alpha=0.32, linewidths=0, zorder=3)
    axes[-1, 0].set_xlabel("Round time ÷ case median (log scale)", color=INK)
    footer(figure, "Vertical spacing separates overlapping dots. Every measured round is included.")
    save(figure, target)


def error_ticks(axis, errors):
    positive = [error for error in errors if error > 0]
    if not positive:
        axis.set_xlim(-0.1, 1)
        axis.set_xticks([0], labels=["0"])
        return
    floor = math.floor(math.log10(min(positive)))
    ceiling = math.ceil(math.log10(max(positive)))
    spacing = max(1, math.ceil((ceiling - floor) / 5))
    linear = 10.0 ** floor
    ticks = [10.0 ** exponent for exponent in range(floor, ceiling + 1, spacing)]
    axis.set_xscale("symlog", linthresh=linear)
    axis.set_xlim(-0.34 * linear, max(ticks[-1], max(positive)) * 1.65)
    axis.set_xticks([0.0, *ticks], labels=["0", *[f"{value:.0e}" for value in ticks]])
    axis.xaxis.set_minor_locator(NullLocator())


def precision_chart(results, styles, target):
    panels = grouped_sources(results)
    height = 2.7 + sum(0.9 + 0.31 * len(sources) for sources in panels.values())
    figure, axes = plt.subplots(len(panels), 2, squeeze=False, figsize=(13, height),
                                gridspec_kw={"height_ratios": [len(sources) + 2 for sources in panels.values()]})
    figure.subplots_adjust(left=0.20, right=0.969, top=1 - 1.33 / height, bottom=0.78 / height,
                           hspace=0.46, wspace=0.18)
    heading(figure, "Numerical agreement by input dtype",
            "Each point shows the largest error for a measured workload against its recorded reference")
    for row, (group, sources) in enumerate(panels.items()):
        for column, (field, title) in enumerate((("absolute_error", "Absolute error"), ("relative_error", "Relative error"))):
            axis = axes[row, column]
            source_ticks(axis, sources)
            if column:
                axis.tick_params(axis="y", labelleft=False)
            axis.set_title(f"{group} · {title}", loc="left", fontsize=12, weight="bold", color=INK, pad=9)
            errors = [getattr(result, field) for cases in sources.values() for result in cases]
            error_ticks(axis, errors)
            for position, (source, cases) in enumerate(sources.items()):
                color, marker = styles[source]
                values = [getattr(result, field) for result in sorted(cases, key=lambda result: result.case)]
                offsets = [position + (index / max(1, len(values) - 1) - 0.5) * 0.60
                           if len(values) > 1 else position for index in range(len(values))]
                axis.scatter(values, offsets, s=30, color=color, marker=marker, alpha=0.7, linewidths=0, zorder=3)
    footer(figure, "Exact matches stay at zero. Relative error omits zero references. Positive errors use logarithmic spacing.")
    save(figure, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ASSETS)
    parser.add_argument("--output-dir", type=Path, default=ASSETS)
    args = parser.parse_args()
    results = read_measurements(args.input_dir / "current.csv", args.input_dir / "current-rounds.csv")
    environment = json.loads((args.input_dir / "current-environment.json").read_text(encoding="utf-8-sig"))
    styles = styles_for({result.source for result in results})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for group in DTYPES:
        selected = [result for result in results if result.group == group]
        if selected:
            runtime_chart(selected, group, styles, args.output_dir / f"current-runtime-{group}.png")
    ratio_chart(results, styles, args.output_dir / "current-runtime-ratios.png")
    variability_chart(results, styles, args.output_dir / "current-variability.png")
    precision_chart(results, styles, args.output_dir / "current-precision.png")
    print(f"Rendered {len(results)} benchmark cases on {environment.get('cpu', 'the recorded host')} in {args.output_dir}")


if __name__ == "__main__":
    main()
