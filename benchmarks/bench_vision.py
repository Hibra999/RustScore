"""Compare installed RustScore with NumPy for aligned boxes and video clips."""

import argparse
import csv
from functools import partial
import math
from pathlib import Path
import platform
import statistics

import matplotlib.pyplot as plt
import numpy as np
import rustscore

from bench_python import ROUNDS, calibrated_calls, elapsed_ns


def direct_iou(reference, prediction):
    low = np.maximum(reference[:, :2], prediction[:, :2])
    high = np.minimum(reference[:, 2:], prediction[:, 2:])
    intersection = np.maximum(high - low, 0).prod(axis=1)
    area = lambda boxes: (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    return (intersection / (area(reference) + area(prediction) - intersection)).mean()


def direct_psnr(reference, prediction):
    return -10 * np.log10(np.square(reference - prediction).mean())


def datasets():
    i = np.arange(512, dtype=np.float64)
    start = np.column_stack((i % 31, i // 31))
    boxes = np.column_stack((start, start + [4.0, 2.5]))
    predicted_boxes = boxes + 0.1 + 0.025 * (i % 9)[:, None]
    yield "Box IoU", boxes, predicted_boxes, rustscore.intersection_over_union, direct_iou

    i = np.arange(4 * 64 * 64).reshape(4, 64, 64)
    clip = ((13 * i + 3) % 251) / 250
    prediction = clip + (((37 * i + 7) % 29) - 14) * 0.002
    yield "Video PSNR", clip, prediction, rustscore.video_psnr, direct_psnr


def measure():
    for name, reference, predicted, native, numpy_metric in datasets():
        for dtype in (np.float32, np.float64):
            a = reference.astype(dtype)
            b = predicted.astype(dtype)
            oracle = float(numpy_metric(a.astype(np.float64), b.astype(np.float64)))
            functions = [partial(metric, a, b) for metric in (native, numpy_metric)]
            counts = [calibrated_calls(invoke) for invoke in functions]
            durations = [[], []]
            for round_index in range(ROUNDS):
                for index in (round_index % 2, 1 - round_index % 2):
                    calls = counts[index]
                    durations[index].append(elapsed_ns(functions[index], calls) / calls / 1e6)
            for engine, invoke, calls, timing in zip(("RustScore", "NumPy"), functions, counts, durations):
                score = float(invoke())
                tolerance = 1e-5 if dtype is np.float32 else 1e-11
                if not math.isclose(score, oracle, abs_tol=tolerance, rel_tol=tolerance):
                    raise ValueError(f"{engine} {name} disagrees with the reference for {dtype.__name__}")
                yield dict(metric=name, input_shape="x".join(map(str, a.shape)), dtype=dtype.__name__,
                           implementation=engine, rounds=ROUNDS, calls_per_round=calls,
                           median_ms=statistics.median(timing), p95_ms=max(timing),
                           score=score, reference=oracle, abs_error=abs(score - oracle))


def render(rows, path):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, metric in zip(axes, ("Box IoU", "Video PSNR")):
        for offset, engine, color in ((-0.19, "RustScore", "#ad492e"), (0.19, "NumPy", "#2f6f76")):
            matching = [row for row in rows if row["metric"] == metric and row["implementation"] == engine]
            positions = np.arange(len(matching)) + offset
            axis.bar(positions, [row["median_ms"] for row in matching], 0.34, label=engine, color=color)
            axis.scatter(positions, [row["p95_ms"] for row in matching], marker="_", color="#202020", zorder=3)
        axis.set_xticks([0, 1], ["float32", "float64"])
        axis.set_title(metric)
        axis.set_yscale("log")
        axis.set_ylabel("Milliseconds per call")
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend(loc="upper left")
    figure.suptitle("Median latency · horizontal marks show p95")
    figure.savefig(path, dpi=170)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".work/vision-benchmarks"))
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    rows = list(measure())
    with (output / "vision.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    render(rows, output / "vision-runtime.png")
    print(f"{platform.platform()} | Python {platform.python_version()} | NumPy {np.__version__} | RustScore {rustscore.__version__}")


if __name__ == "__main__":
    main()
