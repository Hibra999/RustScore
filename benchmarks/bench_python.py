"""Compare installed Python metric implementations on identical NumPy inputs."""

import argparse
import csv
from functools import partial
import math
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter_ns

import numpy as np
import rustscore
import sklearn
from sklearn import metrics


ROUNDS = 15
BATCH_NS = 25_000_000
FIELDS = (
    "language", "implementation", "metric", "n", "dtype", "rounds",
    "calls_per_round", "median_ms", "p95_ms", "value", "reference", "abs_error",
    "abs_tol", "rel_tol", "within_tolerance",
)
FUNCTIONS = {
    "mean_absolute_error": (rustscore.mean_absolute_error, metrics.mean_absolute_error),
    "root_mean_squared_error": (rustscore.root_mean_squared_error, metrics.root_mean_squared_error),
    "r_squared": (rustscore.r_squared, metrics.r2_score),
    "accuracy_score": (rustscore.accuracy_score, metrics.accuracy_score),
}


def regression_references(targets, predictions):
    # tolist preserves the values already quantized to the benchmark input dtype.
    targets = targets.tolist()
    predictions = predictions.tolist()
    count = len(targets)
    center = math.fsum(targets) / count
    squared_error = math.fsum((target - prediction) ** 2
                              for target, prediction in zip(targets, predictions))
    target_deviation = math.fsum((target - center) ** 2 for target in targets)
    return {
        "mean_absolute_error": math.fsum(abs(target - prediction)
                                         for target, prediction in zip(targets, predictions)) / count,
        "root_mean_squared_error": math.sqrt(squared_error / count),
        "r_squared": 1.0 - squared_error / target_deviation,
    }


def cases():
    for count in (1_000, 100_000):
        index = np.arange(count, dtype=np.int64)
        targets = ((37 * index + 11) % 1009) / 1009
        predictions = targets + (((17 * index + 5) % 29) - 14) * 0.002
        for dtype in (np.float32, np.float64):
            actuals = targets.astype(dtype, copy=False)
            estimates = predictions.astype(dtype, copy=False)
            for name, reference in regression_references(actuals, estimates).items():
                yield name, actuals, estimates, reference

        truth = ((13 * index + 1) % 17) < 8
        prediction = truth ^ (index % 11 == 0)
        actuals = truth.astype(np.int64)
        estimates = prediction.astype(np.int64)
        reference = math.fsum(a == b for a, b in zip(actuals.tolist(), estimates.tolist())) / count
        yield "accuracy_score", actuals, estimates, reference


def elapsed_ns(invoke, calls):
    start = perf_counter_ns()
    for _ in range(calls):
        invoke()
    return perf_counter_ns() - start


def calibrated_calls(invoke):
    for _ in range(3):
        invoke()
    calls = 1
    duration = elapsed_ns(invoke, calls)
    while duration < 4_000_000:
        calls *= 2
        duration = elapsed_ns(invoke, calls)
    return max(1, round(calls * BATCH_NS / duration))


def measure(name, targets, predictions, reference):
    implementations = ("RustScore", "scikit-learn")
    functions = [partial(metric, targets, predictions) for metric in FUNCTIONS[name]]
    calls = [calibrated_calls(invoke) for invoke in functions]
    durations = [[], []]
    for round_index in range(ROUNDS):
        # Alternate the order so either implementation can run first in a round.
        for index in (round_index % 2, 1 - round_index % 2):
            milliseconds = elapsed_ns(functions[index], calls[index]) / calls[index] / 1_000_000
            durations[index].append(milliseconds)

    abs_tol, rel_tol = (1e-6, 1e-5) if targets.dtype == np.float32 else (1e-11, 1e-10)
    for implementation, invoke, calls_per_round, samples in zip(implementations, functions, calls, durations):
        value = float(invoke())
        yield {
            "language": "Python",
            "implementation": implementation,
            "metric": name,
            "n": len(targets),
            "dtype": targets.dtype.name,
            "rounds": ROUNDS,
            "calls_per_round": calls_per_round,
            "median_ms": statistics.median(samples),
            "p95_ms": sorted(samples)[math.ceil(0.95 * ROUNDS) - 1],
            "value": value,
            "reference": reference,
            "abs_error": abs(value - reference),
            "abs_tol": abs_tol,
            "rel_tol": rel_tol,
            "within_tolerance": str(math.isclose(value, reference, abs_tol=abs_tol, rel_tol=rel_tol)).lower(),
        }


def write_results(stream, rows):
    writer = csv.DictWriter(stream, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the CSV to this file instead of stdout.")
    output = parser.parse_args().output
    print(
        f"{platform.platform()} | Python {platform.python_version()} | NumPy {np.__version__} | "
        f"RustScore {rustscore.__version__} | scikit-learn {sklearn.__version__}",
        file=sys.stderr,
    )
    rows = [row for case in cases() for row in measure(*case)]
    if output is None:
        write_results(sys.stdout, rows)
    else:
        with output.open("w", encoding="utf-8", newline="") as stream:
            write_results(stream, rows)
    return int(any(row["within_tolerance"] == "false" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
