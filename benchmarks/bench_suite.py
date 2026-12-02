"""Measure RustScore public APIs and Rust core on deterministic inputs."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
import hashlib
from itertools import chain
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
from typing import Callable

import numpy as np
import rustscore
import sklearn
from sklearn import metrics
from threadpoolctl import threadpool_limits

from bench_python import BATCH_NS, FIELDS, FUNCTIONS, calibrated_calls, cases, elapsed_ns


ROOT = Path(__file__).resolve().parents[1]
KEYS = ("language", "implementation", "metric", "n", "dtype")
ROUND_FIELDS = (*KEYS, "family", "input_shape", "round", "ms_per_call")
SUMMARY_FIELDS = (*FIELDS, "family", "input_shape", "p25_ms", "p75_ms", "mad_ms",
                  "warmup_calls", "max_abs_error", "max_rel_error")
TABULAR_FAMILY = {name: "regression" for name in FUNCTIONS}
TABULAR_FAMILY["accuracy_score"] = "classification"
THREAD_ENV = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                    "MKL_NUM_THREADS", "BLIS_NUM_THREADS")}


@dataclass(frozen=True)
class Case:
    family: str
    metric: str
    shape: tuple[int, ...]
    n: int
    dtype: str
    expected: object
    methods: dict[str, Callable[[], object]]


def direct_iou(truth, prediction):
    low = np.maximum(truth[:, :2], prediction[:, :2])
    high = np.minimum(truth[:, 2:], prediction[:, 2:])
    intersection = np.maximum(high - low, 0).prod(axis=1)
    true_area = (truth[:, 2:] - truth[:, :2]).prod(axis=1)
    pred_area = (prediction[:, 2:] - prediction[:, :2]).prod(axis=1)
    return (intersection / (true_area + pred_area - intersection)).mean()


def direct_psnr(truth, prediction):
    return -10 * np.log10(np.square(truth - prediction).mean())


def direct_auc(truth, scores):
    # Sum positive-versus-negative pair orderings, awarding half credit for ties.
    values, groups = np.unique(scores, return_inverse=True)
    positive = np.bincount(groups, weights=truth, minlength=values.size)
    negative = np.bincount(groups, weights=1 - truth, minlength=values.size)
    return float(np.dot(positive, np.cumsum(negative) - negative * 0.5)
                 / (positive.sum() * negative.sum()))


def direct_nmi(truth, prediction):
    cells = np.zeros((truth.max() + 1, prediction.max() + 1), dtype=np.int64)
    np.add.at(cells, (truth, prediction), 1)
    p = cells / truth.size
    a, b = p.sum(axis=1), p.sum(axis=0)
    i, j = p.nonzero()
    joint = p[i, j]
    info = math.fsum(joint * np.log(joint / (a[i] * b[j])))
    entropy = math.fsum(-x * math.log(x) for x in chain(a, b) if x > 0)
    return 2 * info / entropy


def python_cases(torch_reference=None):
    for name, truth, prediction, expected in cases():
        native, comparator = FUNCTIONS[name]
        yield Case(TABULAR_FAMILY[name], name, truth.shape, truth.size, truth.dtype.name,
                   expected, {"RustScore": partial(native, truth, prediction),
                              "scikit-learn": partial(comparator, truth, prediction)})
    for n in (1_000, 100_000):
        index = np.arange(n, dtype=np.int64)
        truth = ((13 * index + 1) % 17 < 8).astype(np.int64)
        ranking = (0.6 * ((73 * index + 29) % 1109) / 1109 + 0.4 * truth)
        actual = (37 * index + 19) % 13
        predicted = np.where(index % 11 == 0, (actual + 1) % 13, (5 * actual) % 13)
        yield Case("clustering", "sklearn_normalized_mutual_info_score",
                   actual.shape, n, "int64", direct_nmi(actual, predicted),
                   {"RustScore": partial(rustscore.sklearn_normalized_mutual_info_score,
                                         actual, predicted),
                    "scikit-learn": partial(metrics.normalized_mutual_info_score,
                                            actual, predicted)})
        for dtype in (np.float32, np.float64):
            scores = ranking.astype(dtype)
            yield Case("classification", "roc_auc_score", scores.shape, n, scores.dtype.name,
                       direct_auc(truth, scores),
                       {"RustScore": partial(rustscore.roc_auc_score, truth, scores),
                        "scikit-learn": partial(metrics.roc_auc_score, truth, scores)})
            if torch_reference is not None:
                torch, hinge = torch_reference
                torch_truth, torch_scores = torch.from_numpy(truth), torch.from_numpy(scores)
                margins = (truth * 2 - 1) * scores.astype(np.float64)
                expected = np.maximum(1 - margins, 0).mean()
                yield Case("classification", "binary_hinge_loss", scores.shape, n,
                           scores.dtype.name, expected,
                           {"RustScore": partial(rustscore.binary_hinge_loss, truth, scores),
                            "TorchMetrics": partial(hinge, torch_scores, torch_truth)})
    for n in (128, 512):
        indices = np.arange(n, dtype=np.int64)
        features = ((indices[:, None] * (17 + 2 * np.arange(8)) + 23) % 257) / 32
        for dtype in (np.float32, np.float64):
            x = features.astype(dtype)
            extended = x.astype(np.float64)
            expected = np.linalg.norm(extended[:, None] - extended[None, :], axis=2)
            yield Case("pairwise", "euclidean_distances", x.shape, n, x.dtype.name, expected,
                       {"RustScore": partial(rustscore.euclidean_distances, x),
                        "scikit-learn": partial(metrics.euclidean_distances, x)})
    for n in (128, 2_048):
        index = np.arange(n, dtype=np.int64)
        corner = np.column_stack((index % 31, index // 31))
        reference = np.column_stack((corner, corner + [4, 2.5]))
        shifted = reference + 0.1 + 0.025 * (index % 9)[:, None]
        for dtype in (np.float32, np.float64):
            truth, prediction = reference.astype(dtype), shifted.astype(dtype)
            expected = direct_iou(truth.astype(np.float64), prediction.astype(np.float64))
            yield Case("detection", "intersection_over_union", truth.shape, n, truth.dtype.name,
                       expected,
                       {"RustScore": partial(rustscore.intersection_over_union, truth, prediction),
                        "NumPy": partial(direct_iou, truth, prediction)})
    for shape in ((4, 32, 32), (8, 64, 64)):
        index = np.arange(math.prod(shape), dtype=np.int64).reshape(shape)
        reference = ((13 * index + 3) % 251) / 250
        shifted = reference + (((37 * index + 7) % 29) - 14) * 0.002
        for dtype in (np.float32, np.float64):
            truth, prediction = reference.astype(dtype), shifted.astype(dtype)
            expected = direct_psnr(truth.astype(np.float64), prediction.astype(np.float64))
            yield Case("video", "video_psnr", shape, truth.size, truth.dtype.name, expected,
                       {"RustScore": partial(rustscore.video_psnr, truth, prediction),
                        "NumPy": partial(direct_psnr, truth, prediction)})


def timing_summary(timings):
    center = statistics.median(timings)
    p25, _, p75 = statistics.quantiles(timings, n=4, method="inclusive")
    return dict(median_ms=center, p25_ms=p25, p75_ms=p75,
                mad_ms=statistics.median(abs(t - center) for t in timings),
                p95_ms=sorted(timings)[math.ceil(0.95 * len(timings)) - 1])


def round_rows(key, timings):
    return [dict(key, round=index, ms_per_call=value)
            for index, value in enumerate(timings, start=1)]


def verify_value(score, expected, abs_tol, rel_tol):
    score, expected = np.asarray(score, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    if score.shape != expected.shape or not np.isfinite(score).all() or not np.isfinite(expected).all():
        raise ValueError("metric output shape or finite values do not match the reference")
    absolute = np.abs(score - expected)
    base = np.abs(expected)
    relative = np.divide(absolute, base, out=np.zeros_like(absolute), where=base != 0)
    value, reference = float(score.mean()), float(expected.mean())
    return dict(value=value, reference=reference, abs_error=abs(value - reference),
                abs_tol=abs_tol, rel_tol=rel_tol, max_abs_error=float(absolute.max()),
                max_rel_error=float(relative.max()),
                within_tolerance=str(bool(np.all(absolute <= abs_tol + rel_tol * base))).lower())


def measure_python(case, rounds):
    names = list(case.methods)
    calls = {name: calibrated_calls(case.methods[name]) for name in names}
    times = {name: [] for name in names}
    for round_index in range(rounds):
        for name in (names if round_index % 2 == 0 else reversed(names)):
            times[name].append(elapsed_ns(case.methods[name], calls[name]) / calls[name] / 1e6)
    shape = "x".join(map(str, case.shape))
    tolerances = (1e-6, 1e-5) if case.dtype == "float32" else (1e-11, 1e-10)
    for name in names:
        key = dict(language="Python", implementation=name, family=case.family, metric=case.metric,
                   n=case.n, dtype=case.dtype, input_shape=shape)
        numerical = verify_value(case.methods[name](), case.expected, *tolerances)
        summary = dict(key, rounds=rounds, warmup_calls=3, calls_per_round=calls[name],
                       **timing_summary(times[name]), **numerical)
        yield summary, round_rows(key, times[name])


def read_external(summary_csv, rounds_csv):
    with rounds_csv.open(encoding="utf-8", newline="") as stream:
        observed = defaultdict(list)
        for row in csv.DictReader(stream):
            observed[tuple(row[key] for key in KEYS)].append(
                (int(row["round"]), float(row["ms_per_call"])))
    with summary_csv.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            samples = sorted(observed.pop(tuple(row[key] for key in KEYS)))
            if [index for index, _ in samples] != list(range(1, int(row["rounds"]) + 1)):
                raise ValueError(f"missing or duplicate raw rounds for {row}")
            timings = [duration for _, duration in samples]
            row["family"], row["input_shape"] = TABULAR_FAMILY[row["metric"]], row["n"]
            row["warmup_calls"] = 3
            row.update(timing_summary(timings))
            row.update(verify_value(float(row["value"]), float(row["reference"]),
                                    float(row["abs_tol"]), float(row["rel_tol"])))
            yield row, round_rows({key: row[key] for key in ROUND_FIELDS[:-2]}, timings)
    if observed:
        raise ValueError("raw measurement keys without summaries")


def write_csv(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def command_output(command):
    return subprocess.check_output(command, cwd=ROOT, encoding="utf-8").strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/assets/benchmarks"))
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--expect-version")
    parser.add_argument("--torchmetrics", action="store_true")
    parser.add_argument("--rscript", help="Rscript command or absolute path. Set R_LIBS_USER for the installed package.")
    parser.add_argument("--rust-core", type=Path, help="Path to the optimized example benchmark executable.")
    parser.add_argument("--cpu", default=platform.processor())
    parser.add_argument("--revision", help="Git revision of the measured RustScore source. Defaults to HEAD.")
    parser.add_argument("--rustc", help="rustc version string for the core binary, if supplied.")
    args = parser.parse_args()
    if args.rounds < 5:
        parser.error("--rounds requires at least five rounds")
    if args.expect_version and rustscore.__version__ != args.expect_version:
        parser.error(f"expected RustScore {args.expect_version}, found {rustscore.__version__}")
    try:
        revision = args.revision or command_output(["git", "rev-parse", "HEAD"])
    except (OSError, subprocess.CalledProcessError):
        revision = None

    versions = {"rustscore_python": rustscore.__version__, "python": platform.python_version(),
                "numpy": np.__version__, "scikit_learn": sklearn.__version__}
    fingerprints = {"python_extension_sha256": file_sha256(Path(rustscore._native.__file__))}
    torch_reference = None
    os.environ.update(THREAD_ENV)
    if args.torchmetrics:
        import torch
        import torchmetrics
        from torchmetrics.functional.classification import binary_hinge_loss

        torch.set_num_threads(1)
        torch_reference = (torch, binary_hinge_loss)
        versions.update(torch=torch.__version__, torchmetrics=torchmetrics.__version__)
    if args.rscript:
        r_version, r_package, r_libraries = command_output([
            args.rscript, "-e",
            'cat(as.character(getRversion()), as.character(packageVersion("rustscore")),'
            ' system.file("libs", package="rustscore"), sep="\\n")',
        ]).splitlines()
        versions.update(r=r_version, rustscore_r=r_package)
        libraries = sorted(path for path in Path(r_libraries).rglob("rustscore.*")
                           if path.suffix in {".dll", ".so", ".dylib"})
        if libraries:
            fingerprints["r_libraries_sha256"] = {path.name: file_sha256(path) for path in libraries}
        if args.expect_version and r_package != args.expect_version:
            parser.error(f"expected RustScore R {args.expect_version}, found {r_package}")

    all_rows = []
    all_rounds = []

    def include(measurements):
        for summary, rounds in measurements:
            if not all(math.isfinite(float(row["ms_per_call"])) and float(row["ms_per_call"]) > 0
                       for row in rounds):
                raise ValueError(f"invalid timings for {summary}")
            all_rows.append(summary)
            all_rounds.extend(rounds)

    with tempfile.TemporaryDirectory(prefix="rustscore-benchmark-") as directory:
        work = Path(directory)
        if args.rust_core:
            binary = args.rust_core.resolve()
            versions["rustc"] = args.rustc or command_output(["rustc", "--version"])
            fingerprints["rust_example_sha256"] = file_sha256(binary)
            summary, rounds = work / "rust-summary.csv", work / "rust-rounds.csv"
            with summary.open("w", encoding="utf-8", newline="") as stream:
                subprocess.run([str(binary), str(rounds), str(args.rounds)], cwd=ROOT,
                               env=dict(os.environ, **THREAD_ENV), stdout=stream, check=True)
            include(read_external(summary, rounds))
        with threadpool_limits(limits=1):
            for case in python_cases(torch_reference):
                include(measure_python(case, args.rounds))
        if args.rscript:
            summary, rounds = work / "r-summary.csv", work / "r-rounds.csv"
            command = [args.rscript, str(ROOT / "benchmarks" / "bench_r.R"),
                       str(summary), str(rounds), str(args.rounds)]
            subprocess.run(command, cwd=ROOT, env=dict(os.environ, **THREAD_ENV), check=True)
            include(read_external(summary, rounds))

    failures = [row for row in all_rows if row["within_tolerance"] != "true"]
    if failures:
        raise ValueError(f"{len(failures)} measurements differ from reference; first mismatch {failures[0]}")

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "current.csv", SUMMARY_FIELDS, all_rows)
    write_csv(args.output / "current-rounds.csv", ROUND_FIELDS, all_rounds)
    details = dict(schema_version=1, measured_at_utc=datetime.now(timezone.utc).isoformat(),
                   revision=revision, cpu=args.cpu, platform=platform.platform(),
                   architecture=platform.machine(), logical_processors=os.cpu_count(),
                   versions=versions, fingerprints=fingerprints, rounds=args.rounds, warmup_calls=3,
                   target_batch_ms=BATCH_NS / 1e6, thread_limit=1,
                   timing_unit="wall clock milliseconds per call",
                   p95_method="nearest rank", quartile_method="inclusive linear interpolation",
                   dispersion="median absolute deviation",
                   numeric_comparison="absolute error <= abs_tol + rel_tol * abs(reference)",
                   value_summary="scalar value or mean of the entire array; tolerances check every element",
                   relative_error="maximum absolute relative error among nonzero reference entries",
                   measurements=len(all_rows), round_measurements=len(all_rounds))
    (args.output / "current-environment.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(all_rows)} validated measurements and {len(all_rounds)} timed rounds.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
