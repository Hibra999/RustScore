# Benchmarks

RustScore's consolidated `0.0.0` baseline was measured across 10 metrics, six families, and 96 combinations of implementation, input shape, and dtype. Each combination uses 21 timed rounds. The suite includes the optimized Rust core, both installed bindings, and matched scikit-learn, NumPy, TorchMetrics, and base R references. [Measurements](assets/benchmarks/current.csv) · [All 2,016 rounds](assets/benchmarks/current-rounds.csv) · [Environment and artifact fingerprints](assets/benchmarks/current-environment.json)

## Results at a glance

Python RustScore had a lower median in 10 of 36 same-language comparisons. At 1,000 observations, its float64 ROC AUC median was **0.109 ms** versus **1.207 ms** in scikit-learn. For the largest float32 video workload, NumPy took **0.0164 ms** and RustScore took **3.349 ms**. Base R had a lower median in all eight R comparisons on this host.

Selected measurements from the full dataset appear below. Each latency cell shows median and p95 milliseconds per call.

| Workload | Input | Binding | RustScore median / p95 ms | Reference | Reference median / p95 ms |
| --- | --- | --- | ---: | --- | ---: |
| MAE, 1,000 observations | `float64` | Python | 0.160 / 0.170 | scikit-learn | 0.308 / 0.334 |
| MAE, 100,000 observations | `float64` | Python | 12.510 / 12.804 | scikit-learn | 0.336 / 0.340 |
| Box IoU, 128 boxes | `float32` | Python | 0.154 / 0.155 | NumPy | 0.0409 / 0.0411 |
| Video PSNR, 8 × 64 × 64 | `float32` | Python | 3.349 / 3.390 | NumPy | 0.0164 / 0.0165 |
| Binary hinge loss, 1,000 observations | `float64` | Python | 0.0925 / 0.0936 | TorchMetrics | 0.0878 / 0.0991 |
| MAE, 100,000 observations | `float64` | R | 76.743 / 82.889 | Base R | 0.451 / 0.667 |

## Relative latency

The bars show the RustScore binding's median divided by the matched reference median. A ratio below `1×` means the binding took less time on that workload. Each pair uses the same language, input shape, and dtype.

![Horizontal bars show binding-to-reference median latency ratios, grouped by input dtype, with parity at 1×.](assets/benchmarks/current-runtime-ratios.png)

## Absolute latency

Each panel shows milliseconds per call on a logarithmic scale. The center marker is the median, the thick band spans p25 to p75, and the right tick is p95. Rust core timings start with native slices. The Python and R timings include input and result conversion through the installed public interfaces.

### Float64 inputs

![Median, interquartile range, and p95 latency in milliseconds per workload and implementation for float64 inputs.](assets/benchmarks/current-runtime-float64.png)

### Float32 inputs

![Median, interquartile range, and p95 latency in milliseconds per workload and implementation for float32 inputs.](assets/benchmarks/current-runtime-float32.png)

### Integer inputs

![Median, interquartile range, and p95 latency in milliseconds for integer labels, split by workload and implementation.](assets/benchmarks/current-runtime-integer.png)

## Timing variation

Each point is a timed round divided by its own workload median. This scale shows performance variation across rounds for both fast and slow calls. The CSV records the original timings and the median absolute deviation in milliseconds. [Round data](assets/benchmarks/current-rounds.csv)

![Actual round timings divided by their case median, grouped by implementation and dtype.](assets/benchmarks/current-variability.png)

## Numerical agreement

All 96 cases passed their recorded tolerances. Forty matched their reference exactly. The largest absolute error was `1.10e-6` for NumPy video PSNR on float32 input, `3.27e-13` for RustScore video PSNR on float64 input, and `5.55e-16` for normalized mutual information on int64 labels.

![Maximum absolute and relative errors by implementation and dtype, with exact matches shown at zero.](assets/benchmarks/current-precision.png)

The dtype labels describe input storage. RustScore evaluates numeric kernels in float64. For float32 workloads, the reference uses float64 formulas on the values stored in the float32 inputs. For array results such as pairwise distances and box IoU, every element must satisfy its tolerance. Relative error uses entries with a nonzero reference.

## Method and reproduction

The run used an Intel Core i9-14900KF on Windows 10 with Python 3.13.13, R 4.6.2, and Rust 1.100.1. The environment file records reference library versions, the measured RustScore source revision, and the SHA-256 fingerprints of the measured binaries. [Environment](assets/benchmarks/current-environment.json)

The suite prepares deterministic inputs before timing. Each implementation gets three warmup calls and a calibration targeting 25 ms per batch. It records 21 rounds and divides batch time by calls per batch. The Python and R runners alternate which implementation goes first. Supported libraries run with a single thread. The p95 uses nearest rank and the quartiles use inclusive linear interpolation.

Install the consolidated Python and R packages, NumPy, scikit-learn, Matplotlib, and TorchMetrics with CPU PyTorch. Check out the matching tag to run the included scripts. [Release packages](https://github.com/Hibra999/RustScore/releases/tag/v0.0.0-baseline.1) · [Python installation](python.md) · [R installation](r.md)

```sh
git checkout v0.0.0-baseline.1
cargo build --locked --release -p rustscore-core --example benchmark
python benchmarks/bench_suite.py --expect-version 0.0.0 --rounds 21 --rust-core target/release/examples/benchmark --rscript Rscript --torchmetrics
python benchmarks/render_current.py
```

On Windows, pass `target/release/examples/benchmark.exe` as the native executable. To generate just the figures, run the render command against the committed CSV files.

## Historical runs

- [Original 0.0.0 tabular results](assets/benchmarks/benchmarks.csv) · [Original environment](assets/benchmarks/environment.json) · [Original release](https://github.com/Hibra999/RustScore/releases/tag/v0.0.0)
- [0.3.0 vision and video results](assets/benchmarks/vision.csv) · [Vision and video latency chart](assets/benchmarks/vision-runtime.png) · [0.3.0 release](https://github.com/Hibra999/RustScore/releases/tag/v0.3.0)
