# Benchmarks

## Vision and video in 0.3.0

The Python benchmark compares one public RustScore call with an equivalent vectorized NumPy formula. Box IoU uses 512 aligned boxes. Video PSNR uses four 64 × 64 grayscale frames, with the squared errors pooled across the clip. Latency includes conversion of NumPy arrays in the RustScore binding.

![Grouped bars compare median latency in milliseconds for box IoU and video PSNR, split by float32 and float64 input. Horizontal marks show p95.](assets/benchmarks/vision-runtime.png)

| Metric | Input type | RustScore median / p95 ms | NumPy median / p95 ms | RustScore absolute error | NumPy absolute error |
|---|---|---:|---:|---:|---:|
| Box IoU | `float32` | 0.584 / 0.604 | 0.0713 / 0.0745 | `5.55e-16` | `3.56e-8` |
| Box IoU | `float64` | 0.348 / 0.358 | 0.0417 / 0.0425 | `2.33e-15` | `0` |
| Video PSNR | `float32` | 1.692 / 1.703 | 0.0120 / 0.0120 | `1.99e-13` | `4.96e-7` |
| Video PSNR | `float64` | 1.688 / 1.711 | 0.0120 / 0.0122 | `8.53e-14` | `0` |

All eight measurements met the tolerances against direct formulas computed in `float64` from the same quantized inputs. NumPy had lower latency in all four comparisons. The run used an Intel Core i9-14900KF on Windows 10, Python 3.13.13, and NumPy 2.5.5. Each median and p95 uses 15 calibrated rounds. Reproduce it with `python benchmarks/bench_vision.py` after installing RustScore 0.3.0 and the Python benchmark dependencies. [Vision and video data](assets/benchmarks/vision.csv)

## Tabular baseline in 0.0.0

This run compares the RustScore 0.0.0 core, its public Python and R bindings, and equivalent scikit-learn and base R calculations. The benchmarks use four metrics on dense inputs of 1,000 and 100,000 observations.

## Latency

![Eight logarithmic panels compare median and p95 latency for MAE, RMSE, R² and accuracy at both sizes. Each panel shows the Rust core, both Python implementations and both R implementations.](assets/benchmarks/runtime.png)

Each table cell shows median and p95 milliseconds per call. Regression uses `float64`. Accuracy uses identical 0 and 1 labels stored as `int64` in Rust and Python and `int32` in R.

| Observations | Metric | Rust core | Python RustScore | scikit-learn | R RustScore | Base R |
|---:|---|---:|---:|---:|---:|---:|
| 1,000 | MAE | 0.005753 / 0.005799 | 0.1621 / 0.1637 | 0.3176 / 0.3289 | 1.149 / 1.287 | 0.01254 / 0.01446 |
| 1,000 | RMSE | 0.02064 / 0.02085 | 0.1770 / 0.1781 | 0.3383 / 0.4683 | 1.248 / 1.342 | 0.008206 / 0.01046 |
| 1,000 | R² | 0.03550 / 0.03574 | 0.1161 / 0.1966 | 0.2263 / 0.3829 | 0.8042 / 0.8588 | 0.01274 / 0.01445 |
| 1,000 | Accuracy | 0.0002879 / 0.0002908 | 0.1150 / 0.1157 | 0.3332 / 0.3395 | 0.7665 / 0.8275 | 0.006262 / 0.006593 |
| 100,000 | MAE | 0.3338 / 0.3374 | 12.01 / 19.77 | 0.3325 / 0.5636 | 80.57 / 92.94 | 0.4436 / 0.6891 |
| 100,000 | RMSE | 1.222 / 1.228 | 21.26 / 21.33 | 0.5857 / 0.6030 | 126.5 / 163.7 | 0.7385 / 0.8011 |
| 100,000 | R² | 2.099 / 2.133 | 22.80 / 23.18 | 0.8398 / 0.8483 | 125.2 / 134.5 | 0.9136 / 1.069 |
| 100,000 | Accuracy | 0.02448 / 0.02484 | 29.46 / 29.87 | 2.772 / 2.811 | 92.14 / 131.5 | 0.2606 / 0.2971 |

On this machine, Python RustScore had lower medians than scikit-learn at 1,000 observations. At 100,000, scikit-learn had lower medians for all four metrics. Base R had lower medians than the R binding at both sizes. The comparison applies to the measured functions, inputs, versions, and entry points.

## Precision

![Two panels compare Python float32 and float64 latency ratios for MAE, RMSE and R². A third panel plots maximum absolute error by implementation and input dtype, with exact matches at zero.](assets/benchmarks/precision.png)

All 52 results met their tolerances. Of those, 25 matched their reference exactly, including every accuracy case. The maximum absolute error across the `float64` inputs was `9.09e-15`. Across `float32` inputs it was `2.08e-8` for scikit-learn R² at 1,000 observations.

| Implementation | Max float32 error | Max float64 error | Max integer error |
|---|---:|---:|---:|
| Rust core | Unmeasured | `9.09e-15` | `0` |
| Python RustScore | `2.94e-15` | `4.32e-15` | `0` |
| scikit-learn | `2.08e-8` | `1.74e-18` | `0` |
| R RustScore | Unmeasured | `4.32e-15` | `0` |
| Base R | Unmeasured | `0` | `0` |

Python measures `float32` error against a direct formula computed from the same quantized inputs. The dtype labels describe input storage. RustScore's numeric kernels operate on `float64` values. Base R supplies the direct-formula reference for the R cases, so its measured values reproduce that reference exactly. The plot places exact matches at zero using a linear region around zero and logarithmic spacing above it.

Absolute and relative tolerances are `1e-6` and `1e-5` for `float32`, and `1e-11` and `1e-10` for all other inputs. Python uses `math.isclose`. Rust and R compare absolute error with the sum of the absolute tolerance and the relative tolerance times the absolute reference value.

## Method

The three runners ran sequentially on an Intel Core i9-14900KF with Windows 10. The run used rustc 1.100.1, Python 3.13.13, NumPy 2.5.5, scikit-learn 1.9.1, and R 4.6.2. The environment file records the measured revision. [Environment and versions](assets/benchmarks/environment.json)

Each runner prepares the deterministic input arrays and direct-formula references before timing. It warms up each implementation, calibrates the number of calls toward 25 ms per round, then records 15 rounds. It divides each round's elapsed time by its call count. The p95 uses the nearest rank, which is the largest of the 15 per-call round timings.

The Rust runner uses the optimized Release profile. Python and R call their installed public interfaces, so their timings include each call's argument and result conversions. The core timings start with Rust slices. The CSV contains values, reference values, errors, tolerances, and timing summaries for every case. [Benchmark data](assets/benchmarks/benchmarks.csv)

## Reproduce

Download the 0.0.0 Python and R packages used for these measurements. Install NumPy, scikit-learn, and Matplotlib for Python, and make `cargo` and `Rscript` available. Run the three benchmark commands in order from the repository root. [RustScore 0.0.0 artifacts](https://github.com/Hibra999/RustScore/releases/tag/v0.0.0) · [Python installation](python.md) · [R installation](r.md)

```sh
python -c "from pathlib import Path; Path('.work').mkdir(exist_ok=True)"
cargo run --locked --release -p rustscore-core --example benchmark > .work/bench-rust.csv
python benchmarks/bench_python.py --output .work/bench-python.csv
Rscript benchmarks/bench_r.R .work/bench-r.csv
```

Record the measurement machine and software versions in `.work/bench-environment.json`, using the published environment file as a template. Render the data and figures with the same script used for this page.

```sh
python benchmarks/render.py
```
