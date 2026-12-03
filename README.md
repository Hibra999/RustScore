<p align="center">
  <img src="docs/assets/rustscore.png" width="160" alt="RustScore logo, a terracotta crab framing a histogram">
</p>

<h1 align="center">RustScore</h1>

**Model evaluation metrics implemented in Rust, with native Python and R bindings.**

[Documentation](https://hibra999.github.io/RustScore/) · [Metric reference](https://hibra999.github.io/RustScore/reference/) · [Benchmarks](https://hibra999.github.io/RustScore/benchmarks/) · [Releases](https://github.com/Hibra999/RustScore/releases)

## What RustScore does

RustScore compares model predictions with observed values. The consolidated `0.0.0` baseline provides **484 metric definitions** spanning regression, classification, forecasting, fairness, survival, vision, video, text, audio, generation, and retrieval. Each reference entry includes its formula, named inputs, and expected result. [Metric reference](https://hibra999.github.io/RustScore/reference/)

Model evaluation depends on choices such as class averaging, mask spacing, and how to handle an undefined score. RustScore grew from the idea behind AllMetrics and keeps these choices in one documented implementation that both bindings use. [AllMetrics paper](https://arxiv.org/abs/2505.15931)

## Download

Install the Python package from [PyPI](https://pypi.org/project/RustScore/):

```bash
python -m pip install RustScore
```

For offline Python wheels, R packages, and source archives, use the [latest GitHub release](https://github.com/Hibra999/RustScore/releases/latest). The [original consolidated build](https://github.com/Hibra999/RustScore/releases/tag/v0.0.0-baseline.1) remains available.

| Interface | Start here |
| --- | --- |
| Rust | Clone the repository and run `cargo test --locked -p rustscore-core`. |
| Python | Follow the [Python quickstart](https://hibra999.github.io/RustScore/python/). |
| R | Follow the [R binding guide](https://hibra999.github.io/RustScore/r/). |

## Evaluate predictions in Python

Pass the observed labels first and the predicted labels second.

```python
from rustscore import classification as rs

rs.accuracy_score([1, 0], [1, 0])  # 1.0
```

Or import one metric directly:

```python
from rustscore.classification import accuracy_score

accuracy_score([1, 0], [1, 0])  # 1.0
```

Existing imports from `rustscore` still work. See the [Python modules](https://hibra999.github.io/RustScore/python/#available-modules) for other tasks.

## Coverage and performance

The coverage catalog tracks the AllMetrics baseline and four frozen reference libraries. The benchmark report shows measured latency, variation across rounds, and numerical error by implementation, input size, and data type. [Coverage](https://hibra999.github.io/RustScore/coverage/) · [Benchmarks](https://hibra999.github.io/RustScore/benchmarks/)

## Development

Use stable Rust, CPython 3.11 or later, and R 4.4 or later. Regenerate the API bindings and documentation after changing the metric catalog.

    python -m pip install "maturin>=1.9,<2" -r requirements-docs.txt
    python scripts/generate.py
    cargo test --locked
    python -m pip install .
    python tests/check_python.py
    python scripts/package_r.py
    R CMD check --no-manual dist/rustscore_0.0.0.tar.gz
    zensical build --clean --strict

## License

MIT. See [LICENSE](LICENSE) and the [AllMetrics source and documentation](https://github.com/MohammadRSalmanpour/AllMetrics) that informed the initial catalog.
