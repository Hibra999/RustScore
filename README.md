<p align="center">
  <img src="docs/assets/rustscore.png" width="160" alt="RustScore logo, a terracotta crab framing a histogram">
</p>

<h1 align="center">RustScore</h1>

**Model evaluation metrics implemented in Rust, with native Python and R bindings.**

[Documentation](https://hibra999.github.io/RustScore/) · [Releases](https://github.com/Hibra999/RustScore/releases) · [Benchmarks](https://hibra999.github.io/RustScore/benchmarks/) · [Guía en español](https://hibra999.github.io/RustScore/es/)

## What RustScore does

RustScore compares model predictions with observed values. Version 0.2.0 provides 91 definitions across regression, classification, clustering, segmentation, image comparison, pairwise distances and kernels, forecasting, fairness, and survival analysis. The [metric reference](https://hibra999.github.io/RustScore/reference/) shows each formula, signature, and expected result.

Model evaluation depends on choices such as class averaging, mask spacing, and how to handle an undefined score. RustScore grew from the idea behind AllMetrics and keeps these choices in one documented implementation that both bindings use. [AllMetrics paper](https://arxiv.org/abs/2505.15931)

## Download

Choose a version in [GitHub Releases](https://github.com/Hibra999/RustScore/releases) to download source or a platform package.

| Interface | Start here |
| --- | --- |
| Rust | Clone the repository and run `cargo test --locked -p rustscore-core`. |
| Python | Follow the [Python binding guide](https://hibra999.github.io/RustScore/python/). |
| R | Follow the [R binding guide](https://hibra999.github.io/RustScore/r/). |

## Coverage and performance

The [coverage catalog](https://hibra999.github.io/RustScore/coverage/) tracks the baseline and four frozen reference libraries. The [benchmark report](https://hibra999.github.io/RustScore/benchmarks/) records latency and numerical error by implementation, input size, and data type.

## Development

Use stable Rust, CPython 3.11 or later, and R 4.4 or later. Regenerate the API bindings and documentation after changing the metric catalog.

    python -m pip install "maturin>=1.9,<2" -r requirements-docs.txt
    python scripts/generate.py
    cargo test --locked
    python -m pip install .
    python tests/check_python.py
    python scripts/package_r.py
    R CMD check --no-manual dist/rustscore_0.2.0.tar.gz
    python -m mkdocs build --strict

## License

MIT. See [LICENSE](LICENSE) and the [AllMetrics source and documentation](https://github.com/MohammadRSalmanpour/AllMetrics) that informed the initial catalog.
