# RustScore

Model evaluation metrics with one Rust implementation and native Python and R bindings.

## Python

    pip install RustScore

    import rustscore

    rustscore.mean_absolute_error([1, 2, 3], [1, 2, 4])
    rustscore.accuracy_score(["cat", "dog"], ["cat", "dog"])

## R

Download the binary for your R version and platform from [GitHub Releases](https://github.com/Hibra999/RustScore/releases). Linux users can build the source archive with Cargo and the R development toolchain.

    install.packages("path/to/downloaded/artifact", repos = NULL)

    rustscore::mean_absolute_error(c(1, 2, 3), c(1, 2, 4))
    rustscore::accuracy_score(c("cat", "dog"), c("cat", "dog"))

## Documentation

See the [reference, installation instructions, and coverage catalog](https://hibra999.github.io/RustScore/). The project cites the [AllMetrics paper](https://arxiv.org/abs/2505.15931) and its [source and documentation](https://github.com/MohammadRSalmanpour/AllMetrics) for its initial scope.

## Development

Use stable Rust, CPython 3.11 or later, and R 4.4 or later. Regenerate the binding sources and metric reference when the catalog changes.

    python scripts/generate.py
    cargo test --locked
    python -m pip install "maturin>=1.9,<2" "mkdocs>=1.6,<2"
    python -m pip install .
    python tests/check_python.py
    python scripts/package_r.py
    R CMD check --no-manual dist/rustscore_0.1.0.tar.gz
    python -m mkdocs build --strict

## License

MIT. See [LICENSE](LICENSE).
