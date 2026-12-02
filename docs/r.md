# R binding

Download a matching binary from [GitHub Releases](https://github.com/Hibra999/RustScore/releases) on Windows or macOS. Linux users can build the source tarball with stable Rust, R development headers, and a C compiler.

Download the artifact to your working directory, then pass its filename to `install.packages()`.

```r
artifact <- "rustscore_0.10.0.zip"
install.packages(artifact, repos = NULL)
```

## Evaluate predictions

The values in `y_true` are observations. The values in `y_pred` are the model’s predictions. The mean absolute error for this input is 1/3.

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
score <- rustscore::mean_absolute_error(y_true = y_true, y_pred = y_pred)
print(score)
```

Use vectors, factors, matrices, or arrays according to the metric. RustScore reads R factors as string labels. See the [metric reference](reference.md) for input conventions and examples.
