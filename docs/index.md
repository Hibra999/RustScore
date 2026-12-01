# RustScore

RustScore evaluates regression, classification, clustering, segmentation, and paired images with the same Rust implementation in Python and R.

## Install Python

Use CPython 3.11 or later. Wheels are built for Linux x64, Windows x64, and macOS Intel and ARM.

    pip install RustScore

    import rustscore

    rustscore.mean_absolute_error([1, 2, 3], [1, 2, 4])
    rustscore.f1_score([0, 0, 1, 1], [0, 1, 1, 1])

## Install R

Download the matching binary from [GitHub Releases](https://github.com/Hibra999/RustScore/releases) on Windows or macOS. On Linux, use the source tarball with stable Rust, R development headers, and a C compiler.

    install.packages("downloaded-rustscore-artifact", repos = NULL)

    rustscore::mean_absolute_error(c(1, 2, 3), c(1, 2, 4))
    rustscore::f1_score(c(0, 0, 1, 1), c(0, 1, 1, 1))

## Input conventions

- Pass observations or labels first, followed by predictions. Feature-based clustering metrics take a matrix with observations in rows and a vector of cluster labels.
- Python accepts lists, tuples, and NumPy arrays. R accepts vectors, factors, matrices, and arrays. R factor labels are read as strings.
- Classification labels are sorted numerically or lexicographically. Pass explicit column labels when score columns are in a different order. Binary scores default to the greater label as the positive class.
- For indicator matrices in multilabel classification, rows are observations and columns are labels. The default average is micro for multilabel scores and binary for single-label binary scores.
- Nonfinite inputs and invalid shapes raise an error. A metric can have a defined infinite result, such as PSNR for identical images.
- Sample weights are nonnegative. Mask spacing follows the input axis order. A channel axis and a returned maximum-error index are zero-based in both bindings.

See the [metric reference](reference.md) for signatures and examples and the [catalog](coverage.md) for release coverage.
