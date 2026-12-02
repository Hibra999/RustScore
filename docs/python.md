# Python binding

Use CPython 3.11 or later. Wheels are built for Linux x64, Windows x64, and macOS Intel and ARM.

Download the wheel for your platform from [GitHub Releases](https://github.com/Hibra999/RustScore/releases). For example, on Windows x64, run this command from the directory containing the wheel.

    pip install rustscore-0.11.0-cp311-abi3-win_amd64.whl

For versions available on PyPI, use the package name instead of a wheel filename.

    pip install RustScore

## Evaluate predictions

Each prediction in `y_pred` corresponds to an observation at the same position in `y_true`. Only the third prediction differs in this example. The mean absolute error is 1/3.

```python
import rustscore

y_true = [1, 2, 3]
y_pred = [1, 2, 4]
score = rustscore.mean_absolute_error(y_true=y_true, y_pred=y_pred)
print(score)
```

Pass lists, tuples, or NumPy arrays according to the metric. Common namespaces include `rustscore.regression`, `rustscore.classification`, and `rustscore.clustering`. See the [metric reference](reference.md) for the full list.
