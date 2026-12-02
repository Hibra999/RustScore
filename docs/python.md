# Python binding

Use CPython 3.11 or later. Wheels are built for Linux x64, Windows x64, and macOS Intel and ARM.

Download the wheel for your platform from the consolidated release. On Windows x64, run the command below in the directory containing that wheel. The reinstall flag also replaces a local installation of the original `0.0.0` package. [Python wheels for 0.0.0](https://github.com/Hibra999/RustScore/releases/tag/v0.0.0-baseline.1)

    python -m pip install --force-reinstall rustscore-0.0.0-cp311-abi3-win_amd64.whl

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
