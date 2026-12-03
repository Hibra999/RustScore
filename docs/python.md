# Python binding

Use CPython 3.11 or later. Wheels are built for Linux x64, Windows x64, and macOS Intel and ARM.

Install from [PyPI](https://pypi.org/project/RustScore/) when the project is listed there:

    python -m pip install RustScore

If it is not listed or you need an offline install, download a wheel from the [latest GitHub release](https://github.com/Hibra999/RustScore/releases/latest). On Windows x64, run this command in the directory containing the wheel. The reinstall flag replaces a previous install with the same version. [Original consolidated wheels](https://github.com/Hibra999/RustScore/releases/tag/v0.0.0-baseline.1)

    python -m pip install --force-reinstall rustscore-0.0.0-cp311-abi3-win_amd64.whl

## Import metrics by module

Import the module for the task you are evaluating. Both class predictions are correct in this example.

```python
from rustscore import classification as rs

rs.accuracy_score(y_true=[1, 0], y_pred=[1, 0])  # 1.0
```

To bring one function into scope, import it directly:

```python
from rustscore.classification import accuracy_score

accuracy_score(y_true=[1, 0], y_pred=[1, 0])  # 1.0
```

You can still call `rustscore.accuracy_score` after `import rustscore`.

For regression, import the function from `rustscore.regression`. Each value in `y_pred` corresponds to the observation at the same position in `y_true`.

```python
from rustscore.regression import mean_absolute_error

y_true = [1, 2, 3]
y_pred = [1, 2, 4]
print(mean_absolute_error(y_true=y_true, y_pred=y_pred))  # 0.3333333333333333
```

Pass lists, tuples, or NumPy arrays according to the metric. The reference lists signatures, accepted inputs, and examples. [Metric reference](reference.md)

## Available modules

- Tabular evaluation: [`regression`](reference/regression.md), [`classification`](reference/classification.md), [`clustering`](reference/clustering.md), [`forecasting`](reference/forecasting.md), [`survival`](reference/survival.md), [`fairness`](reference/fairness.md), and [`nominal`](reference/nominal.md).
- Ranking and similarity: [`ranking`](reference/ranking.md), [`retrieval`](reference/retrieval.md), [`pairwise`](reference/pairwise.md), and [`comparison`](reference/comparison.md).
- Vision: [`image`](reference/image.md), [`detection`](reference/detection.md), [`segmentation`](reference/segmentation.md), [`shape`](reference/shape.md), and [`video`](reference/video.md).
- Other model outputs and evaluation tasks: [`text`](reference/text.md), [`audio`](reference/audio.md), [`generation`](reference/generation.md), [`multimodal`](reference/multimodal.md), [`reinforcement_learning`](reference/reinforcement_learning.md), and [`benchmark`](reference/benchmark.md).
