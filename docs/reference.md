# Metric reference

RustScore exposes 80 definitions in Python and R.

Run `import rustscore` before using the Python examples.

- `y_true` holds observed values or ground truth labels, masks, or images.
- `y_pred` holds the corresponding predictions, scores, or estimated images.
- `x` holds feature values, with one observation per row.
- `y` holds a second matrix for pairwise comparisons. Omitting it compares the rows of `x` with one another.
- `labels` holds the cluster assignment of each row in clustering examples.

## Regression

### mean_absolute_error

Mean of |y_true − y_pred|.

`mean_absolute_error(y_true, y_pred, *, sample_weights=None, method='mean', multioutput='uniform_average')`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.mean_absolute_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::mean_absolute_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.33333333`.

### mean_squared_error

Mean of (y_true − y_pred)².

`mean_squared_error(y_true, y_pred, *, squared=True, sample_weights=None, method='mean', multioutput='uniform_average')`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.mean_squared_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::mean_squared_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.33333333`.

### root_mean_squared_error

Square root of the mean squared error.

`root_mean_squared_error(y_true, y_pred, *, sample_weights=None, method='mean', multioutput='uniform_average')`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.root_mean_squared_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::root_mean_squared_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.57735027`.

### mean_bias_deviation

Mean of y_true − y_pred. Relative mode divides by the mean absolute target.

`mean_bias_deviation(y_true, y_pred, *, sample_weights=None, method='mean', multioutput='uniform_average', relative=False)`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.mean_bias_deviation(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::mean_bias_deviation(y_true = y_true, y_pred = y_pred)
```

Expected result is `-0.33333333`.

### r_squared

1 − residual sum of squares / total sum of squares.

`r_squared(y_true, y_pred, *, sample_weights=None, adjusted=False, n_features=None, method='standard', epsilon=1e-10, multioutput='uniform_average')`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.r_squared(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::r_squared(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.5`.

### adjusted_r_squared

1 − (1 − R²)(n − 1)/(n − p − 1), where p is the number of features.

`adjusted_r_squared(y_true, y_pred, *, n_features, sample_weights=None, method='standard', epsilon=1e-10, multioutput='uniform_average')`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.adjusted_r_squared(y_true=y_true, y_pred=y_pred, n_features=1)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::adjusted_r_squared(y_true = y_true, y_pred = y_pred, n_features = 1)
```

Expected result is `0`.

### mean_absolute_percentage_error

100 × mean of |y_true − y_pred| / (|y_true| + epsilon). Near-zero targets are rejected.

`mean_absolute_percentage_error(y_true, y_pred, *, sample_weights=None, method='mean', multioutput='uniform_average', epsilon=1e-10)`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.mean_absolute_percentage_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::mean_absolute_percentage_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `11.111111`.

### symmetric_mean_absolute_percentage_error

200 × mean of |y_true − y_pred| / (|y_true| + |y_pred| + epsilon).

`symmetric_mean_absolute_percentage_error(y_true, y_pred, *, sample_weights=None, method='mean', multioutput='uniform_average', epsilon=1e-10)`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.symmetric_mean_absolute_percentage_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::symmetric_mean_absolute_percentage_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `9.5238095`.

### huber_loss

Quadratic loss inside delta and linear loss outside delta.

`huber_loss(y_true, y_pred, *, delta=1, sample_weights=None, method='mean', multioutput='uniform_average')`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.huber_loss(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::huber_loss(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.16666667`.

### relative_squared_error

Residual sum of squares relative to the specified constant baseline.

`relative_squared_error(y_true, y_pred, *, sample_weights=None, baseline='mean', epsilon=1e-10)`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.relative_squared_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::relative_squared_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.5`.

### mean_squared_log_error

Mean of (log1p(y_true) − log1p(y_pred))².

`mean_squared_log_error(y_true, y_pred, *, squared=True, sample_weights=None, method='mean', multioutput='uniform_average', epsilon=1e-15)`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.mean_squared_log_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::mean_squared_log_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.016597681`.

### root_mean_squared_log_error

Square root of the mean squared logarithmic error.

`root_mean_squared_log_error(y_true, y_pred, *, sample_weights=None, method='mean', multioutput='uniform_average', epsilon=1e-15)`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.root_mean_squared_log_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::root_mean_squared_log_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.12883199`.

### log_cosh_loss

Mean of log(cosh(y_true − y_pred)).

`log_cosh_loss(y_true, y_pred, *, sample_weights=None, method='mean', multioutput='uniform_average', approximate=False)`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.log_cosh_loss(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::log_cosh_loss(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.14459361`.

### explained_variance

1 − variance of residuals / variance of targets.

`explained_variance(y_true, y_pred, *, sample_weights=None, multioutput='uniform_average', method='standard', epsilon=1e-10)`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.explained_variance(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::explained_variance(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.66666667`.

### median_absolute_error

Median of |y_true − y_pred|.

`median_absolute_error(y_true, y_pred, *, sample_weights=None, scale=None)`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.median_absolute_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::median_absolute_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `0`.

### max_error

Largest |y_true − y_pred|.

`max_error(y_true, y_pred, *, sample_weights=None, return_index=False)`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.max_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::max_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `1`.

### mean_tweedie_deviance

Mean unit deviance for variance power p, including Gaussian, Poisson, and Gamma cases.

`mean_tweedie_deviance(y_true, y_pred, *, p=0, sample_weights=None, method='mean', multioutput='uniform_average', epsilon=1e-10, safe_log=True)`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.mean_tweedie_deviance(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::mean_tweedie_deviance(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.33333333`.

### mean_pinball_loss

Mean of tau × positive residual and (1 − tau) × negative residual magnitude.

`mean_pinball_loss(y_true, y_pred, *, tau=0.5, sample_weights=None, method='mean', multioutput='uniform_average')`

```python
y_true = [1, 2, 3]
y_pred = [1, 2, 4]
rustscore.mean_pinball_loss(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
rustscore::mean_pinball_loss(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.16666667`.

## Classification

### accuracy_score

Matches divided by the number of observations or total sample weight.

`accuracy_score(y_true, y_pred, *, normalize=True, sample_weights=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0, 1, 1, 1]
rustscore.accuracy_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0, 1, 1, 1)
rustscore::accuracy_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.75`.

### precision_score

True positives / (true positives + false positives).

`precision_score(y_true, y_pred, *, average=None, pos_label=None, zero_division=0, sample_weights=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0, 1, 1, 1]
rustscore.precision_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0, 1, 1, 1)
rustscore::precision_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.66666667`.

### recall_score

True positives / (true positives + false negatives).

`recall_score(y_true, y_pred, *, average=None, pos_label=None, zero_division=0, sample_weights=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0, 1, 1, 1]
rustscore.recall_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0, 1, 1, 1)
rustscore::recall_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `1`.

### balanced_accuracy

Unweighted average of recall over observed target classes.

`balanced_accuracy(y_true, y_pred, *, adjusted=False, sample_weights=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0, 1, 1, 1]
rustscore.balanced_accuracy(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0, 1, 1, 1)
rustscore::balanced_accuracy(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.75`.

### matthews_correlation_coefficient

Correlation derived from the confusion matrix, with global or one-vs-rest averaging.

`matthews_correlation_coefficient(y_true, y_pred, *, average='macro', sample_weights=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0, 1, 1, 1]
rustscore.matthews_correlation_coefficient(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0, 1, 1, 1)
rustscore::matthews_correlation_coefficient(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.57735027`.

### cohens_kappa

Observed agreement corrected for chance agreement.

`cohens_kappa(y_true, y_pred, *, weights='unweighted', sample_weights=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0, 1, 1, 1]
rustscore.cohens_kappa(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0, 1, 1, 1)
rustscore::cohens_kappa(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.5`.

### f1_score

Harmonic mean of precision and recall.

`f1_score(y_true, y_pred, *, average=None, pos_label=None, zero_division=0, sample_weights=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0, 1, 1, 1]
rustscore.f1_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0, 1, 1, 1)
rustscore::f1_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.8`.

### confusion_matrix

Counts by true class (rows) and predicted class (columns).

`confusion_matrix(y_true, y_pred)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0, 1, 1, 1]
rustscore.confusion_matrix(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0, 1, 1, 1)
rustscore::confusion_matrix(y_true = y_true, y_pred = y_pred)
```

Expected result is `[[1, 1], [0, 2]]`.

### fbeta_score

(1 + β²) × precision × recall / (β² × precision + recall).

`fbeta_score(y_true, y_pred, *, beta, average=None, pos_label=None, zero_division=0, sample_weights=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0, 1, 1, 1]
rustscore.fbeta_score(y_true=y_true, y_pred=y_pred, beta=1)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0, 1, 1, 1)
rustscore::fbeta_score(y_true = y_true, y_pred = y_pred, beta = 1)
```

Expected result is `0.8`.

### jaccard_score

True positives / (true positives + false positives + false negatives).

`jaccard_score(y_true, y_pred, *, average=None, pos_label=None, zero_division=0, sample_weights=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0, 1, 1, 1]
rustscore.jaccard_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0, 1, 1, 1)
rustscore::jaccard_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.66666667`.

### hamming_loss

Fraction of incorrect labels.

`hamming_loss(y_true, y_pred)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0, 1, 1, 1]
rustscore.hamming_loss(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0, 1, 1, 1)
rustscore::hamming_loss(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.25`.

### log_loss

Negative mean log probability assigned to the observed class.

`log_loss(y_true, y_pred, *, labels=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [[0.7, 0.3], [0.4, 0.6], [0.2, 0.8], [0.3, 0.7]]
rustscore.log_loss(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- matrix(c(0.7, 0.3, 0.4, 0.6, 0.2, 0.8, 0.3, 0.7), nrow = 4, byrow = TRUE)
rustscore::log_loss(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.46319604`.

### top_k_accuracy

Fraction of true classes among the k highest scores.

`top_k_accuracy(y_true, y_pred, *, labels=None, k=2)`

```python
y_true = [0, 0, 1, 1]
y_pred = [[0.7, 0.3], [0.4, 0.6], [0.2, 0.8], [0.3, 0.7]]
rustscore.top_k_accuracy(y_true=y_true, y_pred=y_pred, k=1)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- matrix(c(0.7, 0.3, 0.4, 0.6, 0.2, 0.8, 0.3, 0.7), nrow = 4, byrow = TRUE)
rustscore::top_k_accuracy(y_true = y_true, y_pred = y_pred, k = 1)
```

Expected result is `0.75`.

### brier_score_loss

Mean squared error between class indicators and probabilities. Binary form is halved under auto scaling.

`brier_score_loss(y_true, y_pred, *, pos_label=None, sample_weights=None, labels=None, scale_by_half='auto')`

```python
y_true = [0, 1, 0, 1]
y_pred = [0.5, 0.5, 0.1, 0.9]
rustscore.brier_score_loss(y_true=y_true, y_pred=y_pred, sample_weights=[2, 1, 3, 4])
```

```r
y_true <- c(0, 1, 0, 1)
y_pred <- c(0.5, 0.5, 0.1, 0.9)
rustscore::brier_score_loss(y_true = y_true, y_pred = y_pred, sample_weights = c(2, 1, 3, 4))
```

Expected result is `0.082`.

### roc_auc_score

Trapezoidal area under the ROC curve. Tied positive-negative pairs contribute half credit.

`roc_auc_score(y_true, y_pred, *, pos_label=None, sample_weights=None, labels=None, average='macro')`

```python
y_true = [0, 1, 0, 1]
y_pred = [0.5, 0.5, 0.1, 0.9]
rustscore.roc_auc_score(y_true=y_true, y_pred=y_pred, sample_weights=[2, 1, 3, 4])
```

```r
y_true <- c(0, 1, 0, 1)
y_pred <- c(0.5, 0.5, 0.1, 0.9)
rustscore::roc_auc_score(y_true = y_true, y_pred = y_pred, sample_weights = c(2, 1, 3, 4))
```

Expected result is `0.96`.

### average_precision_score

Sum of each precision value multiplied by the increase in recall at that threshold.

`average_precision_score(y_true, y_pred, *, pos_label=None, sample_weights=None, labels=None, average='macro')`

```python
y_true = [0, 1, 0, 1]
y_pred = [0.5, 0.5, 0.1, 0.9]
rustscore.average_precision_score(y_true=y_true, y_pred=y_pred, sample_weights=[2, 1, 3, 4])
```

```r
y_true <- c(0, 1, 0, 1)
y_pred <- c(0.5, 0.5, 0.1, 0.9)
rustscore::average_precision_score(y_true = y_true, y_pred = y_pred, sample_weights = c(2, 1, 3, 4))
```

Expected result is `0.94285714`.

### roc_curve

Returns false positive rate, true positive rate, and descending thresholds in that order.

`roc_curve(y_true, y_pred, *, pos_label=None, sample_weights=None)`

```python
y_true = [0, 1, 0, 1]
y_pred = [0.5, 0.5, 0.1, 0.9]
rustscore.roc_curve(y_true=y_true, y_pred=y_pred, sample_weights=[2, 1, 3, 4])
```

```r
y_true <- c(0, 1, 0, 1)
y_pred <- c(0.5, 0.5, 0.1, 0.9)
rustscore::roc_curve(y_true = y_true, y_pred = y_pred, sample_weights = c(2, 1, 3, 4))
```

Expected result is `[[0, 0, 0.4, 1], [0, 0.8, 1, 1], [Infinity, 0.9, 0.5, 0.1]]`.

### precision_recall_curve

Returns precision, recall, and ascending thresholds. The last precision and recall values have no threshold.

`precision_recall_curve(y_true, y_pred, *, pos_label=None, sample_weights=None)`

```python
y_true = [0, 1, 0, 1]
y_pred = [0.5, 0.5, 0.1, 0.9]
rustscore.precision_recall_curve(y_true=y_true, y_pred=y_pred, sample_weights=[2, 1, 3, 4])
```

```r
y_true <- c(0, 1, 0, 1)
y_pred <- c(0.5, 0.5, 0.1, 0.9)
rustscore::precision_recall_curve(y_true = y_true, y_pred = y_pred, sample_weights = c(2, 1, 3, 4))
```

Expected result is `[[0.5, 0.71428571, 1, 1], [1, 1, 0.8, 0], [0.1, 0.5, 0.9]]`.

### expected_calibration_error

Weighted average of the absolute gap between observed accuracy and mean confidence in equal-width bins.

`expected_calibration_error(y_true, y_pred, *, labels=None, n_bins=10, sample_weights=None)`

```python
y_true = [0, 1]
y_pred = [[0.8, 0.2], [0.4, 0.6]]
rustscore.expected_calibration_error(y_true=y_true, y_pred=y_pred, n_bins=2)
```

```r
y_true <- c(0, 1)
y_pred <- matrix(c(0.8, 0.2, 0.4, 0.6), nrow = 2, byrow = TRUE)
rustscore::expected_calibration_error(y_true = y_true, y_pred = y_pred, n_bins = 2)
```

Expected result is `0.3`.

### coverage_error

Average number of top-ranked labels needed to include all relevant labels.

`coverage_error(y_true, y_pred, *, sample_weights=None)`

```python
y_true = [[1, 0, 1], [0, 1, 0], [0, 0, 0], [1, 1, 1]]
y_pred = [[0.4, 0.4, 0.9], [0.5, 0.2, 0.7], [1, 0, 0], [1, 0, 0]]
rustscore.coverage_error(y_true=y_true, y_pred=y_pred, sample_weights=[2, 1, 3, 4])
```

```r
y_true <- matrix(c(1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(0.4, 0.4, 0.9, 0.5, 0.2, 0.7, 1, 0, 0, 1, 0, 0), nrow = 4, byrow = TRUE)
rustscore::coverage_error(y_true = y_true, y_pred = y_pred, sample_weights = c(2, 1, 3, 4))
```

Expected result is `2.1`.

### label_ranking_average_precision_score

Mean fraction of relevant labels at or above the score of each relevant label.

`label_ranking_average_precision_score(y_true, y_pred, *, sample_weights=None)`

```python
y_true = [[1, 0, 1], [0, 1, 0], [0, 0, 0], [1, 1, 1]]
y_pred = [[0.4, 0.4, 0.9], [0.5, 0.2, 0.7], [1, 0, 0], [1, 0, 0]]
rustscore.label_ranking_average_precision_score(y_true=y_true, y_pred=y_pred, sample_weights=[2, 1, 3, 4])
```

```r
y_true <- matrix(c(1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(0.4, 0.4, 0.9, 0.5, 0.2, 0.7, 1, 0, 0, 1, 0, 0), nrow = 4, byrow = TRUE)
rustscore::label_ranking_average_precision_score(y_true = y_true, y_pred = y_pred, sample_weights = c(2, 1, 3, 4))
```

Expected result is `0.9`.

### label_ranking_loss

Mean fraction of relevant-irrelevant label pairs ranked in the wrong order or tied.

`label_ranking_loss(y_true, y_pred, *, sample_weights=None)`

```python
y_true = [[1, 0, 1], [0, 1, 0], [0, 0, 0], [1, 1, 1]]
y_pred = [[0.4, 0.4, 0.9], [0.5, 0.2, 0.7], [1, 0, 0], [1, 0, 0]]
rustscore.label_ranking_loss(y_true=y_true, y_pred=y_pred, sample_weights=[2, 1, 3, 4])
```

```r
y_true <- matrix(c(1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(0.4, 0.4, 0.9, 0.5, 0.2, 0.7, 1, 0, 0, 1, 0, 0), nrow = 4, byrow = TRUE)
rustscore::label_ranking_loss(y_true = y_true, y_pred = y_pred, sample_weights = c(2, 1, 3, 4))
```

Expected result is `0.2`.

## Clustering

### adjusted_rand_index

Pairwise agreement adjusted for chance.

`adjusted_rand_index(y_true, y_pred)`

Aliases include `adjusted_rand_score`.

```python
y_true = [0, 0, 1, 1]
y_pred = [4, 4, 7, 7]
rustscore.adjusted_rand_index(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(4, 4, 7, 7)
rustscore::adjusted_rand_index(y_true = y_true, y_pred = y_pred)
```

Expected result is `1`.

### normalized_mutual_info_score

Mutual information divided by an average of partition entropies.

`normalized_mutual_info_score(y_true, y_pred, *, average_method='geometric')`

```python
y_true = [0, 0, 1, 1]
y_pred = [4, 4, 7, 7]
rustscore.normalized_mutual_info_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(4, 4, 7, 7)
rustscore::normalized_mutual_info_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `1`.

### homogeneity_score

1 − conditional class entropy / class entropy.

`homogeneity_score(y_true, y_pred)`

```python
y_true = [0, 0, 1, 1]
y_pred = [4, 4, 7, 7]
rustscore.homogeneity_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(4, 4, 7, 7)
rustscore::homogeneity_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `1`.

### completeness_score

1 − conditional cluster entropy / cluster entropy.

`completeness_score(y_true, y_pred)`

```python
y_true = [0, 0, 1, 1]
y_pred = [4, 4, 7, 7]
rustscore.completeness_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(4, 4, 7, 7)
rustscore::completeness_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `1`.

### mutual_information

Sum of p(i,j) × log(p(i,j)/(p(i) × p(j))).

`mutual_information(y_true, y_pred)`

Aliases include `mutual_info_score`.

```python
y_true = [0, 0, 1, 1]
y_pred = [4, 4, 7, 7]
rustscore.mutual_information(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(4, 4, 7, 7)
rustscore::mutual_information(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.69314718`.

### v_measure_score

Weighted harmonic mean of homogeneity and completeness.

`v_measure_score(y_true, y_pred, *, beta=1)`

```python
y_true = [0, 0, 1, 1]
y_pred = [4, 4, 7, 7]
rustscore.v_measure_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(4, 4, 7, 7)
rustscore::v_measure_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `1`.

### rand_score

Fraction of pairs with the same co-membership decision in both partitions.

`rand_score(y_true, y_pred)`

```python
y_true = [0, 0, 1, 1]
y_pred = [4, 4, 7, 7]
rustscore.rand_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(4, 4, 7, 7)
rustscore::rand_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `1`.

### adjusted_mutual_info_score

Mutual information adjusted for chance and normalized.

`adjusted_mutual_info_score(y_true, y_pred, *, average_method='arithmetic')`

```python
y_true = [0, 0, 1, 1]
y_pred = [4, 4, 7, 7]
rustscore.adjusted_mutual_info_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(4, 4, 7, 7)
rustscore::adjusted_mutual_info_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `1`.

### fowlkes_mallows_score

Geometric mean of pairwise precision and pairwise recall.

`fowlkes_mallows_score(y_true, y_pred)`

```python
y_true = [0, 0, 1, 1]
y_pred = [4, 4, 7, 7]
rustscore.fowlkes_mallows_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(4, 4, 7, 7)
rustscore::fowlkes_mallows_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `1`.

### contingency_matrix

Counts of samples in each pair of true and predicted clusters.

`contingency_matrix(y_true, y_pred)`

```python
y_true = [0, 0, 1, 1]
y_pred = [4, 4, 7, 7]
rustscore.contingency_matrix(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(4, 4, 7, 7)
rustscore::contingency_matrix(y_true = y_true, y_pred = y_pred)
```

Expected result is `[[2, 0], [0, 2]]`.

### silhouette_score

Mean of (b − a)/max(a,b), using mean within-cluster distance a and nearest-cluster distance b.

`silhouette_score(x, labels, *, metric='euclidean')`

```python
x = [[0], [2], [10], [12]]
labels = [0, 0, 1, 1]
rustscore.silhouette_score(x=x, labels=labels)
```

```r
x <- matrix(c(0, 2, 10, 12), nrow = 4, byrow = TRUE)
labels <- c(0, 0, 1, 1)
rustscore::silhouette_score(x = x, labels = labels)
```

Expected result is `0.7979798`.

### calinski_harabasz_index

Ratio of between-cluster to within-cluster dispersions, adjusted by degrees of freedom.

`calinski_harabasz_index(x, labels)`

Aliases include `calinski_harabasz_score`.

```python
x = [[0], [2], [10], [12]]
labels = [0, 0, 1, 1]
rustscore.calinski_harabasz_index(x=x, labels=labels)
```

```r
x <- matrix(c(0, 2, 10, 12), nrow = 4, byrow = TRUE)
labels <- c(0, 0, 1, 1)
rustscore::calinski_harabasz_index(x = x, labels = labels)
```

Expected result is `50`.

### davies_bouldin_index

Mean over clusters of the largest scatter-to-separation ratio to another cluster.

`davies_bouldin_index(x, labels, *, metric='euclidean')`

Aliases include `davies_bouldin_score`.

```python
x = [[0], [2], [10], [12]]
labels = [0, 0, 1, 1]
rustscore.davies_bouldin_index(x=x, labels=labels)
```

```r
x <- matrix(c(0, 2, 10, 12), nrow = 4, byrow = TRUE)
labels <- c(0, 0, 1, 1)
rustscore::davies_bouldin_index(x = x, labels = labels)
```

Expected result is `0.2`.

### silhouette_samples

For each sample, (b − a)/max(a,b), where a is within-cluster distance and b the nearest-cluster distance.

`silhouette_samples(x, labels, *, metric='euclidean')`

```python
x = [[0], [2], [10], [12]]
labels = [0, 0, 1, 1]
rustscore.silhouette_samples(x=x, labels=labels)
```

```r
x <- matrix(c(0, 2, 10, 12), nrow = 4, byrow = TRUE)
labels <- c(0, 0, 1, 1)
rustscore::silhouette_samples(x = x, labels = labels)
```

Expected result is `[0.81818182, 0.77777778, 0.77777778, 0.81818182]`.

### pair_confusion_matrix

Counts ordered pairs by true and predicted co-membership. The layout is [[TN, FP], [FN, TP]].

`pair_confusion_matrix(y_true, y_pred)`

```python
y_true = [0, 0, 1, 1]
y_pred = [4, 4, 7, 7]
rustscore.pair_confusion_matrix(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(4, 4, 7, 7)
rustscore::pair_confusion_matrix(y_true = y_true, y_pred = y_pred)
```

Expected result is `[[8, 0], [0, 4]]`.

## Segmentation

### dice_score

(2TP + smooth) / (2TP + FP + FN + smooth).

`dice_score(y_true, y_pred, *, label=1, is_probabilistic=False, threshold=0.5, smooth=1e-06, is_binary=False, is_multiclass=False, n_classes=None, ignore_background=False, average='macro')`

```python
y_true = [[1, 1], [0, 0]]
y_pred = [[1, 0], [1, 0]]
rustscore.dice_score(y_true=y_true, y_pred=y_pred, smooth=0)
```

```r
y_true <- matrix(c(1, 1, 0, 0), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(1, 0, 1, 0), nrow = 2, byrow = TRUE)
rustscore::dice_score(y_true = y_true, y_pred = y_pred, smooth = 0)
```

Expected result is `0.5`.

### iou_score

(TP + smooth) / (TP + FP + FN + smooth).

`iou_score(y_true, y_pred, *, label=1, is_probabilistic=False, threshold=0.5, smooth=1e-06, is_binary=False, is_multiclass=False, n_classes=None, ignore_background=False, average='macro')`

```python
y_true = [[1, 1], [0, 0]]
y_pred = [[1, 0], [1, 0]]
rustscore.iou_score(y_true=y_true, y_pred=y_pred, smooth=0)
```

```r
y_true <- matrix(c(1, 1, 0, 0), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(1, 0, 1, 0), nrow = 2, byrow = TRUE)
rustscore::iou_score(y_true = y_true, y_pred = y_pred, smooth = 0)
```

Expected result is `0.33333333`.

### sensitivity

(TP + smooth) / (TP + FN + smooth).

`sensitivity(y_true, y_pred, *, label=1, is_probabilistic=False, threshold=0.5, smooth=1e-06)`

```python
y_true = [[1, 1], [0, 0]]
y_pred = [[1, 0], [1, 0]]
rustscore.sensitivity(y_true=y_true, y_pred=y_pred, smooth=0)
```

```r
y_true <- matrix(c(1, 1, 0, 0), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(1, 0, 1, 0), nrow = 2, byrow = TRUE)
rustscore::sensitivity(y_true = y_true, y_pred = y_pred, smooth = 0)
```

Expected result is `0.5`.

### specificity

(TN + smooth) / (TN + FP + smooth).

`specificity(y_true, y_pred, *, label=1, is_probabilistic=False, threshold=0.5, smooth=1e-06)`

```python
y_true = [[1, 1], [0, 0]]
y_pred = [[1, 0], [1, 0]]
rustscore.specificity(y_true=y_true, y_pred=y_pred, smooth=0)
```

```r
y_true <- matrix(c(1, 1, 0, 0), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(1, 0, 1, 0), nrow = 2, byrow = TRUE)
rustscore::specificity(y_true = y_true, y_pred = y_pred, smooth = 0)
```

Expected result is `0.5`.

### segmentation_precision

(TP + smooth) / (TP + FP + smooth).

`segmentation_precision(y_true, y_pred, *, label=1, is_probabilistic=False, threshold=0.5, smooth=1e-06)`

```python
y_true = [[1, 1], [0, 0]]
y_pred = [[1, 0], [1, 0]]
rustscore.segmentation_precision(y_true=y_true, y_pred=y_pred, smooth=0)
```

```r
y_true <- matrix(c(1, 1, 0, 0), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(1, 0, 1, 0), nrow = 2, byrow = TRUE)
rustscore::segmentation_precision(y_true = y_true, y_pred = y_pred, smooth = 0)
```

Expected result is `0.5`.

### hausdorff_distance

Maximum of directed nearest-neighbor distances. A supplied percentile selects the directed percentile variant.

`hausdorff_distance(y_true, y_pred, *, label=1, is_probabilistic=False, threshold=0.5, spacing=None, percentile=None)`

```python
y_true = [[1, 1], [0, 0]]
y_pred = [[1, 0], [1, 0]]
rustscore.hausdorff_distance(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- matrix(c(1, 1, 0, 0), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(1, 0, 1, 0), nrow = 2, byrow = TRUE)
rustscore::hausdorff_distance(y_true = y_true, y_pred = y_pred)
```

Expected result is `1`.

### average_symmetric_surface_distance

Mean nearest-surface distance over both directed boundary sets.

`average_symmetric_surface_distance(y_true, y_pred, *, label=1, is_probabilistic=False, threshold=0.5, spacing=None)`

Aliases include `assd`.

```python
y_true = [[1, 1], [0, 0]]
y_pred = [[1, 0], [1, 0]]
rustscore.average_symmetric_surface_distance(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- matrix(c(1, 1, 0, 0), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(1, 0, 1, 0), nrow = 2, byrow = TRUE)
rustscore::average_symmetric_surface_distance(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.5`.

## Image comparison

### psnr

10 × log10(data_range² / MSE).

`psnr(y_true, y_pred, *, data_range=1)`

```python
y_true = [[0, 1], [1, 0]]
y_pred = [[0, 1], [1, 1]]
rustscore.psnr(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- matrix(c(0, 1, 1, 0), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(0, 1, 1, 1), nrow = 2, byrow = TRUE)
rustscore::psnr(y_true = y_true, y_pred = y_pred)
```

Expected result is `6.0205999`.

### ssim

Mean local Gaussian-weighted similarity based on the means, variances, and covariance of paired image patches.

`ssim(y_true, y_pred, *, data_range=255, window_size=11, channel_axis=None, multichannel=False, dynamic_range=None)`

```python
y_true = [[0, 1], [1, 0]]
y_pred = [[0, 1], [1, 0]]
rustscore.ssim(y_true=y_true, y_pred=y_pred, data_range=1, window_size=3)
```

```r
y_true <- matrix(c(0, 1, 1, 0), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(0, 1, 1, 0), nrow = 2, byrow = TRUE)
rustscore::ssim(y_true = y_true, y_pred = y_pred, data_range = 1, window_size = 3)
```

Expected result is `1`.

## Pairwise distances and kernels

### euclidean_distances

Square root of the sum of squared coordinate differences. Set squared to return the sum.

`euclidean_distances(x, y=None, *, squared=False)`

```python
x = [[1, 0], [0, 1]]
y = [[1, 0], [0, 2]]
rustscore.euclidean_distances(x=x, y=y)
```

```r
x <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 0, 0, 2), nrow = 2, byrow = TRUE)
rustscore::euclidean_distances(x = x, y = y)
```

Expected result is `[[0, 2.236068], [1.4142136, 1]]`.

### nan_euclidean_distances

Scale the squared distance on shared coordinates by total features divided by shared features.

`nan_euclidean_distances(x, y=None, *, squared=False, missing_values=None)`

```python
x = [[0, -99], [3, 4]]
y = [[0, 2], [3, 4]]
rustscore.nan_euclidean_distances(x=x, y=y, missing_values=-99)
```

```r
x <- matrix(c(0, -99, 3, 4), nrow = 2, byrow = TRUE)
y <- matrix(c(0, 2, 3, 4), nrow = 2, byrow = TRUE)
rustscore::nan_euclidean_distances(x = x, y = y, missing_values = -99)
```

Expected result is `[[0, 4.2426407], [3.6055513, 0]]`.

### haversine_distances

Haversine great-circle distance in radians. Each row is latitude and longitude in radians.

`haversine_distances(x, y=None)`

```python
x = [[0, 0], [0, 1.5707963267948966]]
y = None
rustscore.haversine_distances(x=x, y=y)
```

```r
x <- matrix(c(0, 0, 0, 1.5707963267948966), nrow = 2, byrow = TRUE)
y <- NULL
rustscore::haversine_distances(x = x, y = y)
```

Expected result is `[[0, 1.5707963], [1.5707963, 0]]`.

### manhattan_distances

Sum of absolute coordinate differences.

`manhattan_distances(x, y=None)`

```python
x = [[1, 0], [0, 1]]
y = [[1, 0], [0, 2]]
rustscore.manhattan_distances(x=x, y=y)
```

```r
x <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 0, 0, 2), nrow = 2, byrow = TRUE)
rustscore::manhattan_distances(x = x, y = y)
```

Expected result is `[[0, 3], [2, 1]]`.

### cosine_similarity

Dot product divided by the product of the two row norms.

`cosine_similarity(x, y=None, *, dense_output=True)`

```python
x = [[1, 0], [0, 1]]
y = None
rustscore.cosine_similarity(x=x, y=y)
```

```r
x <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
y <- NULL
rustscore::cosine_similarity(x = x, y = y)
```

Expected result is `[[1, 0], [0, 1]]`.

### cosine_distances

One minus cosine similarity.

`cosine_distances(x, y=None)`

```python
x = [[1, 0], [0, 1]]
y = [[1, 0], [0, 2]]
rustscore.cosine_distances(x=x, y=y)
```

```r
x <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 0, 0, 2), nrow = 2, byrow = TRUE)
rustscore::cosine_distances(x = x, y = y)
```

Expected result is `[[0, 1], [1, 0]]`.

### linear_kernel

Dot product for every pair of rows.

`linear_kernel(x, y=None, *, dense_output=True)`

```python
x = [[1, 0], [0, 1]]
y = [[1, 0], [0, 2]]
rustscore.linear_kernel(x=x, y=y)
```

```r
x <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 0, 0, 2), nrow = 2, byrow = TRUE)
rustscore::linear_kernel(x = x, y = y)
```

Expected result is `[[1, 0], [0, 2]]`.

### polynomial_kernel

(gamma × dot product + coef0) raised to degree. Gamma defaults to one divided by feature count.

`polynomial_kernel(x, y=None, *, degree=3, gamma=None, coef0=1)`

Aliases include `poly_kernel`.

```python
x = [[1, 0], [0, 1]]
y = [[1, 0], [0, 2]]
rustscore.polynomial_kernel(x=x, y=y)
```

```r
x <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 0, 0, 2), nrow = 2, byrow = TRUE)
rustscore::polynomial_kernel(x = x, y = y)
```

Expected result is `[[3.375, 1], [1, 8]]`.

### sigmoid_kernel

Hyperbolic tangent of gamma × dot product + coef0.

`sigmoid_kernel(x, y=None, *, gamma=None, coef0=1)`

```python
x = [[1, 0], [0, 1]]
y = [[1, 0], [0, 2]]
rustscore.sigmoid_kernel(x=x, y=y)
```

```r
x <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 0, 0, 2), nrow = 2, byrow = TRUE)
rustscore::sigmoid_kernel(x = x, y = y)
```

Expected result is `[[0.90514825, 0.76159416], [0.76159416, 0.96402758]]`.

### rbf_kernel

Exponential of negative gamma times squared Euclidean distance.

`rbf_kernel(x, y=None, *, gamma=None)`

```python
x = [[1, 0], [0, 1]]
y = [[1, 0], [0, 2]]
rustscore.rbf_kernel(x=x, y=y)
```

```r
x <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 0, 0, 2), nrow = 2, byrow = TRUE)
rustscore::rbf_kernel(x = x, y = y)
```

Expected result is `[[1, 0.082084999], [0.36787944, 0.60653066]]`.

### laplacian_kernel

Exponential of negative gamma times Manhattan distance.

`laplacian_kernel(x, y=None, *, gamma=None)`

```python
x = [[1, 0], [0, 1]]
y = [[1, 0], [0, 2]]
rustscore.laplacian_kernel(x=x, y=y)
```

```r
x <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 0, 0, 2), nrow = 2, byrow = TRUE)
rustscore::laplacian_kernel(x = x, y = y)
```

Expected result is `[[1, 0.22313016], [0.36787944, 0.60653066]]`.

### additive_chi2_kernel

Negative sum of squared coordinate differences divided by coordinate sums for nonnegative features.

`additive_chi2_kernel(x, y=None)`

```python
x = [[1, 0], [0, 1]]
y = [[1, 0], [0, 2]]
rustscore.additive_chi2_kernel(x=x, y=y)
```

```r
x <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 0, 0, 2), nrow = 2, byrow = TRUE)
rustscore::additive_chi2_kernel(x = x, y = y)
```

Expected result is `[[0, -3], [-2, -0.33333333]]`.

### chi2_kernel

Exponential of gamma times the additive chi-square kernel.

`chi2_kernel(x, y=None, *, gamma=1)`

```python
x = [[1, 0], [0, 1]]
y = [[1, 0], [0, 2]]
rustscore.chi2_kernel(x=x, y=y)
```

```r
x <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 0, 0, 2), nrow = 2, byrow = TRUE)
rustscore::chi2_kernel(x = x, y = y)
```

Expected result is `[[1, 0.049787068], [0.13533528, 0.71653131]]`.

### paired_euclidean_distances

One Euclidean distance per row pair, with rows matched by position.

`paired_euclidean_distances(x, y)`

```python
x = [[1, 0], [0, 1]]
y = [[1, 0], [0, 2]]
rustscore.paired_euclidean_distances(x=x, y=y)
```

```r
x <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 0, 0, 2), nrow = 2, byrow = TRUE)
rustscore::paired_euclidean_distances(x = x, y = y)
```

Expected result is `[0, 1]`.

### paired_manhattan_distances

One sum of absolute differences per matching row pair.

`paired_manhattan_distances(x, y)`

```python
x = [[1, 0], [0, 1]]
y = [[1, 0], [0, 2]]
rustscore.paired_manhattan_distances(x=x, y=y)
```

```r
x <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 0, 0, 2), nrow = 2, byrow = TRUE)
rustscore::paired_manhattan_distances(x = x, y = y)
```

Expected result is `[0, 1]`.

### paired_cosine_distances

Half the squared Euclidean distance between pairs of normalized rows.

`paired_cosine_distances(x, y)`

```python
x = [[1, 0], [0, 1]]
y = [[1, 0], [0, 2]]
rustscore.paired_cosine_distances(x=x, y=y)
```

```r
x <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 0, 0, 2), nrow = 2, byrow = TRUE)
rustscore::paired_cosine_distances(x = x, y = y)
```

Expected result is `[0, 0]`.
