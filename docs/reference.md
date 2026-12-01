# Metric reference

RustScore exposes 53 definitions in Python and R.

## Regression

### mean_absolute_error

Mean of |y_true − y_pred|.

`mean_absolute_error(y_true, y_pred, *, sample_weights=None, method='mean', multioutput='uniform_average')`

```python
rustscore.mean_absolute_error([1, 2, 3], [1, 2, 4])
```

```r
rustscore::mean_absolute_error(list(1, 2, 3), list(1, 2, 4))
```

### mean_squared_error

Mean of (y_true − y_pred)².

`mean_squared_error(y_true, y_pred, *, squared=True, sample_weights=None, method='mean', multioutput='uniform_average')`

```python
rustscore.mean_squared_error([1, 2, 3], [1, 2, 4])
```

```r
rustscore::mean_squared_error(list(1, 2, 3), list(1, 2, 4))
```

### root_mean_squared_error

Square root of the mean squared error.

`root_mean_squared_error(y_true, y_pred, *, sample_weights=None, method='mean', multioutput='uniform_average')`

```python
rustscore.root_mean_squared_error([1, 2, 3], [1, 2, 4])
```

```r
rustscore::root_mean_squared_error(list(1, 2, 3), list(1, 2, 4))
```

### mean_bias_deviation

Mean of y_true − y_pred. Relative mode divides by the mean absolute target.

`mean_bias_deviation(y_true, y_pred, *, sample_weights=None, method='mean', multioutput='uniform_average', relative=False)`

```python
rustscore.mean_bias_deviation([1, 2, 3], [1, 2, 4])
```

```r
rustscore::mean_bias_deviation(list(1, 2, 3), list(1, 2, 4))
```

### r_squared

1 − residual sum of squares / total sum of squares.

`r_squared(y_true, y_pred, *, sample_weights=None, adjusted=False, n_features=None, method='standard', epsilon=1e-10, multioutput='uniform_average')`

```python
rustscore.r_squared([1, 2, 3], [1, 2, 4])
```

```r
rustscore::r_squared(list(1, 2, 3), list(1, 2, 4))
```

### adjusted_r_squared

1 − (1 − R²)(n − 1)/(n − p − 1), where p is the number of features.

`adjusted_r_squared(y_true, y_pred, *, n_features, sample_weights=None, method='standard', epsilon=1e-10, multioutput='uniform_average')`

```python
rustscore.adjusted_r_squared([1, 2, 3], [1, 2, 4], n_features=1)
```

```r
rustscore::adjusted_r_squared(list(1, 2, 3), list(1, 2, 4), n_features=1)
```

### mean_absolute_percentage_error

100 × mean of |y_true − y_pred| / (|y_true| + epsilon). Near-zero targets are rejected.

`mean_absolute_percentage_error(y_true, y_pred, *, sample_weights=None, method='mean', multioutput='uniform_average', epsilon=1e-10)`

```python
rustscore.mean_absolute_percentage_error([1, 2, 3], [1, 2, 4])
```

```r
rustscore::mean_absolute_percentage_error(list(1, 2, 3), list(1, 2, 4))
```

### symmetric_mean_absolute_percentage_error

200 × mean of |y_true − y_pred| / (|y_true| + |y_pred| + epsilon).

`symmetric_mean_absolute_percentage_error(y_true, y_pred, *, sample_weights=None, method='mean', multioutput='uniform_average', epsilon=1e-10)`

```python
rustscore.symmetric_mean_absolute_percentage_error([1, 2, 3], [1, 2, 4])
```

```r
rustscore::symmetric_mean_absolute_percentage_error(list(1, 2, 3), list(1, 2, 4))
```

### huber_loss

Quadratic loss inside delta and linear loss outside delta.

`huber_loss(y_true, y_pred, *, delta=1, sample_weights=None, method='mean', multioutput='uniform_average')`

```python
rustscore.huber_loss([1, 2, 3], [1, 2, 4])
```

```r
rustscore::huber_loss(list(1, 2, 3), list(1, 2, 4))
```

### relative_squared_error

Residual sum of squares relative to the specified constant baseline.

`relative_squared_error(y_true, y_pred, *, sample_weights=None, baseline='mean', epsilon=1e-10)`

```python
rustscore.relative_squared_error([1, 2, 3], [1, 2, 4])
```

```r
rustscore::relative_squared_error(list(1, 2, 3), list(1, 2, 4))
```

### mean_squared_log_error

Mean of (log1p(y_true) − log1p(y_pred))².

`mean_squared_log_error(y_true, y_pred, *, squared=True, sample_weights=None, method='mean', multioutput='uniform_average', epsilon=1e-15)`

```python
rustscore.mean_squared_log_error([1, 2, 3], [1, 2, 4])
```

```r
rustscore::mean_squared_log_error(list(1, 2, 3), list(1, 2, 4))
```

### root_mean_squared_log_error

Square root of the mean squared logarithmic error.

`root_mean_squared_log_error(y_true, y_pred, *, sample_weights=None, method='mean', multioutput='uniform_average', epsilon=1e-15)`

```python
rustscore.root_mean_squared_log_error([1, 2, 3], [1, 2, 4])
```

```r
rustscore::root_mean_squared_log_error(list(1, 2, 3), list(1, 2, 4))
```

### log_cosh_loss

Mean of log(cosh(y_true − y_pred)).

`log_cosh_loss(y_true, y_pred, *, sample_weights=None, method='mean', multioutput='uniform_average', approximate=False)`

```python
rustscore.log_cosh_loss([1, 2, 3], [1, 2, 4])
```

```r
rustscore::log_cosh_loss(list(1, 2, 3), list(1, 2, 4))
```

### explained_variance

1 − variance of residuals / variance of targets.

`explained_variance(y_true, y_pred, *, sample_weights=None, multioutput='uniform_average', method='standard', epsilon=1e-10)`

```python
rustscore.explained_variance([1, 2, 3], [1, 2, 4])
```

```r
rustscore::explained_variance(list(1, 2, 3), list(1, 2, 4))
```

### median_absolute_error

Median of |y_true − y_pred|.

`median_absolute_error(y_true, y_pred, *, sample_weights=None, scale=None)`

```python
rustscore.median_absolute_error([1, 2, 3], [1, 2, 4])
```

```r
rustscore::median_absolute_error(list(1, 2, 3), list(1, 2, 4))
```

### max_error

Largest |y_true − y_pred|.

`max_error(y_true, y_pred, *, sample_weights=None, return_index=False)`

```python
rustscore.max_error([1, 2, 3], [1, 2, 4])
```

```r
rustscore::max_error(list(1, 2, 3), list(1, 2, 4))
```

### mean_tweedie_deviance

Mean unit deviance for variance power p, including Gaussian, Poisson, and Gamma cases.

`mean_tweedie_deviance(y_true, y_pred, *, p=0, sample_weights=None, method='mean', multioutput='uniform_average', epsilon=1e-10, safe_log=True)`

```python
rustscore.mean_tweedie_deviance([1, 2, 3], [1, 2, 4])
```

```r
rustscore::mean_tweedie_deviance(list(1, 2, 3), list(1, 2, 4))
```

### mean_pinball_loss

Mean of tau × positive residual and (1 − tau) × negative residual magnitude.

`mean_pinball_loss(y_true, y_pred, *, tau=0.5, sample_weights=None, method='mean', multioutput='uniform_average')`

```python
rustscore.mean_pinball_loss([1, 2, 3], [1, 2, 4])
```

```r
rustscore::mean_pinball_loss(list(1, 2, 3), list(1, 2, 4))
```

## Classification

### accuracy_score

Matches divided by the number of observations or total sample weight.

`accuracy_score(y_true, y_pred, *, normalize=True, sample_weights=None)`

```python
rustscore.accuracy_score([0, 0, 1, 1], [0, 1, 1, 1])
```

```r
rustscore::accuracy_score(list(0, 0, 1, 1), list(0, 1, 1, 1))
```

### precision_score

True positives / (true positives + false positives).

`precision_score(y_true, y_pred, *, average=None, pos_label=None, zero_division=0, sample_weights=None)`

```python
rustscore.precision_score([0, 0, 1, 1], [0, 1, 1, 1])
```

```r
rustscore::precision_score(list(0, 0, 1, 1), list(0, 1, 1, 1))
```

### recall_score

True positives / (true positives + false negatives).

`recall_score(y_true, y_pred, *, average=None, pos_label=None, zero_division=0, sample_weights=None)`

```python
rustscore.recall_score([0, 0, 1, 1], [0, 1, 1, 1])
```

```r
rustscore::recall_score(list(0, 0, 1, 1), list(0, 1, 1, 1))
```

### balanced_accuracy

Unweighted average of recall over observed target classes.

`balanced_accuracy(y_true, y_pred, *, adjusted=False, sample_weights=None)`

```python
rustscore.balanced_accuracy([0, 0, 1, 1], [0, 1, 1, 1])
```

```r
rustscore::balanced_accuracy(list(0, 0, 1, 1), list(0, 1, 1, 1))
```

### matthews_correlation_coefficient

Correlation derived from the confusion matrix, with global or one-vs-rest averaging.

`matthews_correlation_coefficient(y_true, y_pred, *, average='macro', sample_weights=None)`

```python
rustscore.matthews_correlation_coefficient([0, 0, 1, 1], [0, 1, 1, 1])
```

```r
rustscore::matthews_correlation_coefficient(list(0, 0, 1, 1), list(0, 1, 1, 1))
```

### cohens_kappa

Observed agreement corrected for chance agreement.

`cohens_kappa(y_true, y_pred, *, weights='unweighted', sample_weights=None)`

```python
rustscore.cohens_kappa([0, 0, 1, 1], [0, 1, 1, 1])
```

```r
rustscore::cohens_kappa(list(0, 0, 1, 1), list(0, 1, 1, 1))
```

### f1_score

Harmonic mean of precision and recall.

`f1_score(y_true, y_pred, *, average=None, pos_label=None, zero_division=0, sample_weights=None)`

```python
rustscore.f1_score([0, 0, 1, 1], [0, 1, 1, 1])
```

```r
rustscore::f1_score(list(0, 0, 1, 1), list(0, 1, 1, 1))
```

### confusion_matrix

Counts by true class (rows) and predicted class (columns).

`confusion_matrix(y_true, y_pred)`

```python
rustscore.confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1])
```

```r
rustscore::confusion_matrix(list(0, 0, 1, 1), list(0, 1, 1, 1))
```

### fbeta_score

(1 + β²) × precision × recall / (β² × precision + recall).

`fbeta_score(y_true, y_pred, *, beta, average=None, pos_label=None, zero_division=0, sample_weights=None)`

```python
rustscore.fbeta_score([0, 0, 1, 1], [0, 1, 1, 1], beta=1)
```

```r
rustscore::fbeta_score(list(0, 0, 1, 1), list(0, 1, 1, 1), beta=1)
```

### jaccard_score

True positives / (true positives + false positives + false negatives).

`jaccard_score(y_true, y_pred, *, average=None, pos_label=None, zero_division=0, sample_weights=None)`

```python
rustscore.jaccard_score([0, 0, 1, 1], [0, 1, 1, 1])
```

```r
rustscore::jaccard_score(list(0, 0, 1, 1), list(0, 1, 1, 1))
```

### hamming_loss

Fraction of incorrect labels.

`hamming_loss(y_true, y_pred)`

```python
rustscore.hamming_loss([0, 0, 1, 1], [0, 1, 1, 1])
```

```r
rustscore::hamming_loss(list(0, 0, 1, 1), list(0, 1, 1, 1))
```

### log_loss

Negative mean log probability assigned to the observed class.

`log_loss(y_true, y_pred, *, labels=None)`

```python
rustscore.log_loss([0, 0, 1, 1], [[0.7, 0.3], [0.4, 0.6], [0.2, 0.8], [0.3, 0.7]])
```

```r
rustscore::log_loss(list(0, 0, 1, 1), list(list(0.7, 0.3), list(0.4, 0.6), list(0.2, 0.8), list(0.3, 0.7)))
```

### top_k_accuracy

Fraction of true classes among the k highest scores.

`top_k_accuracy(y_true, y_pred, *, labels=None, k=2)`

```python
rustscore.top_k_accuracy([0, 0, 1, 1], [[0.7, 0.3], [0.4, 0.6], [0.2, 0.8], [0.3, 0.7]], k=1)
```

```r
rustscore::top_k_accuracy(list(0, 0, 1, 1), list(list(0.7, 0.3), list(0.4, 0.6), list(0.2, 0.8), list(0.3, 0.7)), k=1)
```

## Clustering

### adjusted_rand_index

Pairwise agreement adjusted for chance.

`adjusted_rand_index(y_true, y_pred)`

Aliases include `adjusted_rand_score`.

```python
rustscore.adjusted_rand_index([0, 0, 1, 1], [4, 4, 7, 7])
```

```r
rustscore::adjusted_rand_index(list(0, 0, 1, 1), list(4, 4, 7, 7))
```

### normalized_mutual_info_score

Mutual information divided by an average of partition entropies.

`normalized_mutual_info_score(y_true, y_pred, *, average_method='geometric')`

```python
rustscore.normalized_mutual_info_score([0, 0, 1, 1], [4, 4, 7, 7])
```

```r
rustscore::normalized_mutual_info_score(list(0, 0, 1, 1), list(4, 4, 7, 7))
```

### homogeneity_score

1 − conditional class entropy / class entropy.

`homogeneity_score(y_true, y_pred)`

```python
rustscore.homogeneity_score([0, 0, 1, 1], [4, 4, 7, 7])
```

```r
rustscore::homogeneity_score(list(0, 0, 1, 1), list(4, 4, 7, 7))
```

### completeness_score

1 − conditional cluster entropy / cluster entropy.

`completeness_score(y_true, y_pred)`

```python
rustscore.completeness_score([0, 0, 1, 1], [4, 4, 7, 7])
```

```r
rustscore::completeness_score(list(0, 0, 1, 1), list(4, 4, 7, 7))
```

### mutual_information

Sum of p(i,j) × log(p(i,j)/(p(i) × p(j))).

`mutual_information(y_true, y_pred)`

Aliases include `mutual_info_score`.

```python
rustscore.mutual_information([0, 0, 1, 1], [4, 4, 7, 7])
```

```r
rustscore::mutual_information(list(0, 0, 1, 1), list(4, 4, 7, 7))
```

### v_measure_score

Weighted harmonic mean of homogeneity and completeness.

`v_measure_score(y_true, y_pred, *, beta=1)`

```python
rustscore.v_measure_score([0, 0, 1, 1], [4, 4, 7, 7])
```

```r
rustscore::v_measure_score(list(0, 0, 1, 1), list(4, 4, 7, 7))
```

### rand_score

Fraction of pairs with the same co-membership decision in both partitions.

`rand_score(y_true, y_pred)`

```python
rustscore.rand_score([0, 0, 1, 1], [4, 4, 7, 7])
```

```r
rustscore::rand_score(list(0, 0, 1, 1), list(4, 4, 7, 7))
```

### adjusted_mutual_info_score

Mutual information adjusted for chance and normalized.

`adjusted_mutual_info_score(y_true, y_pred, *, average_method='arithmetic')`

```python
rustscore.adjusted_mutual_info_score([0, 0, 1, 1], [4, 4, 7, 7])
```

```r
rustscore::adjusted_mutual_info_score(list(0, 0, 1, 1), list(4, 4, 7, 7))
```

### fowlkes_mallows_score

Geometric mean of pairwise precision and pairwise recall.

`fowlkes_mallows_score(y_true, y_pred)`

```python
rustscore.fowlkes_mallows_score([0, 0, 1, 1], [4, 4, 7, 7])
```

```r
rustscore::fowlkes_mallows_score(list(0, 0, 1, 1), list(4, 4, 7, 7))
```

### contingency_matrix

Counts of samples in each pair of true and predicted clusters.

`contingency_matrix(y_true, y_pred)`

```python
rustscore.contingency_matrix([0, 0, 1, 1], [4, 4, 7, 7])
```

```r
rustscore::contingency_matrix(list(0, 0, 1, 1), list(4, 4, 7, 7))
```

### silhouette_score

Mean of (b − a)/max(a,b), using mean within-cluster distance a and nearest-cluster distance b.

`silhouette_score(x, labels, *, metric='euclidean')`

```python
rustscore.silhouette_score([[0], [2], [10], [12]], [0, 0, 1, 1])
```

```r
rustscore::silhouette_score(list(list(0), list(2), list(10), list(12)), list(0, 0, 1, 1))
```

### calinski_harabasz_index

Ratio of between-cluster to within-cluster dispersions, adjusted by degrees of freedom.

`calinski_harabasz_index(x, labels)`

Aliases include `calinski_harabasz_score`.

```python
rustscore.calinski_harabasz_index([[0], [2], [10], [12]], [0, 0, 1, 1])
```

```r
rustscore::calinski_harabasz_index(list(list(0), list(2), list(10), list(12)), list(0, 0, 1, 1))
```

### davies_bouldin_index

Mean over clusters of the largest scatter-to-separation ratio to another cluster.

`davies_bouldin_index(x, labels, *, metric='euclidean')`

Aliases include `davies_bouldin_score`.

```python
rustscore.davies_bouldin_index([[0], [2], [10], [12]], [0, 0, 1, 1])
```

```r
rustscore::davies_bouldin_index(list(list(0), list(2), list(10), list(12)), list(0, 0, 1, 1))
```

## Segmentation

### dice_score

(2TP + smooth) / (2TP + FP + FN + smooth).

`dice_score(y_true, y_pred, *, label=1, is_probabilistic=False, threshold=0.5, smooth=1e-06, is_binary=False, is_multiclass=False, n_classes=None, ignore_background=False, average='macro')`

```python
rustscore.dice_score([[1, 1], [0, 0]], [[1, 0], [1, 0]], smooth=0)
```

```r
rustscore::dice_score(list(list(1, 1), list(0, 0)), list(list(1, 0), list(1, 0)), smooth=0)
```

### iou_score

(TP + smooth) / (TP + FP + FN + smooth).

`iou_score(y_true, y_pred, *, label=1, is_probabilistic=False, threshold=0.5, smooth=1e-06, is_binary=False, is_multiclass=False, n_classes=None, ignore_background=False, average='macro')`

```python
rustscore.iou_score([[1, 1], [0, 0]], [[1, 0], [1, 0]], smooth=0)
```

```r
rustscore::iou_score(list(list(1, 1), list(0, 0)), list(list(1, 0), list(1, 0)), smooth=0)
```

### sensitivity

(TP + smooth) / (TP + FN + smooth).

`sensitivity(y_true, y_pred, *, label=1, is_probabilistic=False, threshold=0.5, smooth=1e-06)`

```python
rustscore.sensitivity([[1, 1], [0, 0]], [[1, 0], [1, 0]], smooth=0)
```

```r
rustscore::sensitivity(list(list(1, 1), list(0, 0)), list(list(1, 0), list(1, 0)), smooth=0)
```

### specificity

(TN + smooth) / (TN + FP + smooth).

`specificity(y_true, y_pred, *, label=1, is_probabilistic=False, threshold=0.5, smooth=1e-06)`

```python
rustscore.specificity([[1, 1], [0, 0]], [[1, 0], [1, 0]], smooth=0)
```

```r
rustscore::specificity(list(list(1, 1), list(0, 0)), list(list(1, 0), list(1, 0)), smooth=0)
```

### segmentation_precision

(TP + smooth) / (TP + FP + smooth).

`segmentation_precision(y_true, y_pred, *, label=1, is_probabilistic=False, threshold=0.5, smooth=1e-06)`

```python
rustscore.segmentation_precision([[1, 1], [0, 0]], [[1, 0], [1, 0]], smooth=0)
```

```r
rustscore::segmentation_precision(list(list(1, 1), list(0, 0)), list(list(1, 0), list(1, 0)), smooth=0)
```

### hausdorff_distance

Maximum of directed nearest-neighbor distances. A supplied percentile selects the directed percentile variant.

`hausdorff_distance(y_true, y_pred, *, label=1, is_probabilistic=False, threshold=0.5, spacing=None, percentile=None)`

```python
rustscore.hausdorff_distance([[1, 1], [0, 0]], [[1, 0], [1, 0]])
```

```r
rustscore::hausdorff_distance(list(list(1, 1), list(0, 0)), list(list(1, 0), list(1, 0)))
```

### average_symmetric_surface_distance

Mean nearest-surface distance over both directed boundary sets.

`average_symmetric_surface_distance(y_true, y_pred, *, label=1, is_probabilistic=False, threshold=0.5, spacing=None)`

Aliases include `assd`.

```python
rustscore.average_symmetric_surface_distance([[1, 1], [0, 0]], [[1, 0], [1, 0]])
```

```r
rustscore::average_symmetric_surface_distance(list(list(1, 1), list(0, 0)), list(list(1, 0), list(1, 0)))
```

## Image comparison

### psnr

10 × log10(data_range² / MSE).

`psnr(y_true, y_pred, *, data_range=1)`

```python
rustscore.psnr([[0, 1], [1, 0]], [[0, 1], [1, 1]])
```

```r
rustscore::psnr(list(list(0, 1), list(1, 0)), list(list(0, 1), list(1, 1)))
```

### ssim

Mean local Gaussian-weighted similarity based on the means, variances, and covariance of paired image patches.

`ssim(y_true, y_pred, *, data_range=255, window_size=11, channel_axis=None, multichannel=False, dynamic_range=None)`

```python
rustscore.ssim([[0, 1], [1, 0]], [[0, 1], [1, 0]], data_range=1, window_size=3)
```

```r
rustscore::ssim(list(list(0, 1), list(1, 0)), list(list(0, 1), list(1, 0)), data_range=1, window_size=3)
```
