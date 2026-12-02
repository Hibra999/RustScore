# Metric reference

RustScore exposes 484 definitions in Python and R.

Run `import rustscore` before using the Python examples.

- `y_true` holds observed values or ground truth labels, masks, or images.
- `y_pred` holds the corresponding predictions, scores, or estimated images.
- `x` holds feature values, with one observation per row.
- `y` holds a second matrix for pairwise comparisons. Omitting it compares the rows of `x` with one another.
- `labels` holds the cluster assignment of each row in clustering examples.

The equations describe the unweighted, single-output definition unless stated otherwise. In regression, the variables y and ŷ represent an observed value and its prediction. The symbol n counts observations.

Classification labels are ordered numerically or lexicographically. Pass explicit labels when probability columns use another order. Binary classification scores default to the greater label as the positive class. Multilabel indicator matrices use rows for observations and columns for labels.

Invalid shapes raise an error. Metrics that accept missing values describe how to pass them. Some definitions have an infinite result, such as PSNR for identical images. Mask spacing follows the input axis order. The channel axis and maximum-error index are zero-based in both bindings.

## Regression

### mean_absolute_error

Mean of |y_true − y_pred|.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mo>&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x0007C;</mo></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msqrt><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></msubsup><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></msqrt></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msup><mi>R</mi><mn>2</mn></msup><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></msubsup><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></msubsup><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msubsup><mi>R</mi><mrow><mrow><mi mathvariant="normal">a</mi><mi mathvariant="normal">d</mi><mi mathvariant="normal">j</mi></mrow></mrow><mn>2</mn></msubsup><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><msup><mi>R</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mfrac><mrow><mi>n</mi><mo>&#x02212;</mo><mn>1</mn></mrow><mrow><mi>n</mi><mo>&#x02212;</mo><mi>p</mi><mo>&#x02212;</mo><mn>1</mn></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>100</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mfrac><mrow><mo>&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x0007C;</mo></mrow><mrow><mo>&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0007C;</mo><mo>&#x0002B;</mo><mi>&#x003F5;</mi></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>200</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mfrac><mrow><mo>&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x0007C;</mo></mrow><mrow><mo>&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0007C;</mo><mo>&#x0002B;</mo><mo>&#x0007C;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x0007C;</mo><mo>&#x0002B;</mo><mi>&#x003F5;</mi></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><msub><mi>L</mi><mi>&#x003B4;</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>e</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>e</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>L</mi><mi>&#x003B4;</mi></msub><mo stretchy="false">&#x00028;</mo><mi>e</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x0007B;</mo><mtable><mtr><mtd columnalign="left"><mfrac><mrow><msup><mi>e</mi><mn>2</mn></msup></mrow><mrow><mn>2</mn></mrow></mfrac></mtd><mtd columnalign="left"><mo>&#x0007C;</mo><mi>e</mi><mo>&#x0007C;</mo><mo>&#x02264;</mo><mi>&#x003B4;</mi></mtd></mtr><mtr><mtd columnalign="left"><mi>&#x003B4;</mi><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mo>&#x0007C;</mo><mi>e</mi><mo>&#x0007C;</mo><mo>&#x02212;</mo><mfrac><mrow><mi>&#x003B4;</mi></mrow><mrow><mn>2</mn></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mtd><mtd columnalign="left"><mo>&#x0007C;</mo><mi>e</mi><mo>&#x0007C;</mo><mo>&#x0003E;</mo><mi>&#x003B4;</mi></mtd></mtr></mtable></mrow></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></msubsup><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></msubsup><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><mi>b</mi><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>b</mi><mo>&#x0003D;</mo><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><msup><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002B;</mo><mi>&#x003F5;</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x0002B;</mo><mi>&#x003F5;</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">]</mo></mrow><mn>2</mn></msup></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msqrt><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></msubsup><msup><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002B;</mo><mi>&#x003F5;</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x0002B;</mo><mi>&#x003F5;</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">]</mo></mrow><mn>2</mn></msup></mrow></msqrt></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mi>log</mi><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mi>cosh</mi><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">]</mo></mrow></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><mo>Var</mo><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x02212;</mo><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow><mrow><mo>Var</mo><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>median</mo><mrow><mn>1</mn><mo>&#x02264;</mo><mi>i</mi><mo>&#x02264;</mo><mi>n</mi></mrow></msub><mo>&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x0007C;</mo></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mn>1</mn><mo>&#x02264;</mo><mi>i</mi><mo>&#x02264;</mo><mi>n</mi></mrow></msub><mo>&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x0007C;</mo></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><msub><mi>d</mi><mi>p</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>d</mi><mi>p</mi></msub><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0002C;</mo><mi>&#x003BC;</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x0007B;</mo><mtable><mtr><mtd columnalign="left"><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x02212;</mo><mi>&#x003BC;</mi><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mtd><mtd columnalign="left"><mi>p</mi><mo>&#x0003D;</mo><mn>0</mn></mtd></mtr><mtr><mtd columnalign="left"><mn>2</mn><mo stretchy="false">&#x00028;</mo><mi>y</mi><mi>&#x02113;</mi><mo>&#x02212;</mo><mi>y</mi><mo>&#x0002B;</mo><mi>&#x003BC;</mi><mo stretchy="false">&#x00029;</mo></mtd><mtd columnalign="left"><mi>p</mi><mo>&#x0003D;</mo><mn>1</mn></mtd></mtr><mtr><mtd columnalign="left"><mn>2</mn><mo stretchy="false">&#x00028;</mo><mi>exp</mi><mo stretchy="false">&#x00028;</mo><mi>&#x02113;</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mn>1</mn><mo>&#x02212;</mo><mi>&#x02113;</mi><mo stretchy="false">&#x00029;</mo></mtd><mtd columnalign="left"><mi>p</mi><mo>&#x0003D;</mo><mn>2</mn></mtd></mtr><mtr><mtd columnalign="left"><mn>2</mn><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mfrac><mrow><mo>max</mo><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0002C;</mo><mn>0</mn><msup><mo stretchy="false">&#x00029;</mo><mrow><mn>2</mn><mo>&#x02212;</mo><mi>p</mi></mrow></msup></mrow><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x02212;</mo><mfrac><mrow><mi>y</mi><msup><mi>&#x003BC;</mi><mrow><mn>1</mn><mo>&#x02212;</mo><mi>p</mi></mrow></msup></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>p</mi></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><msup><mi>&#x003BC;</mi><mrow><mn>2</mn><mo>&#x02212;</mo><mi>p</mi></mrow></msup></mrow><mrow><mn>2</mn><mo>&#x02212;</mo><mi>p</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">]</mo></mrow></mtd><mtd columnalign="left"><mi>p</mi><mo>&#x02209;</mo><mo stretchy="false">&#x0007B;</mo><mn>0</mn><mo>&#x0002C;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>2</mn><mo stretchy="false">&#x0007D;</mo></mtd></mtr></mtable></mrow><mo>&#x0002C;</mo><mspace width="1em" /><mi>&#x02113;</mi><mo>&#x0003D;</mo><mo>clip</mo><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mi>log</mi><mfrac><mrow><mi>y</mi></mrow><mrow><mi>&#x003BC;</mi></mrow></mfrac><mo>&#x0002C;</mo><mi>log</mi><mi>&#x003F5;</mi><mo>&#x0002C;</mo><mo>&#x02212;</mo><mi>log</mi><mi>&#x003F5;</mi><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mi>&#x003C4;</mi><mo>max</mo><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x0002C;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>&#x003C4;</mi><mo stretchy="false">&#x00029;</mo><mo>max</mo><mo stretchy="false">&#x00028;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002C;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">]</mo></mrow></mrow></math></div>

`mean_pinball_loss(y_true, y_pred, *, tau=0.5, sample_weights=None, method='mean', multioutput='uniform_average')`

Aliases include `pinball_loss`.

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

### pearson_corrcoef

Normalize the centered covariance by the product of the centered norms. Matrices produce one coefficient per column. A constant column gives NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>r</mi><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x02212;</mo><mover><mi>x</mi><mo stretchy="true">&#x000AF;</mo></mover><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow><mrow><msqrt><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x02212;</mo><mover><mi>x</mi><mo stretchy="true">&#x000AF;</mo></mover><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></msqrt></mrow></mfrac></mrow></math></div>

`pearson_corrcoef(y_true, y_pred)`

```python
y_true = [1, 2, 2, 4]
y_pred = [3, 4, 1, 2]
rustscore.pearson_corrcoef(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 2, 4)
y_pred <- c(3, 4, 1, 2)
rustscore::pearson_corrcoef(y_true = y_true, y_pred = y_pred)
```

Expected result is `-0.30779351`.

### spearman_corrcoef

Rank each input and compute Pearson correlation of the ranks. Equal values share the mean of their positions. Matrices produce one coefficient per column.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x003C1;</mi><mo>&#x0003D;</mo><mi>r</mi><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">(</mo><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">k</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">k</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">)</mo></mrow></math></div>

`spearman_corrcoef(y_true, y_pred)`

```python
y_true = [1, 2, 2, 4]
y_pred = [3, 4, 1, 2]
rustscore.spearman_corrcoef(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 2, 4)
y_pred <- c(3, 4, 1, 2)
rustscore::spearman_corrcoef(y_true = y_true, y_pred = y_pred)
```

Expected result is `-0.31622777`.

### kendall_rank_corrcoef

Count concordant and discordant pairs in O(n log n). Variant b adjusts the denominator for ties, c uses the smaller number of distinct ranks, and a follows TorchMetrics by counting only concordant or discordant pairs in the denominator. Use a_with_ties for all observation pairs. Matrices produce one coefficient per column. Significance tests remain pending.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>&#x003C4;</mi><mi>b</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mi>C</mi><mo>&#x02212;</mo><mi>D</mi></mrow><mrow><msqrt><mrow><mo stretchy="false">&#x00028;</mo><mi>N</mi><mo>&#x02212;</mo><msub><mi>T</mi><mi>x</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><mi>N</mi><mo>&#x02212;</mo><msub><mi>T</mi><mi>y</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></msqrt></mrow></mfrac></mrow></math></div>

`kendall_rank_corrcoef(y_true, y_pred, *, variant='b')`

```python
y_true = [1, 2, 2, 4]
y_pred = [3, 4, 1, 2]
rustscore.kendall_rank_corrcoef(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 2, 4)
y_pred <- c(3, 4, 1, 2)
rustscore::kendall_rank_corrcoef(y_true = y_true, y_pred = y_pred)
```

Expected result is `-0.18257419`.

### concordance_corrcoef

Normalize twice the covariance by the two variances plus squared mean shift. The default uses sample covariance, as TorchMetrics does. Set sample=False to use population moments. Constant samples in sample mode produce NaN. Matrices produce one coefficient per column.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>&#x003C1;</mi><mi>c</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mo>cov</mo><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><msubsup><mi>s</mi><mi>x</mi><mn>2</mn></msubsup><mo>&#x0002B;</mo><msubsup><mi>s</mi><mi>y</mi><mn>2</mn></msubsup><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><mover><mi>x</mi><mo stretchy="true">&#x000AF;</mo></mover><mo>&#x02212;</mo><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></mfrac></mrow></math></div>

`concordance_corrcoef(y_true, y_pred, *, sample=True)`

```python
y_true = [0, 1, 2]
y_pred = [0, 2, 4]
rustscore.concordance_corrcoef(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 1, 2)
y_pred <- c(0, 2, 4)
rustscore::concordance_corrcoef(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.66666667`.

### relative_absolute_error

Divide mean absolute prediction error by mean absolute deviation around the reference mean, following mlr3measures. With sample weights, use the weighted mean and weighted absolute errors.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>w</mi></msub><mo stretchy="false">&#x0007C;</mo></mrow></mfrac></mrow></math></div>

`relative_absolute_error(y_true, y_pred, *, sample_weights=None)`

Aliases include `rae`.

```python
y_true = [1, 3, 9, 10]
y_pred = [2, 2, 8, 14]
rustscore.relative_absolute_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 3, 9, 10)
y_pred <- c(2, 2, 8, 14)
rustscore::relative_absolute_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.46666667`.

### rpd

Divide the reference standard deviation by RMSE. The variance uses yardstick's unbiased case-weight correction.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">D</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>SD</mo><mi>w</mi></msub><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mi>w</mi></msub></mrow></mfrac></mrow></math></div>

`rpd(y_true, y_pred, *, sample_weights=None)`

Aliases include `rpd_vec`.

```python
y_true = [1, 3, 9, 10]
y_pred = [2, 2, 8, 14]
sample_weights = [0, 2, 1, 3]
rustscore.rpd(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(1, 3, 9, 10)
y_pred <- c(2, 2, 8, 14)
sample_weights <- c(0, 2, 1, 3)
rustscore::rpd(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `1.4047285`.

### rpiq

Divide the reference interquartile range by RMSE. Use type 7 quantiles without weights and yardstick's linearly interpolated weighted empirical CDF with weights.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">Q</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>Q</mi><mrow><mn>0.75</mn><mo>&#x0002C;</mo><mi>w</mi></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><msub><mi>Q</mi><mrow><mn>0.25</mn><mo>&#x0002C;</mo><mi>w</mi></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mi>w</mi></msub></mrow></mfrac></mrow></math></div>

`rpiq(y_true, y_pred, *, sample_weights=None)`

Aliases include `rpiq_vec`.

```python
y_true = [1, 3, 9, 10]
y_pred = [2, 2, 8, 14]
sample_weights = [0, 2, 1, 3]
rustscore.rpiq(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(1, 3, 9, 10)
y_pred <- c(2, 2, 8, 14)
sample_weights <- c(0, 2, 1, 3)
rustscore::rpiq(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `2.4009802`.

### rmse_relative

Divide RMSE by the maximum minus the minimum of all reference observations, following yardstick. Weights apply to the RMSE.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">e</mi></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mi>w</mi></msub></mrow><mrow><msub><mo>max</mo><mi>i</mi></msub><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mo>min</mo><mi>i</mi></msub><msub><mi>y</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`rmse_relative(y_true, y_pred, *, sample_weights=None)`

Aliases include `rmse_relative_vec`.

```python
y_true = [1, 3, 9, 10]
y_pred = [2, 2, 8, 14]
sample_weights = [0, 2, 1, 3]
rustscore.rmse_relative(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(1, 3, 9, 10)
y_pred <- c(2, 2, 8, 14)
sample_weights <- c(0, 2, 1, 3)
rustscore::rmse_relative(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `0.32394177`.

### smape

Yardstick reports 200 times the mean absolute error divided by the sum of absolute reference and prediction values, with 0/0 undefined. Evaluate reports twice the ratio and floors each magnitude at float64 epsilon. TorchMetrics reports twice the ratio and floors their sum at 1.17e-6. AllMetrics reports 200 times the ratio and adds 1e-10 to the denominator. Multioutput accepts raw_values, uniform_average, or numeric output weights.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><mi>c</mi><mspace width="0.167em" /><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><mo>&#x0002F;</mo><mi>g</mi><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`smape(y_true, y_pred, *, variant='yardstick', sample_weights=None, multioutput='uniform_average')`

Aliases include `smape_vec`.

```python
y_true = [1, 3, 9, 10]
y_pred = [2, 2, 8, 14]
sample_weights = [0, 2, 1, 3]
rustscore.smape(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(1, 3, 9, 10)
y_pred <- c(2, 2, 8, 14)
sample_weights <- c(0, 2, 1, 3)
rustscore::smape(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `31.960784`.

### d2_absolute_error_score

Divide the prediction absolute error by the error of the reference median and subtract the ratio from one. The weighted median uses scikit-learn's averaged inverse empirical CDF. Multioutput accepts raw_values, uniform_average, or output weights.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msubsup><mi>D</mi><mrow><mi mathvariant="normal">a</mi><mi mathvariant="normal">b</mi><mi mathvariant="normal">s</mi></mrow><mn>2</mn></msubsup><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">E</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0002C;</mo><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">E</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0002C;</mo><msub><mi>Q</mi><mrow><mn>0.5</mn><mo>&#x0002C;</mo><mi>w</mi></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`d2_absolute_error_score(y_true, y_pred, *, sample_weights=None, multioutput='uniform_average')`

```python
y_true = [[1, 3], [3, 2], [9, 4], [10, 8]]
y_pred = [[2, 1], [2, 3], [8, 6], [14, 7]]
sample_weights = [0, 2, 1, 3]
rustscore.d2_absolute_error_score(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights, multioutput='raw_values')
```

```r
y_true <- matrix(c(1, 3, 3, 2, 9, 4, 10, 8), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(2, 1, 2, 3, 8, 6, 14, 7), nrow = 4, byrow = TRUE)
sample_weights <- c(0, 2, 1, 3)
rustscore::d2_absolute_error_score(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights, multioutput = "raw_values")
```

Expected result is `[0, 0.5625]`.

### d2_pinball_score

Divide mean pinball loss by the loss of the reference alpha quantile, then subtract from one. The baseline uses the averaged inverse weighted empirical CDF. Perfect constant targets score one, with zero for imperfect predictions whose baseline loss is zero. Alpha ranges from 0 to 1.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msubsup><mi>D</mi><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">b</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">l</mi></mrow><mn>2</mn></msubsup><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><msub><mi>L</mi><mi>&#x003B1;</mi></msub><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0002C;</mo><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mi>L</mi><mi>&#x003B1;</mi></msub><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0002C;</mo><msub><mi>Q</mi><mrow><mi>&#x003B1;</mi><mo>&#x0002C;</mo><mi>w</mi></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`d2_pinball_score(y_true, y_pred, *, alpha=0.5, sample_weights=None, multioutput='uniform_average')`

```python
y_true = [[1, 3], [3, 2], [9, 4], [10, 8]]
y_pred = [[2, 1], [2, 3], [8, 6], [14, 7]]
sample_weights = [0, 2, 1, 3]
rustscore.d2_pinball_score(y_true=y_true, y_pred=y_pred, alpha=0.25, sample_weights=sample_weights, multioutput='raw_values')
```

```r
y_true <- matrix(c(1, 3, 3, 2, 9, 4, 10, 8), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(2, 1, 2, 3, 8, 6, 14, 7), nrow = 4, byrow = TRUE)
sample_weights <- c(0, 2, 1, 3)
rustscore::d2_pinball_score(y_true = y_true, y_pred = y_pred, alpha = 0.25, sample_weights = sample_weights, multioutput = "raw_values")
```

Expected result is `[-0.44444444, 0.25]`.

### d2_tweedie_score

Divide the prediction deviance by the deviance of a constant predictor at the weighted reference mean and subtract from one. The power determines the valid input domain.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msubsup><mi>D</mi><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">w</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">d</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">e</mi></mrow><mn>2</mn></msubsup><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><msub><mi>D</mi><mi>p</mi></msub><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0002C;</mo><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mi>D</mi><mi>p</mi></msub><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0002C;</mo><msub><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>w</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`d2_tweedie_score(y_true, y_pred, *, power=0, sample_weights=None)`

```python
y_true = [1, 3, 9, 10]
y_pred = [2, 2, 8, 14]
sample_weights = [0, 2, 1, 3]
rustscore.d2_tweedie_score(y_true=y_true, y_pred=y_pred, power=2, sample_weights=sample_weights)
```

```r
y_true <- c(1, 3, 9, 10)
y_pred <- c(2, 2, 8, 14)
sample_weights <- c(0, 2, 1, 3)
rustscore::d2_tweedie_score(y_true = y_true, y_pred = y_pred, power = 2, sample_weights = sample_weights)
```

Expected result is `0.55722238`.

### mean_poisson_deviance

Use Tweedie power one. Targets are nonnegative and estimates are strictly positive. A target of zero contributes twice its estimate.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>D</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mi>w</mi><mi>i</mi></msub><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mi>log</mi><mfrac><mrow><msub><mi>y</mi><mi>i</mi></msub></mrow><mrow><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub></mrow></mfrac><mo>&#x0002B;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`mean_poisson_deviance(y_true, y_pred, *, sample_weights=None)`

```python
y_true = [1, 3, 9, 10]
y_pred = [2, 2, 8, 14]
sample_weights = [0, 2, 1, 3]
rustscore.mean_poisson_deviance(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(1, 3, 9, 10)
y_pred <- c(2, 2, 8, 14)
sample_weights <- c(0, 2, 1, 3)
rustscore::mean_poisson_deviance(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `0.79955696`.

### mean_gamma_deviance

Use Tweedie power two, with strictly positive targets and predictions.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>D</mi><mn>2</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mi>w</mi><mi>i</mi></msub><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><msub><mi>y</mi><mi>i</mi></msub></mrow><mrow><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub></mrow></mfrac><mo>&#x02212;</mo><mn>1</mn><mo>&#x02212;</mo><mi>log</mi><mfrac><mrow><msub><mi>y</mi><mi>i</mi></msub></mrow><mrow><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`mean_gamma_deviance(y_true, y_pred, *, sample_weights=None)`

```python
y_true = [1, 3, 9, 10]
y_pred = [2, 2, 8, 14]
sample_weights = [0, 2, 1, 3]
rustscore.mean_gamma_deviance(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(1, 3, 9, 10)
y_pred <- c(2, 2, 8, 14)
sample_weights <- c(0, 2, 1, 3)
rustscore::mean_gamma_deviance(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `0.11618687`.

### mpe

Take the weighted mean of (truth − prediction) divided by truth and multiply by 100. An active zero reference uses ordinary floating-point division. Use na_rm=False to return NaN when any observed value, prediction, or weight is missing.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><mn>100</mn><mspace width="0.167em" /><msub><mo>mean</mo><mi>w</mi></msub><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mi>y</mi><mo>&#x02212;</mo><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover></mrow><mrow><mi>y</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`mpe(y_true, y_pred, *, sample_weights=None, na_rm=True)`

Aliases include `mpe_vec`.

```python
y_true = [1, 3, 9, 10]
y_pred = [2, 2, 8, 14]
sample_weights = [0, 2, 1, 3]
rustscore.mpe(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(1, 3, 9, 10)
y_pred <- c(2, 2, 8, 14)
sample_weights <- c(0, 2, 1, 3)
rustscore::mpe(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `-7.037037`.

### huber_loss_pseudo

Average delta squared times the square root of one plus the squared residual scaled by delta, minus one inside the product. Delta is nonnegative and zero gives NaN, following yardstick. Use na_rm=False to return NaN when any observed value, prediction, or weight is missing.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>L</mi><mi>&#x003B4;</mi></msub><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>w</mi></msub><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><msup><mi>&#x003B4;</mi><mn>2</mn></msup><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><msqrt><mrow><mn>1</mn><mo>&#x0002B;</mo><msup><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mi>y</mi><mo>&#x02212;</mo><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover></mrow><mrow><mi>&#x003B4;</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mn>2</mn></msup></mrow></msqrt><mo>&#x02212;</mo><mn>1</mn><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo stretchy="true" fence="true" form="postfix">]</mo></mrow></mrow></math></div>

`huber_loss_pseudo(y_true, y_pred, *, delta=1.0, sample_weights=None, na_rm=True)`

Aliases include `huber_loss_pseudo_vec`.

```python
y_true = [1, 3, 9, 10]
y_pred = [2, 2, 8, 14]
sample_weights = [0, 2, 1, 3]
rustscore.huber_loss_pseudo(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(1, 3, 9, 10)
y_pred <- c(2, 2, 8, 14)
sample_weights <- c(0, 2, 1, 3)
rustscore::huber_loss_pseudo(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `1.7686596`.

### poisson_log_loss

Truncate the reference to a signed 32-bit count and floor the predicted rate at 1e-15, following yardstick. Average log(count!) plus rate minus count times log(rate). Negative counts yield infinity, and counts outside R's integer range yield NaN. Use na_rm=False to return NaN when any observed value, prediction, or weight is missing.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">N</mi><mi mathvariant="normal">L</mi><mi mathvariant="normal">L</mi></mrow><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>w</mi></msub><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mi>k</mi><mo>&#x00021;</mo><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mo>&#x02212;</mo><mi>k</mi><mi>log</mi><mo stretchy="false">&#x00028;</mo><mi>&#x003BB;</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">]</mo></mrow><mo>&#x0002C;</mo><mspace width="1em" /><mi>k</mi><mo>&#x0003D;</mo><mo>trunc</mo><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="1em" /><mi>&#x003BB;</mi><mo>&#x0003D;</mo><mo>max</mo><mo stretchy="false">&#x00028;</mo><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mo>&#x0002C;</mo><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>15</mn></mrow></msup><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`poisson_log_loss(y_true, y_pred, *, sample_weights=None, na_rm=True)`

Aliases include `poisson_log_loss_vec`.

```python
y_true = [1, 3, 9, 10]
y_pred = [2, 2, 8, 14]
sample_weights = [0, 2, 1, 3]
rustscore.poisson_log_loss(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(1, 3, 9, 10)
y_pred <- c(2, 2, 8, 14)
sample_weights <- c(0, 2, 1, 3)
rustscore::poisson_log_loss(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `2.2755012`.

### ccc

Divide twice the covariance by the sum of both variances and the squared difference of means. Variances and covariance use the sample correction 1 − sum of squared normalized weights. With bias=True, multiply these moments by (n − 1)/n, with n equal to the sum of raw weights or the observation count. Without weights, this gives population moments. Use na_rm=False to return NaN when any observed value, prediction, or weight is missing.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>&#x003C1;</mi><mi>c</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><msub><mo>Cov</mo><mi>w</mi></msub><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0002C;</mo><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mo>Var</mo><mi>w</mi></msub><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msub><mo>Var</mo><mi>w</mi></msub><mo stretchy="false">&#x00028;</mo><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><msub><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>w</mi></msub><mo>&#x02212;</mo><msub><mover><mrow><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover></mrow><mo accent="true">&#x02015;</mo></mover><mi>w</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></mfrac></mrow></math></div>

`ccc(y_true, y_pred, *, bias=False, sample_weights=None, na_rm=True)`

Aliases include `ccc_vec`.

```python
y_true = [1, 3, 9, 10]
y_pred = [2, 2, 8, 14]
sample_weights = [0, 2, 1, 3]
rustscore.ccc(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(1, 3, 9, 10)
y_pred <- c(2, 2, 8, 14)
sample_weights <- c(0, 2, 1, 3)
rustscore::ccc(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `0.81230769`.

### iic

Multiply weighted Pearson correlation by the smaller over the larger weighted MAE for negative and nonnegative residuals. Each group normalizes its own weights. An empty group or undefined correlation yields NaN. Use na_rm=False to return NaN when any observed value, prediction, or weight is missing.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">I</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><msub><mi>r</mi><mi>w</mi></msub><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0002C;</mo><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mfrac><mrow><mo>min</mo><mo stretchy="false">&#x00028;</mo><msub><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">E</mi></mrow><mrow><mi>w</mi><mo>&#x0002C;</mo><mo>&#x02212;</mo></mrow></msub><mo>&#x0002C;</mo><msub><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">E</mi></mrow><mrow><mi>w</mi><mo>&#x0002C;</mo><mo>&#x0002B;</mo></mrow></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><mo>max</mo><mo stretchy="false">&#x00028;</mo><msub><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">E</mi></mrow><mrow><mi>w</mi><mo>&#x0002C;</mo><mo>&#x02212;</mo></mrow></msub><mo>&#x0002C;</mo><msub><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">E</mi></mrow><mrow><mi>w</mi><mo>&#x0002C;</mo><mo>&#x0002B;</mo></mrow></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`iic(y_true, y_pred, *, sample_weights=None, na_rm=True)`

Aliases include `iic_vec`.

```python
y_true = [1, 3, 9, 10]
y_pred = [2, 2, 8, 14]
sample_weights = [0, 2, 1, 3]
rustscore.iic(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(1, 3, 9, 10)
y_pred <- c(2, 2, 8, 14)
sample_weights <- c(0, 2, 1, 3)
rustscore::iic(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `0.2392561`.

### rsq

Square the weighted Pearson correlation between references and predictions. This measures association and can equal one for an affine transformation of the reference. Use na_rm=False to return NaN when any observed value, prediction, or weight is missing.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>rsq</mo><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0002C;</mo><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msub><mi>r</mi><mi>w</mi></msub><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo>&#x0002C;</mo><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></math></div>

`rsq(y_true, y_pred, *, sample_weights=None, na_rm=True)`

Aliases include `rsq_vec`.

```python
y_true = [1, 3, 9, 10]
y_pred = [2, 2, 8, 14]
sample_weights = [0, 2, 1, 3]
rustscore.rsq(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(1, 3, 9, 10)
y_pred <- c(2, 2, 8, 14)
sample_weights <- c(0, 2, 1, 3)
rustscore::rsq(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `0.91589571`.

### gini_coef

Integrate weighted cumulative truth against cumulative weight in descending prediction order and divide the resulting Gini by the Gini in descending truth order. Prediction ties use descending truth. A constant reference or near-zero unweighted reference sum gives NaN. Use na_rm=False to return NaN when any observed value, prediction, or weight is missing.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>G</mi><mrow><mi mathvariant="normal">n</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">m</mi></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn><mo>&#x02212;</mo><mn>2</mn><msub><mi>A</mi><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">d</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi></mrow></msub></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mn>2</mn><msub><mi>A</mi><mrow><mi mathvariant="normal">t</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">h</mi></mrow></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>A</mi><mi>s</mi></msub><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><mfrac><mrow><mo stretchy="false">&#x00028;</mo><msub><mi>P</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>P</mi><mrow><mi>i</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msub><mi>L</mi><mi>i</mi></msub><mo>&#x0002B;</mo><msub><mi>L</mi><mrow><mi>i</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><mn>2</mn></mrow></mfrac></mrow></math></div>

`gini_coef(y_true, y_pred, *, sample_weights=None, na_rm=True)`

Aliases include `gini_coef_vec`.

```python
y_true = [1, 3, 9, 10]
y_pred = [14, 2, 8, 2]
sample_weights = [0, 2, 1, 3]
rustscore.gini_coef(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(1, 3, 9, 10)
y_pred <- c(14, 2, 8, 2)
sample_weights <- c(0, 2, 1, 3)
rustscore::gini_coef(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `0.89473684`.

### continuous_ranked_probability_score

For each observation, subtract half the mean pairwise distance between ensemble members from their mean absolute deviation from the observed value. Average across observations. Forecasts are an observations-by-members matrix with at least two members.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">R</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">S</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>M</mi></mrow></mfrac><msub><mo>&#x02211;</mo><mi>j</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>x</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><mo>&#x02212;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn><msup><mi>M</mi><mn>2</mn></msup></mrow></mfrac><msub><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x0002C;</mo><mi>k</mi></mrow></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>x</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02212;</mo><msub><mi>x</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo stretchy="false">&#x0007C;</mo><mo stretchy="true" fence="true" form="postfix">]</mo></mrow></mrow></math></div>

`continuous_ranked_probability_score(y_true, y_pred)`

Aliases include `crps`.

```python
y_true = [2, 4]
y_pred = [[3, 1, 2], [1, 2, 2]]
rustscore.continuous_ranked_probability_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(2, 4)
y_pred <- matrix(c(3, 1, 2, 1, 2, 2), nrow = 2, byrow = TRUE)
rustscore::continuous_ranked_probability_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `1.1666667`.

### critical_success_index

Mark values greater than or equal to threshold as events. Divide hits by hits plus misses plus false alarms, with zero returned for an empty union. keep_sequence_dim retains a zero-based axis and aggregates other axes. A vector input returns a scalar.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">I</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></mfrac></mrow></math></div>

`critical_success_index(y_true, y_pred, *, threshold, keep_sequence_dim=None)`

Aliases include `csi`.

```python
y_true = [[0, 1, 4], [4, 4, 0]]
y_pred = [[0, 4, 5], [6, 1, 0]]
rustscore.critical_success_index(y_true=y_true, y_pred=y_pred, threshold=4, keep_sequence_dim=1)
```

```r
y_true <- matrix(c(0, 1, 4, 4, 4, 0), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(0, 4, 5, 6, 1, 0), nrow = 2, byrow = TRUE)
rustscore::critical_success_index(y_true = y_true, y_pred = y_pred, threshold = 4, keep_sequence_dim = 1)
```

Expected result is `[1, 0, 1]`.

### jensen_shannon_divergence

Average the two KL divergences to the equal mixture in natural-log units. Each input is an observations-by-categories matrix. Normalize probability rows when log_prob is false. With log_prob, pass natural logarithms of probabilities. Use reduction=none for one value per row.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>D</mi><mrow><mi mathvariant="normal">J</mi><mi mathvariant="normal">S</mi></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo>&#x0002C;</mo><mi>q</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mstyle displaystyle="false" scriptlevel="0"><mfrac><mn>1</mn><mn>2</mn></mfrac></mstyle><msub><mi>D</mi><mrow><mi mathvariant="normal">K</mi><mi mathvariant="normal">L</mi></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo>&#x02223;</mo><mi>m</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mstyle displaystyle="false" scriptlevel="0"><mfrac><mn>1</mn><mn>2</mn></mfrac></mstyle><msub><mi>D</mi><mrow><mi mathvariant="normal">K</mi><mi mathvariant="normal">L</mi></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>q</mi><mo>&#x02223;</mo><mi>m</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="1em" /><mi>m</mi><mo>&#x0003D;</mo><mstyle displaystyle="false" scriptlevel="0"><mfrac><mn>1</mn><mn>2</mn></mfrac></mstyle><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo>&#x0002B;</mo><mi>q</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`jensen_shannon_divergence(y_true, y_pred, *, log_prob=False, reduction='mean')`

Aliases include `jsd`.

```python
y_true = [[2, 1, 1], [0, 2, 6]]
y_pred = [[1, 1, 2], [4, 2, 2]]
rustscore.jensen_shannon_divergence(y_true=y_true, y_pred=y_pred, reduction='none')
```

```r
y_true <- matrix(c(2, 1, 1, 0, 2, 6), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(1, 1, 2, 4, 2, 2), nrow = 2, byrow = TRUE)
rustscore::jensen_shannon_divergence(y_true = y_true, y_pred = y_pred, reduction = "none")
```

Expected result is `[0.042474759, 0.23869281]`.

### kl_divergence

Sum p log(p/q) over categories, with the reference as p and the prediction as q. Normalize each row of the input probability matrices unless log_prob is true. With log_prob, use exp(log p) times the difference of log probabilities, which can yield NaN for zero reference mass. reduction accepts mean, sum, and none.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>D</mi><mrow><mi mathvariant="normal">K</mi><mi mathvariant="normal">L</mi></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo>&#x02223;</mo><mi>q</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>j</mi></munder><msub><mi>p</mi><mi>j</mi></msub><mi>log</mi><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mi>j</mi></msub><mo>&#x0002F;</mo><msub><mi>q</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`kl_divergence(y_true, y_pred, *, log_prob=False, reduction='mean')`

Aliases include `kld`.

```python
y_true = [[2, 1, 1], [0, 2, 6]]
y_pred = [[1, 1, 2], [4, 2, 2]]
rustscore.kl_divergence(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- matrix(c(2, 1, 1, 0, 2, 6), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(1, 1, 2, 4, 2, 2), nrow = 2, byrow = TRUE)
rustscore::kl_divergence(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.49862301`.

### minkowski_distance

Sum the p-th power of absolute differences and take the 1/p power. Inputs must have the same shape and p must be at least 1. Positive infinity follows the TorchMetrics power expression and returns 1.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>d</mi><mi>p</mi></msub><mo>&#x0003D;</mo><msup><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><msup><mo stretchy="false">&#x0007C;</mo><mi>p</mi></msup><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mrow><mn>1</mn><mo>&#x0002F;</mo><mi>p</mi></mrow></msup></mrow></math></div>

`minkowski_distance(y_true, y_pred, *, p)`

```python
y_true = [[0, 1, 4], [4, 4, 0]]
y_pred = [[0, 4, 5], [6, 1, 0]]
rustscore.minkowski_distance(y_true=y_true, y_pred=y_pred, p=3)
```

```r
y_true <- matrix(c(0, 1, 4, 4, 4, 0), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(0, 4, 5, 6, 1, 0), nrow = 2, byrow = TRUE)
rustscore::minkowski_distance(y_true = y_true, y_pred = y_pred, p = 3)
```

Expected result is `3.9790572`.

### normalized_root_mean_squared_error

Divide RMSE by the reference mean, range, population standard deviation, or L2 norm. num_outputs=1 flattens all elements. For per-column results, set num_outputs to the matrix column count. A zero denominator follows ordinary floating-point division.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msqrt><mrow><msub><mo>mean</mo><mi>i</mi></msub><mo stretchy="false">[</mo><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup><mo stretchy="false">]</mo></mrow></msqrt></mrow><mrow><mo>norm</mo><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`normalized_root_mean_squared_error(y_true, y_pred, *, normalization='mean', num_outputs=1)`

Aliases include `nrmse`.

```python
y_true = [[1, 4], [3, -2], [8, -5]]
y_pred = [[2, 3], [2, 0], [10, -4]]
rustscore.normalized_root_mean_squared_error(y_true=y_true, y_pred=y_pred, normalization='std', num_outputs=2)
```

```r
y_true <- matrix(c(1, 4, 3, -2, 8, -5), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(2, 3, 2, 0, 10, -4), nrow = 3, byrow = TRUE)
rustscore::normalized_root_mean_squared_error(y_true = y_true, y_pred = y_pred, normalization = "std", num_outputs = 2)
```

Expected result is `[0.48038446, 0.37796447]`.

### torchmetrics_relative_squared_error

Divide each output column's squared residual sum by its centered reference sum of squares, floored at float64 epsilon. Set squared=False to take the square root of each column score. Average the resulting scores across columns.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>j</mi></msub><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mrow><mi>i</mi><mi>j</mi></mrow></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow><mrow><mo>max</mo><mo stretchy="false">&#x00028;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02212;</mo><msub><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>j</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup><mo>&#x0002C;</mo><mi>&#x003F5;</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">]</mo></mrow></mrow></math></div>

`torchmetrics_relative_squared_error(y_true, y_pred, *, squared=True)`

```python
y_true = [[1, 4], [3, -2], [8, -5]]
y_pred = [[2, 3], [2, 0], [10, -4]]
rustscore.torchmetrics_relative_squared_error(y_true=y_true, y_pred=y_pred, squared=False)
```

```r
y_true <- matrix(c(1, 4, 3, -2, 8, -5), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(2, 3, 2, 0, 10, -4), nrow = 3, byrow = TRUE)
rustscore::torchmetrics_relative_squared_error(y_true = y_true, y_pred = y_pred, squared = FALSE)
```

Expected result is `0.42917447`.

### weighted_mean_absolute_percentage_error

Divide total absolute prediction error by total absolute reference magnitude, floored at 1.17e-6. Aggregate all elements and report the ratio in units of one.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">W</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo></mrow><mrow><mo>max</mo><mo stretchy="false">&#x00028;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><mo>&#x0002C;</mo><mn>1.17</mn><mo>&#x000D7;</mo><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>6</mn></mrow></msup><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`weighted_mean_absolute_percentage_error(y_true, y_pred)`

Aliases include `wmape`.

```python
y_true = [[1, 4], [3, -2], [8, -5]]
y_pred = [[2, 3], [2, 0], [10, -4]]
rustscore.weighted_mean_absolute_percentage_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- matrix(c(1, 4, 3, -2, 8, -5), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(2, 3, 2, 0, 10, -4), nrow = 3, byrow = TRUE)
rustscore::weighted_mean_absolute_percentage_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.34782609`.

### torchmetrics_mean_absolute_error

Average the absolute residuals. num_outputs=1 flattens all elements. For a matrix with multiple output columns, set num_outputs to its column count to return one mean per column.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">E</mi></mrow><mi>j</mi></msub><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo stretchy="false">&#x0007C;</mo></mrow></math></div>

`torchmetrics_mean_absolute_error(y_true, y_pred, *, num_outputs=1)`

```python
y_true = [[1, 4], [3, -2], [8, -5]]
y_pred = [[2, 4], [2, -2], [10, -4]]
rustscore.torchmetrics_mean_absolute_error(y_true=y_true, y_pred=y_pred, num_outputs=2)
```

```r
y_true <- matrix(c(1, 4, 3, -2, 8, -5), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(2, 4, 2, -2, 10, -4), nrow = 3, byrow = TRUE)
rustscore::torchmetrics_mean_absolute_error(y_true = y_true, y_pred = y_pred, num_outputs = 2)
```

Expected result is `[1.3333333, 0.33333333]`.

### torchmetrics_mean_squared_error

Average squared residuals. With squared=False, return the square root. num_outputs=1 flattens all elements. For a matrix with multiple output columns, set num_outputs to its column count to return one value per column.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mi>j</mi></msub><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mrow><mi>i</mi><mi>j</mi></mrow></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></math></div>

`torchmetrics_mean_squared_error(y_true, y_pred, *, squared=True, num_outputs=1)`

```python
y_true = [[1, 4], [3, -2], [8, -5]]
y_pred = [[2, 4], [2, -2], [10, -4]]
rustscore.torchmetrics_mean_squared_error(y_true=y_true, y_pred=y_pred, squared=False, num_outputs=2)
```

```r
y_true <- matrix(c(1, 4, 3, -2, 8, -5), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(2, 4, 2, -2, 10, -4), nrow = 3, byrow = TRUE)
rustscore::torchmetrics_mean_squared_error(y_true = y_true, y_pred = y_pred, squared = FALSE, num_outputs = 2)
```

Expected result is `[1.4142136, 0.57735027]`.

### torchmetrics_mean_squared_log_error

Apply log1p to both inputs and average squared differences across all elements. Values at or below −1 follow floating-point log1p behavior and may produce infinity or NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">L</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>i</mi></msub><mo stretchy="false">[</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><msup><mo stretchy="false">]</mo><mn>2</mn></msup></mrow></math></div>

`torchmetrics_mean_squared_log_error(y_true, y_pred)`

```python
y_true = [[1, 3], [2, -0.5]]
y_pred = [[0, 2], [4, 0.25]]
rustscore.torchmetrics_mean_squared_log_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- matrix(c(1, 3, 2, -0.5), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(0, 2, 4, 0.25), nrow = 2, byrow = TRUE)
rustscore::torchmetrics_mean_squared_log_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.41593638`.

### log_cosh_error

Average the natural logarithm of the hyperbolic cosine of the residual. A vector or single-column matrix returns one value. A multioutput matrix returns one mean per column. Extreme residuals can overflow in the TorchMetrics exponential expression.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>L</mi><mi>j</mi></msub><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>i</mi></msub><mi>log</mi><mspace width="negativethinmathspace" /><mo minsize="1.2em" maxsize="1.2em">[</mo><mi>cosh</mi><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo stretchy="false">&#x00029;</mo><mo minsize="1.2em" maxsize="1.2em">]</mo></mrow></math></div>

`log_cosh_error(y_true, y_pred)`

```python
y_true = [[1, 4], [3, -2], [8, -5]]
y_pred = [[2, 3], [2, 0], [10, -4]]
rustscore.log_cosh_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- matrix(c(1, 4, 3, -2, 8, -5), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(2, 3, 2, 0, 10, -4), nrow = 3, byrow = TRUE)
rustscore::log_cosh_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `[0.7308548, 0.7308548]`.

### torchmetrics_mean_absolute_percentage_error

Divide each absolute error by the larger of the absolute reference and 1.17e-6. Average across all elements and return the ratio in units of one.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>i</mi></msub><mfrac><mrow><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo></mrow><mrow><mo>max</mo><mo stretchy="false">&#x00028;</mo><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><mo>&#x0002C;</mo><mn>1.17</mn><mo>&#x000D7;</mo><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>6</mn></mrow></msup><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`torchmetrics_mean_absolute_percentage_error(y_true, y_pred)`

```python
y_true = [0, -2, 3]
y_pred = [1, -1, 2]
rustscore.torchmetrics_mean_absolute_percentage_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, -2, 3)
y_pred <- c(1, -1, 2)
rustscore::torchmetrics_mean_absolute_percentage_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `284900.56`.

### torchmetrics_cosine_similarity

Convert rows to float32 as in TorchMetrics, then divide each row-pair dot product by the product of its two norms. A zero norm yields NaN. Use reduction=sum, mean, or none.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>s</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>y</mi><mi>i</mi></msub><mo>&#x000B7;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub></mrow><mrow><mo>&#x02016;</mo><msub><mi>y</mi><mi>i</mi></msub><msub><mo>&#x02016;</mo><mn>2</mn></msub><mo>&#x02016;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><msub><mo>&#x02016;</mo><mn>2</mn></msub></mrow></mfrac></mrow></math></div>

`torchmetrics_cosine_similarity(y_true, y_pred, *, reduction='sum')`

```python
y_true = [[1, 2], [3, 4], [-1, 2]]
y_pred = [[2, 0], [1, 2], [1, -2]]
rustscore.torchmetrics_cosine_similarity(y_true=y_true, y_pred=y_pred, reduction='none')
```

```r
y_true <- matrix(c(1, 2, 3, 4, -1, 2), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(2, 0, 1, 2, 1, -2), nrow = 3, byrow = TRUE)
rustscore::torchmetrics_cosine_similarity(y_true = y_true, y_pred = y_pred, reduction = "none")
```

Expected result is `[0.44721359, 0.98386991, -1]`.

### torchmetrics_r2_score

Calculate one minus residual sum of squares over centered reference sum of squares. With absolute tolerance 1e-4, return one for negligible residuals and zero for negligible reference variance with larger residuals. Adjusted R² uses the supplied predictor count when it is less than the row count minus one, otherwise it returns standard R². Select uniform_average, raw_values, or variance_weighted.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msubsup><mi>R</mi><mi>j</mi><mn>2</mn></msubsup><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mrow><mi>i</mi><mi>j</mi></mrow></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02212;</mo><msub><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>j</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></mfrac></mrow></math></div>

`torchmetrics_r2_score(y_true, y_pred, *, adjusted=0, multioutput='uniform_average')`

```python
y_true = [[1, 4], [3, -2], [8, -5]]
y_pred = [[2, 3], [2, 0], [10, -4]]
rustscore.torchmetrics_r2_score(y_true=y_true, y_pred=y_pred, adjusted=1)
```

```r
y_true <- matrix(c(1, 4, 3, -2, 8, -5), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(2, 3, 2, 0, 10, -4), nrow = 3, byrow = TRUE)
rustscore::torchmetrics_r2_score(y_true = y_true, y_pred = y_pred, adjusted = 1)
```

Expected result is `0.62637363`.

### torchmetrics_explained_variance

Subtract the population residual variance divided by population reference variance from one. Return one for zero residual variance and zero for a constant reference with varying residuals. For multioutput inputs, use uniform_average, raw_values, or variance_weighted.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">V</mi></mrow><mi>j</mi></msub><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><mo>Var</mo><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><mo>Var</mo><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`torchmetrics_explained_variance(y_true, y_pred, *, multioutput='uniform_average')`

```python
y_true = [[1, 4], [3, -2], [8, -5]]
y_pred = [[2, 3], [2, 0], [10, -4]]
rustscore.torchmetrics_explained_variance(y_true=y_true, y_pred=y_pred, multioutput='variance_weighted')
```

```r
y_true <- matrix(c(1, 4, 3, -2, 8, -5), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(2, 3, 2, 0, 10, -4), nrow = 3, byrow = TRUE)
rustscore::torchmetrics_explained_variance(y_true = y_true, y_pred = y_pred, multioutput = "variance_weighted")
```

Expected result is `0.8627451`.

### tweedie_deviance_score

Average the per-element Tweedie unit deviance. Use power=0 for squared error, 1 for Poisson deviance, and 2 for Gamma deviance. Predictions must be positive for nonzero powers. References must be nonnegative from power=1 and strictly positive from power=2. Powers between zero and one are undefined.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>D</mi><mi>p</mi></msub><mo>&#x0003D;</mo><mn>2</mn><mspace width="0.167em" /><msub><mo>mean</mo><mi>i</mi></msub><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mfrac><mrow><mo>max</mo><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002C;</mo><mn>0</mn><msup><mo stretchy="false">&#x00029;</mo><mrow><mn>2</mn><mo>&#x02212;</mo><mi>p</mi></mrow></msup></mrow><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x02212;</mo><mfrac><mrow><msub><mi>y</mi><mi>i</mi></msub><msubsup><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi><mrow><mn>1</mn><mo>&#x02212;</mo><mi>p</mi></mrow></msubsup></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>p</mi></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><msubsup><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi><mrow><mn>2</mn><mo>&#x02212;</mo><mi>p</mi></mrow></msubsup></mrow><mrow><mn>2</mn><mo>&#x02212;</mo><mi>p</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">]</mo></mrow><mo>&#x0002C;</mo><mspace width="1em" /><mi>p</mi><mo>&#x02209;</mo><mo stretchy="false">&#x0007B;</mo><mn>0</mn><mo>&#x0002C;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>2</mn><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`tweedie_deviance_score(y_true, y_pred, *, power=0.0)`

```python
y_true = [0, 2, 4]
y_pred = [1, 3, 2]
rustscore.tweedie_deviance_score(y_true=y_true, y_pred=y_pred, power=1.5)
```

```r
y_true <- c(0, 2, 4)
y_pred <- c(1, 3, 2)
rustscore::tweedie_deviance_score(y_true = y_true, y_pred = y_pred, power = 1.5)
```

Expected result is `1.7346199`.

### evaluate_mae

Use the float32 storage convention of Evaluate's float feature, then compute the sample-weighted mean absolute error for each output. Return raw values, a uniform mean, or a weighted mean across outputs.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>L</mi><mi>j</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mo>&#x0007C;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0007C;</mo></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`evaluate_mae(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average')`

```python
y_true = [[0, 0], [0, 0]]
y_pred = [[1, 3], [1, 3]]
multioutput = [3, 1]
rustscore.evaluate_mae(y_true=y_true, y_pred=y_pred, multioutput=multioutput)
```

```r
y_true <- matrix(c(0, 0, 0, 0), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(1, 3, 1, 3), nrow = 2, byrow = TRUE)
multioutput <- c(3, 1)
rustscore::evaluate_mae(y_true = y_true, y_pred = y_pred, multioutput = multioutput)
```

Expected result is `1.5`.

### evaluate_mse

Use the float32 storage convention of Evaluate's float feature. Calculate a sample-weighted squared error for each output. With squared=False, take each output's square root before applying the requested output aggregation.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>L</mi><mi>j</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mrow><mi>i</mi><mi>j</mi></mrow></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mi>j</mi></msub><mo>&#x0003D;</mo><msqrt><mrow><msub><mi>L</mi><mi>j</mi></msub></mrow></msqrt></mrow></math></div>

`evaluate_mse(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average', squared=True)`

```python
y_true = [[0, 0], [0, 0]]
y_pred = [[1, 3], [1, 3]]
rustscore.evaluate_mse(y_true=y_true, y_pred=y_pred, squared=False)
```

```r
y_true <- matrix(c(0, 0, 0, 0), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(1, 3, 1, 3), nrow = 2, byrow = TRUE)
rustscore::evaluate_mse(y_true = y_true, y_pred = y_pred, squared = FALSE)
```

Expected result is `2`.

### sklearn_mean_absolute_error

Average absolute residuals within each output, with optional sample weights. Report the uniform mean by default, one result per output with raw_values, or a weighted mean using numeric multioutput weights.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">E</mi></mrow><mi>j</mi></msub><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>w</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>j</mi></msub><mo stretchy="false">&#x0007C;</mo></mrow></math></div>

`sklearn_mean_absolute_error(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average')`

```python
y_true = [[0, 4], [1, -0.5], [3, 2], [5, 8]]
y_pred = [[1, 2], [2, -0.25], [7, 0], [9, 7]]
sample_weight = [0, 2, 1, 4]
multioutput = [1, 3]
rustscore.sklearn_mean_absolute_error(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight, multioutput=multioutput)
```

```r
y_true <- matrix(c(0, 4, 1, -0.5, 3, 2, 5, 8), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(1, 2, 2, -0.25, 7, 0, 9, 7), nrow = 4, byrow = TRUE)
sample_weight <- c(0, 2, 1, 4)
multioutput <- c(1, 3)
rustscore::sklearn_mean_absolute_error(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight, multioutput = multioutput)
```

Expected result is `1.4821429`.

### sklearn_mean_squared_error

Average squared residuals within each output, then apply multioutput. Use raw_values to inspect each output or pass numeric output weights for a weighted average.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mi>j</mi></msub><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>w</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>j</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></math></div>

`sklearn_mean_squared_error(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average')`

```python
y_true = [[0, 4], [1, -0.5], [3, 2], [5, 8]]
y_pred = [[1, 2], [2, -0.25], [7, 0], [9, 7]]
sample_weight = [0, 2, 1, 4]
rustscore.sklearn_mean_squared_error(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight, multioutput='raw_values')
```

```r
y_true <- matrix(c(0, 4, 1, -0.5, 3, 2, 5, 8), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(1, 2, 2, -0.25, 7, 0, 9, 7), nrow = 4, byrow = TRUE)
sample_weight <- c(0, 2, 1, 4)
rustscore::sklearn_mean_squared_error(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight, multioutput = "raw_values")
```

Expected result is `[11.714286, 1.1607143]`.

### sklearn_root_mean_squared_error

Compute RMSE independently for each output, then aggregate using multioutput. The default averages the output RMSEs.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><msub><mo>reduce</mo><mi>j</mi></msub><msqrt><mrow><msub><mo>mean</mo><mi>w</mi></msub><mo stretchy="false">[</mo><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>j</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup><mo stretchy="false">]</mo></mrow></msqrt></mrow></math></div>

`sklearn_root_mean_squared_error(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average')`

```python
y_true = [[0, 4], [1, -0.5], [3, 2], [5, 8]]
y_pred = [[1, 2], [2, -0.25], [7, 0], [9, 7]]
sample_weight = [0, 2, 1, 4]
rustscore.sklearn_root_mean_squared_error(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight)
```

```r
y_true <- matrix(c(0, 4, 1, -0.5, 3, 2, 5, 8), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(1, 2, 2, -0.25, 7, 0, 9, 7), nrow = 4, byrow = TRUE)
sample_weight <- c(0, 2, 1, 4)
rustscore::sklearn_root_mean_squared_error(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight)
```

Expected result is `2.2499892`.

### sklearn_mean_absolute_percentage_error

Divide each absolute residual by the larger of the absolute reference and float64 epsilon. Average within outputs, then reduce according to multioutput. Report ratios in units of one.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">E</mi></mrow><mi>j</mi></msub><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>w</mi></msub><mfrac><mrow><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>j</mi></msub><mo stretchy="false">&#x0007C;</mo></mrow><mrow><mo>max</mo><mo stretchy="false">&#x00028;</mo><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>j</mi></msub><mo stretchy="false">&#x0007C;</mo><mo>&#x0002C;</mo><msub><mi>&#x003F5;</mi><mrow><mn>64</mn></mrow></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`sklearn_mean_absolute_percentage_error(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average')`

```python
y_true = [0, -2, 3]
y_pred = [1, -1, 2]
rustscore.sklearn_mean_absolute_percentage_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, -2, 3)
y_pred <- c(1, -1, 2)
rustscore::sklearn_mean_absolute_percentage_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `1.5011999e+15`.

### sklearn_mean_squared_log_error

Apply log1p to each target and prediction and then compute mean squared error by output. Every input must be greater than −1.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">L</mi><mi mathvariant="normal">E</mi></mrow><mi>j</mi></msub><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>w</mi></msub><mo stretchy="false">[</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msub><mi>y</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><msup><mo stretchy="false">]</mo><mn>2</mn></msup></mrow></math></div>

`sklearn_mean_squared_log_error(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average')`

```python
y_true = [[0, 4], [1, -0.5], [3, 2], [5, 8]]
y_pred = [[1, 2], [2, -0.25], [7, 0], [9, 7]]
sample_weight = [0, 2, 1, 4]
multioutput = [1, 3]
rustscore.sklearn_mean_squared_log_error(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight, multioutput=multioutput)
```

```r
y_true <- matrix(c(0, 4, 1, -0.5, 3, 2, 5, 8), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(1, 2, 2, -0.25, 7, 0, 9, 7), nrow = 4, byrow = TRUE)
sample_weight <- c(0, 2, 1, 4)
multioutput <- c(1, 3)
rustscore::sklearn_mean_squared_log_error(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight, multioutput = multioutput)
```

Expected result is `0.23667003`.

### sklearn_root_mean_squared_log_error

Apply log1p to every target and prediction, compute RMSLE independently by output, then apply multioutput. Every input must be greater than −1.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">L</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><msub><mo>reduce</mo><mi>j</mi></msub><msqrt><mrow><msub><mo>mean</mo><mi>w</mi></msub><mo stretchy="false">[</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msub><mi>y</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><msup><mo stretchy="false">]</mo><mn>2</mn></msup></mrow></msqrt></mrow></math></div>

`sklearn_root_mean_squared_log_error(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average')`

```python
y_true = [[0, 4], [1, -0.5], [3, 2], [5, 8]]
y_pred = [[1, 2], [2, -0.25], [7, 0], [9, 7]]
sample_weight = [0, 2, 1, 4]
multioutput = [1, 3]
rustscore.sklearn_root_mean_squared_log_error(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight, multioutput=multioutput)
```

```r
y_true <- matrix(c(0, 4, 1, -0.5, 3, 2, 5, 8), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(1, 2, 2, -0.25, 7, 0, 9, 7), nrow = 4, byrow = TRUE)
sample_weight <- c(0, 2, 1, 4)
multioutput <- c(1, 3)
rustscore::sklearn_root_mean_squared_log_error(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight, multioutput = multioutput)
```

Expected result is `0.48621309`.

### sklearn_median_absolute_error

Take the median absolute residual in each output and then apply multioutput. With sample weights, use the averaged inverse weighted CDF at the median.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">d</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">E</mi></mrow><mi>j</mi></msub><mo>&#x0003D;</mo><msub><mi>Q</mi><mrow><mn>0.5</mn><mo>&#x0002C;</mo><mi>w</mi></mrow></msub><mo stretchy="false">&#x00028;</mo><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>j</mi></msub><mo stretchy="false">&#x0007C;</mo><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`sklearn_median_absolute_error(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average')`

```python
y_true = [[0, 4], [1, -0.5], [3, 2], [5, 8]]
y_pred = [[1, 2], [2, -0.25], [7, 0], [9, 7]]
sample_weight = [0, 2, 1, 4]
rustscore.sklearn_median_absolute_error(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight, multioutput='raw_values')
```

```r
y_true <- matrix(c(0, 4, 1, -0.5, 3, 2, 5, 8), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(1, 2, 2, -0.25, 7, 0, 9, 7), nrow = 4, byrow = TRUE)
sample_weight <- c(0, 2, 1, 4)
rustscore::sklearn_median_absolute_error(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight, multioutput = "raw_values")
```

Expected result is `[4, 1]`.

### sklearn_r2_score

Compare each output's squared error with its mean-reference baseline. With force_finite=True, constant references score one when errors are zero and zero otherwise. With force_finite=False, the standard ratio can yield NaN or negative infinity. Variance weighting uses reference variance and falls back to equal weighting when all reference variances vanish. Fewer than two rows return scalar NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msubsup><mi>R</mi><mi>j</mi><mn>2</mn></msubsup><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mrow><mi>i</mi><mi>j</mi></mrow></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02212;</mo><msub><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><mrow><mi>w</mi><mo>&#x0002C;</mo><mi>j</mi></mrow></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></mfrac></mrow></math></div>

`sklearn_r2_score(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average', force_finite=True)`

```python
y_true = [[4, 0, 1], [4, 1, 1], [4, 2, 1]]
y_pred = [[4, 0.5, 2], [4, 1, 2], [4, 3, 2]]
sample_weight = [1, 2, 3]
rustscore.sklearn_r2_score(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight, multioutput='raw_values', force_finite=False)
```

```r
y_true <- matrix(c(4, 0, 1, 4, 1, 1, 4, 2, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(4, 0.5, 2, 4, 1, 2, 4, 3, 2), nrow = 3, byrow = TRUE)
sample_weight <- c(1, 2, 3)
rustscore::sklearn_r2_score(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight, multioutput = "raw_values", force_finite = FALSE)
```

Expected result is `[NaN, 0.025, -Infinity]`.

### sklearn_explained_variance_score

Subtract the ratio of residual variance to reference variance from one. With force_finite=True, constant references score one for constant residuals and zero otherwise. Variance weighting uses reference variance and falls back to equal weighting when all reference variances vanish.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">V</mi></mrow><mi>j</mi></msub><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><msub><mo>Var</mo><mi>w</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mo>Var</mo><mi>w</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`sklearn_explained_variance_score(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average', force_finite=True)`

```python
y_true = [[4, 0, 1], [4, 1, 1], [4, 2, 1]]
y_pred = [[4, 0.5, 2], [4, 1, 2], [4, 3, 2]]
sample_weight = [1, 2, 3]
rustscore.sklearn_explained_variance_score(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight, multioutput='raw_values')
```

```r
y_true <- matrix(c(4, 0, 1, 4, 1, 1, 4, 2, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(4, 0.5, 2, 4, 1, 2, 4, 3, 2), nrow = 3, byrow = TRUE)
sample_weight <- c(1, 2, 3)
rustscore::sklearn_explained_variance_score(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight, multioutput = "raw_values")
```

Expected result is `[1, 0.6375, 1]`.

### sklearn_mean_tweedie_deviance

For power zero use mean squared error, for one use Poisson deviance, and for two use Gamma deviance. Nonzero powers require positive predictions. Powers from one require nonnegative reference values, becoming strictly positive from power two. Powers strictly between zero and one are undefined.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>D</mi><mi>p</mi></msub><mo>&#x0003D;</mo><mn>2</mn><mspace width="0.167em" /><msub><mo>mean</mo><mi>w</mi></msub><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mfrac><mrow><msup><mi>y</mi><mrow><mn>2</mn><mo>&#x02212;</mo><mi>p</mi></mrow></msup></mrow><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x02212;</mo><mfrac><mrow><mi>y</mi><msup><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mrow><mn>1</mn><mo>&#x02212;</mo><mi>p</mi></mrow></msup></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>p</mi></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><msup><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mrow><mn>2</mn><mo>&#x02212;</mo><mi>p</mi></mrow></msup></mrow><mrow><mn>2</mn><mo>&#x02212;</mo><mi>p</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">]</mo></mrow><mspace width="1em" /><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0003C;</mo><mi>p</mi><mo>&#x0003C;</mo><mn>2</mn><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`sklearn_mean_tweedie_deviance(y_true, y_pred, *, sample_weight=None, power=0)`

```python
y_true = [0, 2, 4]
y_pred = [1, 3, 2]
sample_weight = [1, 2, 3]
rustscore.sklearn_mean_tweedie_deviance(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight, power=1.5)
```

```r
y_true <- c(0, 2, 4)
y_pred <- c(1, 3, 2)
sample_weight <- c(1, 2, 3)
rustscore::sklearn_mean_tweedie_deviance(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight, power = 1.5)
```

Expected result is `1.2297137`.

### sklearn_max_error

Return the greatest absolute difference between corresponding targets and predictions. Accept a vector or a single-column matrix.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><msub><mo>max</mo><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo></mrow></math></div>

`sklearn_max_error(y_true, y_pred)`

```python
y_true = [1, 2, 9]
y_pred = [2, 3, 5]
rustscore.sklearn_max_error(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 9)
y_pred <- c(2, 3, 5)
rustscore::sklearn_max_error(y_true = y_true, y_pred = y_pred)
```

Expected result is `4`.

### sklearn_mean_pinball_loss

Weight positive residuals by alpha and negative absolute residuals by one minus alpha. Alpha must be in [0, 1]. Average across observations with sample weights, then reduce across outputs using multioutput.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>L</mi><mrow><mi>&#x003B1;</mi><mo>&#x0002C;</mo><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>w</mi></msub><mo>max</mo><mo stretchy="false">&#x00028;</mo><mi>&#x003B1;</mi><msub><mi>e</mi><mi>j</mi></msub><mo>&#x0002C;</mo><mo stretchy="false">&#x00028;</mo><mi>&#x003B1;</mi><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo><msub><mi>e</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>e</mi><mi>j</mi></msub><mo>&#x0003D;</mo><msub><mi>y</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>j</mi></msub></mrow></math></div>

`sklearn_mean_pinball_loss(y_true, y_pred, *, sample_weight=None, alpha=0.5, multioutput='uniform_average')`

```python
y_true = [[0, 4], [1, -0.5], [3, 2], [5, 8]]
y_pred = [[1, 2], [2, -0.25], [7, 0], [9, 7]]
sample_weight = [0, 2, 1, 4]
rustscore.sklearn_mean_pinball_loss(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight, alpha=0.35, multioutput='raw_values')
```

```r
y_true <- matrix(c(0, 4, 1, -0.5, 3, 2, 5, 8), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(1, 2, 2, -0.25, 7, 0, 9, 7), nrow = 4, byrow = TRUE)
sample_weight <- c(0, 2, 1, 4)
rustscore::sklearn_mean_pinball_loss(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight, alpha = 0.35, multioutput = "raw_values")
```

Expected result is `[2.0428571, 0.34642857]`.

### evaluate_mape

Convert inputs through Evaluate's float32 storage. Divide each absolute error by the maximum of the absolute target and float64 machine epsilon. Return a relative fraction. Use sample_weight for observation weights. The multioutput option accepts raw_values, uniform_average, or an array of output weights on multi-output data.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>L</mi><mi>j</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mfrac><mrow><mo>&#x0007C;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0007C;</mo></mrow><mrow><mo>max</mo><mo stretchy="false">&#x00028;</mo><mo>&#x0007C;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0007C;</mo><mo>&#x0002C;</mo><msub><mi>&#x003B5;</mi><mrow><mn>64</mn></mrow></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`evaluate_mape(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average')`

```python
y_true = [3, -0.5, 2, 7]
y_pred = [2.5, 0, 2, 8]
rustscore.evaluate_mape(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(3, -0.5, 2, 7)
y_pred <- c(2.5, 0, 2, 8)
rustscore::evaluate_mape(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.32738095`.

### evaluate_r_squared

Convert paired vectors through Evaluate's float32 storage. Subtract residual sum of squares divided by total target sum of squares from one. Round to three decimal places. Constant reference vectors yield NaN for a perfect fit or negative infinity otherwise.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msup><mi>R</mi><mn>2</mn></msup><mo>&#x0003D;</mo><msub><mo>round</mo><mn>3</mn></msub><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`evaluate_r_squared(y_true, y_pred)`

```python
y_true = [0.9, 2.1, 3.2, 3.8]
y_pred = [1, 2, 3, 4]
rustscore.evaluate_r_squared(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0.9, 2.1, 3.2, 3.8)
y_pred <- c(1, 2, 3, 4)
rustscore::evaluate_r_squared(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.98`.

### yardstick_mae

Average the absolute residuals. Weights are nonnegative and optional. With na_rm=True, omit rows with missing truth, estimate, or case weight. With na_rm=False, a missing value returns NaN. Zero case weights contribute no loss.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>MAE</mo><mi>w</mi></msub><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mi>w</mi><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><mo>&#x0002F;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mi>w</mi><mi>i</mi></msub></mrow></math></div>

`yardstick_mae(truth, estimate, *, na_rm=True, case_weights=None)`

```python
truth = [5, 10]
estimate = [4, 6]
rustscore.yardstick_mae(truth=truth, estimate=estimate)
```

```r
truth <- c(5, 10)
estimate <- c(4, 6)
rustscore::yardstick_mae(truth = truth, estimate = estimate)
```

Expected result is `2.5`.

### yardstick_mse

Average the squared residuals. Weights are nonnegative and optional. With na_rm=True, omit rows with missing truth, estimate, or case weight. With na_rm=False, a missing value returns NaN. Zero case weights contribute no loss.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>MSE</mo><mi>w</mi></msub><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mi>w</mi><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup><mo>&#x0002F;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mi>w</mi><mi>i</mi></msub></mrow></math></div>

`yardstick_mse(truth, estimate, *, na_rm=True, case_weights=None)`

```python
truth = [5, 10]
estimate = [4, 6]
rustscore.yardstick_mse(truth=truth, estimate=estimate)
```

```r
truth <- c(5, 10)
estimate <- c(4, 6)
rustscore::yardstick_mse(truth = truth, estimate = estimate)
```

Expected result is `8.5`.

### yardstick_rmse

Take the square root after averaging squared residuals. Weights are nonnegative and optional. With na_rm=True, omit rows with missing truth, estimate, or case weight. With na_rm=False, a missing value returns NaN. Zero case weights contribute no loss.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>RMSE</mo><mi>w</mi></msub><mo>&#x0003D;</mo><msqrt><mrow><msub><mo>MSE</mo><mi>w</mi></msub></mrow></msqrt></mrow></math></div>

`yardstick_rmse(truth, estimate, *, na_rm=True, case_weights=None)`

```python
truth = [5, 10]
estimate = [4, 6]
rustscore.yardstick_rmse(truth=truth, estimate=estimate)
```

```r
truth <- c(5, 10)
estimate <- c(4, 6)
rustscore::yardstick_rmse(truth = truth, estimate = estimate)
```

Expected result is `2.9154759`.

### yardstick_mape

Average absolute relative errors and multiply by 100. Zero truth uses IEEE division. Weights are nonnegative and optional. With na_rm=True, omit rows with missing truth, estimate, or case weight. With na_rm=False, a missing value returns NaN. Zero case weights contribute no loss.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>MAPE</mo><mi>w</mi></msub><mo>&#x0003D;</mo><mn>100</mn><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mi>w</mi><mi>i</mi></msub><mrow><mo stretchy="true" fence="true" form="prefix">&#x0007C;</mo><mfrac><mrow><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub></mrow><mrow><msub><mi>y</mi><mi>i</mi></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x0007C;</mo></mrow><mo>&#x0002F;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mi>w</mi><mi>i</mi></msub></mrow></math></div>

`yardstick_mape(truth, estimate, *, na_rm=True, case_weights=None)`

```python
truth = [5, 10]
estimate = [4, 6]
rustscore.yardstick_mape(truth=truth, estimate=estimate)
```

```r
truth <- c(5, 10)
estimate <- c(4, 6)
rustscore::yardstick_mape(truth = truth, estimate = estimate)
```

Expected result is `30`.

### yardstick_msd

Average truth minus estimate. Weights are nonnegative and optional. With na_rm=True, omit rows with missing truth, estimate, or case weight. With na_rm=False, a missing value returns NaN. Zero case weights contribute no loss.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>MSD</mo><mi>w</mi></msub><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mi>w</mi><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002F;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mi>w</mi><mi>i</mi></msub></mrow></math></div>

`yardstick_msd(truth, estimate, *, na_rm=True, case_weights=None)`

```python
truth = [5, 10]
estimate = [4, 6]
rustscore.yardstick_msd(truth=truth, estimate=estimate)
```

```r
truth <- c(5, 10)
estimate <- c(4, 6)
rustscore::yardstick_msd(truth = truth, estimate = estimate)
```

Expected result is `2.5`.

### yardstick_huber_loss

Take the weighted mean of the Huber cost. Delta zero is allowed. Weights are nonnegative and optional. With na_rm=True, omit rows with missing truth, estimate, or case weight. With na_rm=False, a missing value returns NaN. Zero case weights contribute no loss.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>L</mi><mi>&#x003B4;</mi></msub><mo stretchy="false">&#x00028;</mo><mi>e</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x0007B;</mo><mtable><mtr><mtd columnalign="left"><msup><mi>e</mi><mn>2</mn></msup><mo>&#x0002F;</mo><mn>2</mn></mtd><mtd columnalign="left"><mo stretchy="false">&#x0007C;</mo><mi>e</mi><mo stretchy="false">&#x0007C;</mo><mo>&#x02264;</mo><mi>&#x003B4;</mi></mtd></mtr><mtr><mtd columnalign="left"><mi>&#x003B4;</mi><mo stretchy="false">&#x00028;</mo><mo stretchy="false">&#x0007C;</mo><mi>e</mi><mo stretchy="false">&#x0007C;</mo><mo>&#x02212;</mo><mi>&#x003B4;</mi><mo>&#x0002F;</mo><mn>2</mn><mo stretchy="false">&#x00029;</mo></mtd><mtd columnalign="left"><mo stretchy="false">&#x0007C;</mo><mi>e</mi><mo stretchy="false">&#x0007C;</mo><mo>&#x0003E;</mo><mi>&#x003B4;</mi></mtd></mtr></mtable></mrow></mrow></math></div>

`yardstick_huber_loss(truth, estimate, *, delta=1.0, na_rm=True, case_weights=None)`

```python
truth = [5, 10]
estimate = [4, 6]
rustscore.yardstick_huber_loss(truth=truth, estimate=estimate)
```

```r
truth <- c(5, 10)
estimate <- c(4, 6)
rustscore::yardstick_huber_loss(truth = truth, estimate = estimate)
```

Expected result is `2`.

### yardstick_mase

Scale each residual by mae_train when supplied. Otherwise compute the unweighted mean absolute difference at lag m on complete truth values. Zero scale uses IEEE division. Weights are nonnegative and optional. With na_rm=True, omit rows with missing truth, estimate, or case weight. With na_rm=False, a missing value returns NaN. Zero case weights contribute no loss.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>MASE</mo><mo>&#x0003D;</mo><msub><mo>MAE</mo><mi>w</mi></msub><mo minsize="2.047em" maxsize="2.047em">/</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mi>m</mi><mo>&#x0002B;</mo><mn>1</mn></mrow><mi>n</mi></msubsup><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mrow><mi>i</mi><mo>&#x02212;</mo><mi>m</mi></mrow></msub><mo stretchy="false">&#x0007C;</mo></mrow><mrow><mi>n</mi><mo>&#x02212;</mo><mi>m</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`yardstick_mase(truth, estimate, *, m=1, mae_train=None, na_rm=True, case_weights=None)`

```python
truth = [5, 10]
estimate = [4, 6]
rustscore.yardstick_mase(truth=truth, estimate=estimate)
```

```r
truth <- c(5, 10)
estimate <- c(4, 6)
rustscore::yardstick_mase(truth = truth, estimate = estimate)
```

Expected result is `0.5`.

### yardstick_rsq_trad

Compare weighted residual variation to weighted reference variation. A constant reference produces NaN or negative infinity. Weights are nonnegative and optional. With na_rm=True, omit rows with missing truth, estimate, or case weight. With na_rm=False, a missing value returns NaN. Zero case weights contribute no loss.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msubsup><mi>R</mi><mi>w</mi><mn>2</mn></msubsup><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>w</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></mfrac></mrow></math></div>

`yardstick_rsq_trad(truth, estimate, *, na_rm=True, case_weights=None)`

```python
truth = [5, 10]
estimate = [4, 6]
rustscore.yardstick_rsq_trad(truth=truth, estimate=estimate)
```

```r
truth <- c(5, 10)
estimate <- c(4, 6)
rustscore::yardstick_rsq_trad(truth = truth, estimate = estimate)
```

Expected result is `-0.36`.

### evaluate_pearsonr

Convert vectors through Evaluate's float32 storage before calculating Pearson correlation. Set return_pvalue=True to return [correlation, p-value] using the exact beta null distribution. Two nonconstant samples give p-value one. Constant data or nonfinite inputs return NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>r</mi><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x02212;</mo><mover><mrow><mi>x</mi></mrow><mo stretchy="true">&#x000AF;</mo></mover><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><mover><mrow><mi>y</mi></mrow><mo stretchy="true">&#x000AF;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow><mrow><msqrt><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x02212;</mo><mover><mrow><mi>x</mi></mrow><mo stretchy="true">&#x000AF;</mo></mover><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><mover><mrow><mi>y</mi></mrow><mo stretchy="true">&#x000AF;</mo></mover><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></msqrt></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>p</mi><mo>&#x0003D;</mo><msub><mi>I</mi><mrow><mn>1</mn><mo>&#x02212;</mo><msup><mi>r</mi><mn>2</mn></msup></mrow></msub><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mi>N</mi><mo>&#x02212;</mo><mn>2</mn></mrow><mrow><mn>2</mn></mrow></mfrac><mo>&#x0002C;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`evaluate_pearsonr(y_true, y_pred, *, return_pvalue=False)`

```python
y_true = [1, 2, 3]
y_pred = [1, 3, 2]
rustscore.evaluate_pearsonr(y_true=y_true, y_pred=y_pred, return_pvalue=True)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 3, 2)
rustscore::evaluate_pearsonr(y_true = y_true, y_pred = y_pred, return_pvalue = TRUE)
```

Expected result is `[0.5, 0.66666667]`.

### evaluate_spearmanr

Convert vectors through Evaluate's float32 storage, rank each independently and assign average ranks to ties. Calculate Pearson correlation of ranks. Set return_pvalue=True to return [correlation, p-value] with the usual Student t approximation. For two observations the p-value is NaN. Infinities participate in ranking and NaNs propagate.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x003C1;</mi><mo>&#x0003D;</mo><mrow><mi mathvariant="normal">c</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">r</mi></mrow><mo stretchy="false">&#x00028;</mo><mo>rank</mo><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mo>rank</mo><mo stretchy="false">&#x00028;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="1em" /><mi>p</mi><mo>&#x0003D;</mo><msub><mi>I</mi><mrow><mn>1</mn><mo>&#x02212;</mo><msup><mi>&#x003C1;</mi><mn>2</mn></msup></mrow></msub><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mi>N</mi><mo>&#x02212;</mo><mn>2</mn></mrow><mrow><mn>2</mn></mrow></mfrac><mo>&#x0002C;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`evaluate_spearmanr(y_true, y_pred, *, return_pvalue=False)`

```python
y_true = [1, 2, 3]
y_pred = [1, 3, 2]
rustscore.evaluate_spearmanr(y_true=y_true, y_pred=y_pred, return_pvalue=True)
```

```r
y_true <- c(1, 2, 3)
y_pred <- c(1, 3, 2)
rustscore::evaluate_spearmanr(y_true = y_true, y_pred = y_pred, return_pvalue = TRUE)
```

Expected result is `[0.5, 0.66666667]`.

### torchmetrics_pearson_corrcoef

Compute centered sample moments per output. Normalize each variance by the squared maximum absolute centered deviation and divide the covariance by the product of those deviations. Return NaN when a normalized variance is below the square root of float64 machine epsilon or when a normalized moment is nonfinite. Otherwise divide the normalized covariance by the geometric mean of the normalized variances and clamp to [-1, 1]. Single-output inputs return a scalar, including one-column matrices.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>r</mi><mo>&#x0003D;</mo><mfrac><mrow><mo>Cov</mo><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mi>&#x003C3;</mi><mi>x</mi></msub><msub><mi>&#x003C3;</mi><mi>y</mi></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mfrac><mrow><msubsup><mi>&#x003C3;</mi><mi>x</mi><mn>2</mn></msubsup></mrow><mrow><msub><mo>max</mo><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x02212;</mo><mover><mi>x</mi><mo stretchy="true">&#x000AF;</mo></mover><msup><mo stretchy="false">&#x0007C;</mo><mn>2</mn></msup></mrow></mfrac><mo>&#x0002C;</mo><mfrac><mrow><msubsup><mi>&#x003C3;</mi><mi>y</mi><mn>2</mn></msubsup></mrow><mrow><msub><mo>max</mo><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><msup><mo stretchy="false">&#x0007C;</mo><mn>2</mn></msup></mrow></mfrac><mo>&#x02265;</mo><msqrt><mrow><msub><mi>&#x003F5;</mi><mrow><mn>64</mn></mrow></msub></mrow></msqrt></mrow></math></div>

`torchmetrics_pearson_corrcoef(y_true, y_pred)`

```python
y_true = [1, 2, 2, 4]
y_pred = [3, 4, 1, 2]
rustscore.torchmetrics_pearson_corrcoef(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 2, 4)
y_pred <- c(3, 4, 1, 2)
rustscore::torchmetrics_pearson_corrcoef(y_true = y_true, y_pred = y_pred)
```

Expected result is `-0.30779351`.

### torchmetrics_spearman_corrcoef

Replace observations by their ranks, averaging ties, and calculate the population covariance and standard deviations of the ranks in float64. Divide the covariance by the product of standard deviations plus 10^-6 and clamp to [-1, 1]. A constant input produces zero. A vector returns a scalar. A matrix returns one coefficient per column, including a length-one vector for a one-column matrix.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>r</mi><mi>s</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>Cov</mo><mrow><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">p</mi></mrow></mrow></msub><mo stretchy="false">&#x00028;</mo><msub><mi>R</mi><mi>x</mi></msub><mo>&#x0002C;</mo><msub><mi>R</mi><mi>y</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mi>&#x003C3;</mi><mrow><msub><mi>R</mi><mi>x</mi></msub></mrow></msub><msub><mi>&#x003C3;</mi><mrow><msub><mi>R</mi><mi>y</mi></msub></mrow></msub><mo>&#x0002B;</mo><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>6</mn></mrow></msup></mrow></mfrac></mrow></math></div>

`torchmetrics_spearman_corrcoef(y_true, y_pred)`

```python
y_true = [[1], [2], [2], [4]]
y_pred = [[3], [4], [1], [2]]
rustscore.torchmetrics_spearman_corrcoef(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- matrix(c(1, 2, 2, 4), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(3, 4, 1, 2), nrow = 4, byrow = TRUE)
rustscore::torchmetrics_spearman_corrcoef(y_true = y_true, y_pred = y_pred)
```

Expected result is `[-0.3162275]`.

### torchmetrics_concordance_corrcoef

Multiply the TorchMetrics-style Pearson coefficient by twice the product of the sample standard deviations. Divide by the sum of the two sample variances and the squared difference of the sample means. Return one coefficient per output as a vector, including for a single input vector. Undefined Pearson coefficients propagate as NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>&#x003C1;</mi><mi>c</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mi>r</mi><mspace width="0.167em" /><msub><mi>&#x003C3;</mi><mi>x</mi></msub><msub><mi>&#x003C3;</mi><mi>y</mi></msub></mrow><mrow><msubsup><mi>&#x003C3;</mi><mi>x</mi><mn>2</mn></msubsup><mo>&#x0002B;</mo><msubsup><mi>&#x003C3;</mi><mi>y</mi><mn>2</mn></msubsup><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><mover><mi>x</mi><mo stretchy="true">&#x000AF;</mo></mover><mo>&#x02212;</mo><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></mfrac></mrow></math></div>

`torchmetrics_concordance_corrcoef(y_true, y_pred)`

```python
y_true = [1, 2, 2, 4]
y_pred = [3, 4, 1, 2]
rustscore.torchmetrics_concordance_corrcoef(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(1, 2, 2, 4)
y_pred <- c(3, 4, 1, 2)
rustscore::torchmetrics_concordance_corrcoef(y_true = y_true, y_pred = y_pred)
```

Expected result is `[-0.30188679]`.

## Classification

### accuracy_score

Matches divided by the number of observations or total sample weight.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mo>&#x0007C;</mo><msub><mi mathvariant="script">C</mi><mrow><mrow><mi mathvariant="normal">t</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">e</mi></mrow></mrow></msub><mo>&#x0007C;</mo></mrow></mfrac><munder><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x02208;</mo><msub><mi mathvariant="script">C</mi><mrow><mrow><mi mathvariant="normal">t</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">e</mi></mrow></mrow></msub></mrow></munder><mfrac><mrow><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mi>c</mi></msub></mrow><mrow><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mi>c</mi></msub><mo>&#x0002B;</mo><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow><mi>c</mi></msub></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>K</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>K</mi></mrow></munderover><mfrac><mrow><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mi>c</mi></msub><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">N</mi></mrow><mi>c</mi></msub><mo>&#x02212;</mo><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mi>c</mi></msub><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow><mi>c</mi></msub></mrow><mrow><msqrt><mrow><mo stretchy="false">&#x00028;</mo><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mi>c</mi></msub><mo>&#x0002B;</mo><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mi>c</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mi>c</mi></msub><mo>&#x0002B;</mo><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow><mi>c</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">N</mi></mrow><mi>c</mi></msub><mo>&#x0002B;</mo><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mi>c</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">N</mi></mrow><mi>c</mi></msub><mo>&#x0002B;</mo><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow><mi>c</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></msqrt></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x003BA;</mi><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>p</mi><mi>o</mi></msub><mo>&#x02212;</mo><msub><mi>p</mi><mi>e</mi></msub></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><msub><mi>p</mi><mi>e</mi></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>p</mi><mi>o</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mo>tr</mo><mo stretchy="false">&#x00028;</mo><mi>C</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>n</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>p</mi><mi>e</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>K</mi></mrow></msubsup><msub><mi>C</mi><mrow><mi>c</mi><mo>&#x0002B;</mo></mrow></msub><msub><mi>C</mi><mrow><mo>&#x0002B;</mo><mi>c</mi></mrow></msub></mrow><mrow><msup><mi>n</mi><mn>2</mn></msup></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>F</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mspace width="0.167em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow></mrow><mrow><mn>2</mn><mspace width="0.167em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>C</mi><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><msub><mi>C</mi><mrow><mi>a</mi><mi>b</mi></mrow></msub><msubsup><mo stretchy="false">&#x00029;</mo><mrow><mi>a</mi><mo>&#x0002C;</mo><mi>b</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>K</mi></mrow></msubsup><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>C</mi><mrow><mi>a</mi><mi>b</mi></mrow></msub><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mi>a</mi><mo>&#x0002C;</mo><mtext>&#x000A0;</mtext><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x0003D;</mo><mi>b</mi><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>F</mi><mi>&#x003B2;</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow></mrow><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mspace width="0.167em" /><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi><mi>L</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><munderover><mo>&#x02211;</mo><mrow><mi>&#x02113;</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>L</mi></mrow></munderover><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>&#x02113;</mi></mrow></msub><mo>&#x02260;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mrow><mi>i</mi><mi>&#x02113;</mi></mrow></msub><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>&#x02212;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mi>log</mi><mo>max</mo><mo stretchy="false">&#x0007B;</mo><msub><mi>P</mi><mrow><mi>i</mi><mo>&#x0002C;</mo><msub><mi>y</mi><mi>i</mi></msub></mrow></msub><mo>&#x0002C;</mo><mi>&#x003F5;</mi><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02208;</mo><msub><mo>TopK</mo><mi>k</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>P</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><msub><mi>c</mi><mi>K</mi></msub></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><munderover><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>K</mi></mrow></munderover><msup><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><msub><mi>P</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x02212;</mo><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mi>k</mi><mo stretchy="false">&#x0007D;</mo><mo stretchy="true" fence="true" form="postfix">]</mo></mrow><mn>2</mn></msup><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>c</mi><mi>K</mi></msub><mo>&#x0003D;</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x0007B;</mo><mtable><mtr><mtd columnalign="left"><mstyle displaystyle="false" scriptlevel="0"><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac></mstyle></mtd><mtd columnalign="left"><mi>K</mi><mo>&#x0003D;</mo><mn>2</mn></mtd></mtr><mtr><mtd columnalign="left"><mn>1</mn></mtd><mtd columnalign="left"><mi>K</mi><mo>&#x0003E;</mo><mn>2</mn></mtd></mtr></mtable></mrow></mrow></math></div>

`brier_score_loss(y_true, y_pred, *, pos_label=None, sample_weights=None, labels=None, scale_by_half='auto')`

```python
y_true = [0, 1, 0, 1]
y_pred = [0.5, 0.5, 0.1, 0.9]
sample_weights = [2, 1, 3, 4]
rustscore.brier_score_loss(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(0, 1, 0, 1)
y_pred <- c(0.5, 0.5, 0.1, 0.9)
sample_weights <- c(2, 1, 3, 4)
rustscore::brier_score_loss(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `0.082`.

### roc_auc_score

Trapezoidal area under the ROC curve. Tied positive-negative pairs contribute half credit.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><munderover><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>m</mi></mrow></munderover><mfrac><mrow><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mrow><mi>j</mi></mrow></msub><mo>&#x0002B;</mo><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mrow><mi>j</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub></mrow><mrow><mn>2</mn></mrow></mfrac><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mrow><mi>j</mi></mrow></msub><mo>&#x02212;</mo><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mrow><mi>j</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`roc_auc_score(y_true, y_pred, *, pos_label=None, sample_weights=None, labels=None, average='macro')`

```python
y_true = [0, 1, 0, 1]
y_pred = [0.5, 0.5, 0.1, 0.9]
sample_weights = [2, 1, 3, 4]
rustscore.roc_auc_score(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(0, 1, 0, 1)
y_pred <- c(0.5, 0.5, 0.1, 0.9)
sample_weights <- c(2, 1, 3, 4)
rustscore::roc_auc_score(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `0.96`.

### average_precision_score

Sum of each precision value multiplied by the increase in recall at that threshold.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><munderover><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>m</mi></mrow></munderover><mo stretchy="false">&#x00028;</mo><msub><mi>R</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mi>R</mi><mrow><mi>j</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00029;</mo><msub><mi>P</mi><mi>j</mi></msub><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>t</mi><mn>1</mn></msub><mo>&#x0003E;</mo><mo>&#x022EF;</mo><mo>&#x0003E;</mo><msub><mi>t</mi><mi>m</mi></msub><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>R</mi><mn>0</mn></msub><mo>&#x0003D;</mo><mn>0</mn></mrow></math></div>

`average_precision_score(y_true, y_pred, *, pos_label=None, sample_weights=None, labels=None, average='macro')`

```python
y_true = [0, 1, 0, 1]
y_pred = [0.5, 0.5, 0.1, 0.9]
sample_weights = [2, 1, 3, 4]
rustscore.average_precision_score(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(0, 1, 0, 1)
y_pred <- c(0.5, 0.5, 0.1, 0.9)
sample_weights <- c(2, 1, 3, 4)
rustscore::average_precision_score(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `0.94285714`.

### roc_curve

Returns false positive rate, true positive rate, and descending thresholds in that order.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mi>t</mi><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo>&#x0003D;</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">N</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mi>t</mi><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>t</mi><mn>0</mn></msub><mo>&#x0003D;</mo><mo>&#x0002B;</mo><mo>&#x0221E;</mo></mrow></math></div>

`roc_curve(y_true, y_pred, *, pos_label=None, sample_weights=None)`

```python
y_true = [0, 1, 0, 1]
y_pred = [0.5, 0.5, 0.1, 0.9]
sample_weights = [2, 1, 3, 4]
rustscore.roc_curve(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(0, 1, 0, 1)
y_pred <- c(0.5, 0.5, 0.1, 0.9)
sample_weights <- c(2, 1, 3, 4)
rustscore::roc_curve(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `[[0, 0, 0.4, 1], [0, 0.8, 1, 1], [Infinity, 0.9, 0.5, 0.1]]`.

### precision_recall_curve

Returns precision, recall, and ascending thresholds. The last precision and recall values have no threshold.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>R</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mo stretchy="false">&#x00028;</mo><msub><mi>P</mi><mrow><mrow><mi mathvariant="normal">e</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub><mo>&#x0002C;</mo><msub><mi>R</mi><mrow><mrow><mi mathvariant="normal">e</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>0</mn><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`precision_recall_curve(y_true, y_pred, *, pos_label=None, sample_weights=None)`

```python
y_true = [0, 1, 0, 1]
y_pred = [0.5, 0.5, 0.1, 0.9]
sample_weights = [2, 1, 3, 4]
rustscore.precision_recall_curve(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- c(0, 1, 0, 1)
y_pred <- c(0.5, 0.5, 0.1, 0.9)
sample_weights <- c(2, 1, 3, 4)
rustscore::precision_recall_curve(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `[[0.5, 0.71428571, 1, 1], [1, 1, 0.8, 0], [0.1, 0.5, 0.9]]`.

### expected_calibration_error

Weighted average of the absolute gap between observed accuracy and mean confidence in equal-width bins.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>b</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>B</mi></mrow></munderover><mrow><mo stretchy="true" fence="true" form="prefix">&#x0007C;</mo><msub><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x02208;</mo><msub><mi>I</mi><mi>b</mi></msub></mrow></msub><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x0007D;</mo><mo>&#x02212;</mo><msub><mo>max</mo><mi>k</mi></msub><msub><mi>P</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo stretchy="true" fence="true" form="postfix">]</mo></mrow><mo stretchy="true" fence="true" form="postfix">&#x0007C;</mo></mrow></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mi>:</mi><msub><mi>Y</mi><mi>i</mi></msub><mo>&#x02260;</mo><mo>&#x02205;</mo></mrow></munder><mrow><mo stretchy="true" fence="true" form="prefix">&#x0007C;</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x0007B;</mo><mi>k</mi><mi>:</mi><msub><mi>s</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x02265;</mo><msub><mo>min</mo><mrow><mi>&#x02113;</mi><mo>&#x02208;</mo><msub><mi>Y</mi><mi>i</mi></msub></mrow></msub><msub><mi>s</mi><mrow><mi>i</mi><mi>&#x02113;</mi></mrow></msub><mo stretchy="true" fence="true" form="postfix">&#x0007D;</mo></mrow><mo stretchy="true" fence="true" form="postfix">&#x0007C;</mo></mrow></mrow></math></div>

`coverage_error(y_true, y_pred, *, sample_weights=None)`

```python
y_true = [[1, 0, 1], [0, 1, 0], [0, 0, 0], [1, 1, 1]]
y_pred = [[0.4, 0.4, 0.9], [0.5, 0.2, 0.7], [1, 0, 0], [1, 0, 0]]
sample_weights = [2, 1, 3, 4]
rustscore.coverage_error(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- matrix(c(1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(0.4, 0.4, 0.9, 0.5, 0.2, 0.7, 1, 0, 0, 1, 0, 0), nrow = 4, byrow = TRUE)
sample_weights <- c(2, 1, 3, 4)
rustscore::coverage_error(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `2.1`.

### label_ranking_average_precision_score

Mean fraction of relevant labels at or above the score of each relevant label.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><msub><mi>A</mi><mi>i</mi></msub><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>A</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x0007B;</mo><mtable><mtr><mtd columnalign="left"><mn>1</mn></mtd><mtd columnalign="left"><msub><mi>Y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mo>&#x02205;</mo></mtd></mtr><mtr><mtd columnalign="left"><mfrac><mrow><mn>1</mn></mrow><mrow><mo>&#x0007C;</mo><msub><mi>Y</mi><mi>i</mi></msub><mo>&#x0007C;</mo></mrow></mfrac><munder><mo>&#x02211;</mo><mrow><mi>&#x02113;</mi><mo>&#x02208;</mo><msub><mi>Y</mi><mi>i</mi></msub></mrow></munder><mfrac><mrow><mo>&#x0007C;</mo><msub><mi>Y</mi><mi>i</mi></msub><mo>&#x02229;</mo><msub><mi>R</mi><mrow><mi>i</mi><mi>&#x02113;</mi></mrow></msub><mo>&#x0007C;</mo></mrow><mrow><mo>&#x0007C;</mo><msub><mi>R</mi><mrow><mi>i</mi><mi>&#x02113;</mi></mrow></msub><mo>&#x0007C;</mo></mrow></mfrac></mtd><mtd columnalign="left"><msub><mi>Y</mi><mi>i</mi></msub><mo>&#x02260;</mo><mo>&#x02205;</mo></mtd></mtr></mtable></mrow><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>R</mi><mrow><mi>i</mi><mi>&#x02113;</mi></mrow></msub><mo>&#x0003D;</mo><mo stretchy="false">&#x0007B;</mo><mi>k</mi><mi>:</mi><msub><mi>s</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x02265;</mo><msub><mi>s</mi><mrow><mi>i</mi><mi>&#x02113;</mi></mrow></msub><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`label_ranking_average_precision_score(y_true, y_pred, *, sample_weights=None)`

```python
y_true = [[1, 0, 1], [0, 1, 0], [0, 0, 0], [1, 1, 1]]
y_pred = [[0.4, 0.4, 0.9], [0.5, 0.2, 0.7], [1, 0, 0], [1, 0, 0]]
sample_weights = [2, 1, 3, 4]
rustscore.label_ranking_average_precision_score(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- matrix(c(1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(0.4, 0.4, 0.9, 0.5, 0.2, 0.7, 1, 0, 0, 1, 0, 0), nrow = 4, byrow = TRUE)
sample_weights <- c(2, 1, 3, 4)
rustscore::label_ranking_average_precision_score(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `0.9`.

### label_ranking_loss

Mean fraction of relevant-irrelevant label pairs ranked in the wrong order or tied.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mi>:</mi><mn>0</mn><mo>&#x0003C;</mo><mo>&#x0007C;</mo><msub><mi>Y</mi><mi>i</mi></msub><mo>&#x0007C;</mo><mo>&#x0003C;</mo><mi>L</mi></mrow></munder><mfrac><mrow><msub><mo>&#x02211;</mo><mrow><mi>a</mi><mo>&#x02208;</mo><msub><mi>Y</mi><mi>i</mi></msub></mrow></msub><msub><mo>&#x02211;</mo><mrow><mi>b</mi><mo>&#x02209;</mo><msub><mi>Y</mi><mi>i</mi></msub></mrow></msub><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>s</mi><mrow><mi>i</mi><mi>a</mi></mrow></msub><mo>&#x02264;</mo><msub><mi>s</mi><mrow><mi>i</mi><mi>b</mi></mrow></msub><mo stretchy="false">&#x0007D;</mo></mrow><mrow><mo>&#x0007C;</mo><msub><mi>Y</mi><mi>i</mi></msub><mo>&#x0007C;</mo><mo stretchy="false">&#x00028;</mo><mi>L</mi><mo>&#x02212;</mo><mo>&#x0007C;</mo><msub><mi>Y</mi><mi>i</mi></msub><mo>&#x0007C;</mo><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`label_ranking_loss(y_true, y_pred, *, sample_weights=None)`

```python
y_true = [[1, 0, 1], [0, 1, 0], [0, 0, 0], [1, 1, 1]]
y_pred = [[0.4, 0.4, 0.9], [0.5, 0.2, 0.7], [1, 0, 0], [1, 0, 0]]
sample_weights = [2, 1, 3, 4]
rustscore.label_ranking_loss(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- matrix(c(1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(0.4, 0.4, 0.9, 0.5, 0.2, 0.7, 1, 0, 0, 1, 0, 0), nrow = 4, byrow = TRUE)
sample_weights <- c(2, 1, 3, 4)
rustscore::label_ranking_loss(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `0.2`.

### detection_prevalence

Share of observations predicted as the event. Set estimator to binary, micro, macro, or macro_weighted. The default uses binary for two classes and macro otherwise. For binary scores, event_level selects the first or second class in labels or inferred ascending order. With na_rm, remove rows with missing labels or case weights. Undefined scores return NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow><mrow><mi>N</mi></mrow></mfrac></mrow></math></div>

`detection_prevalence(y_true, y_pred, *, estimator=None, event_level='first', na_rm=True, case_weights=None, labels=None)`

Aliases include `detection_prevalence_vec`.

```python
y_true = ['b', 'b', 'a', 'b', 'a', 'a']
y_pred = ['b', 'a', 'a', 'b', 'b', 'a']
case_weights = [2, 3, 5, 7, 11, 13]
labels = ['b', 'a']
rustscore.detection_prevalence(y_true=y_true, y_pred=y_pred, event_level='second', case_weights=case_weights, labels=labels)
```

```r
y_true <- c("b", "b", "a", "b", "a", "a")
y_pred <- c("b", "a", "a", "b", "b", "a")
case_weights <- c(2, 3, 5, 7, 11, 13)
labels <- c("b", "a")
rustscore::detection_prevalence(y_true = y_true, y_pred = y_pred, event_level = "second", case_weights = case_weights, labels = labels)
```

Expected result is `0.51219512`.

### detection_rate

Share of all observations correctly predicted as the event. Set estimator to binary, micro, macro, or macro_weighted. The default uses binary for two classes and macro otherwise. For binary scores, event_level selects the first or second class in labels or inferred ascending order. With na_rm, remove rows with missing labels or case weights. Undefined scores return NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>N</mi></mrow></mfrac></mrow></math></div>

`detection_rate(y_true, y_pred, *, estimator=None, event_level='first', na_rm=True, case_weights=None, labels=None)`

Aliases include `detection_rate_vec`.

```python
y_true = ['b', 'b', 'a', 'b', 'a', 'a']
y_pred = ['b', 'a', 'a', 'b', 'b', 'a']
case_weights = [2, 3, 5, 7, 11, 13]
labels = ['b', 'a']
rustscore.detection_rate(y_true=y_true, y_pred=y_pred, event_level='second', case_weights=case_weights, labels=labels)
```

```r
y_true <- c("b", "b", "a", "b", "a", "a")
y_pred <- c("b", "a", "a", "b", "b", "a")
case_weights <- c(2, 3, 5, 7, 11, 13)
labels <- c("b", "a")
rustscore::detection_rate(y_true = y_true, y_pred = y_pred, event_level = "second", case_weights = case_weights, labels = labels)
```

Expected result is `0.43902439`.

### miss_rate

Share of actual events predicted as non-events. Set estimator to binary, micro, macro, or macro_weighted. The default uses binary for two classes and macro otherwise. For binary scores, event_level selects the first or second class in labels or inferred ascending order. With na_rm, remove rows with missing labels or case weights. Undefined scores return NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mi>F</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`miss_rate(y_true, y_pred, *, estimator=None, event_level='first', na_rm=True, case_weights=None, labels=None)`

Aliases include `miss_rate_vec`.

```python
y_true = ['b', 'b', 'a', 'b', 'a', 'a']
y_pred = ['b', 'a', 'a', 'b', 'b', 'a']
case_weights = [2, 3, 5, 7, 11, 13]
labels = ['b', 'a']
rustscore.miss_rate(y_true=y_true, y_pred=y_pred, event_level='second', case_weights=case_weights, labels=labels)
```

```r
y_true <- c("b", "b", "a", "b", "a", "a")
y_pred <- c("b", "a", "a", "b", "b", "a")
case_weights <- c(2, 3, 5, 7, 11, 13)
labels <- c("b", "a")
rustscore::miss_rate(y_true = y_true, y_pred = y_pred, event_level = "second", case_weights = case_weights, labels = labels)
```

Expected result is `0.37931034`.

### fall_out

Share of actual non-events predicted as the event. Set estimator to binary, micro, macro, or macro_weighted. The default uses binary for two classes and macro otherwise. For binary scores, event_level selects the first or second class in labels or inferred ascending order. With na_rm, remove rows with missing labels or case weights. Undefined scores return NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mi>F</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac></mrow></math></div>

`fall_out(y_true, y_pred, *, estimator=None, event_level='first', na_rm=True, case_weights=None, labels=None)`

Aliases include `fall_out_vec`.

```python
y_true = ['b', 'b', 'a', 'b', 'a', 'a']
y_pred = ['b', 'a', 'a', 'b', 'b', 'a']
case_weights = [2, 3, 5, 7, 11, 13]
labels = ['b', 'a']
rustscore.fall_out(y_true=y_true, y_pred=y_pred, event_level='second', case_weights=case_weights, labels=labels)
```

```r
y_true <- c("b", "b", "a", "b", "a", "a")
y_pred <- c("b", "a", "a", "b", "b", "a")
case_weights <- c(2, 3, 5, 7, 11, 13)
labels <- c("b", "a")
rustscore::fall_out(y_true = y_true, y_pred = y_pred, event_level = "second", case_weights = case_weights, labels = labels)
```

Expected result is `0.25`.

### npv

Combine sensitivity and specificity with observed or supplied event prevalence. Set estimator to binary, micro, macro, or macro_weighted. The default uses binary for two classes and macro otherwise. For binary scores, event_level selects the first or second class in labels or inferred ascending order. With na_rm, remove rows with missing labels or case weights. Undefined scores return NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><msub><mi>S</mi><mi>p</mi></msub><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mi>S</mi><mi>p</mi></msub><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><msub><mi>S</mi><mi>e</mi></msub><mo stretchy="false">&#x00029;</mo><mi>p</mi></mrow></mfrac></mrow></math></div>

`npv(y_true, y_pred, *, estimator=None, event_level='first', na_rm=True, case_weights=None, labels=None, prevalence=None)`

Aliases include `npv_vec`.

```python
y_true = ['b', 'b', 'a', 'b', 'a', 'a']
y_pred = ['b', 'a', 'a', 'b', 'b', 'a']
case_weights = [2, 3, 5, 7, 11, 13]
labels = ['b', 'a']
rustscore.npv(y_true=y_true, y_pred=y_pred, event_level='second', case_weights=case_weights, labels=labels)
```

```r
y_true <- c("b", "b", "a", "b", "a", "a")
y_pred <- c("b", "a", "a", "b", "b", "a")
case_weights <- c(2, 3, 5, 7, 11, 13)
labels <- c("b", "a")
rustscore::npv(y_true = y_true, y_pred = y_pred, event_level = "second", case_weights = case_weights, labels = labels)
```

Expected result is `0.45`.

### ppv

Combine sensitivity and specificity with observed or supplied event prevalence. Set estimator to binary, micro, macro, or macro_weighted. The default uses binary for two classes and macro otherwise. For binary scores, event_level selects the first or second class in labels or inferred ascending order. With na_rm, remove rows with missing labels or case weights. Undefined scores return NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><msub><mi>S</mi><mi>e</mi></msub><mi>p</mi></mrow><mrow><msub><mi>S</mi><mi>e</mi></msub><mi>p</mi><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><msub><mi>S</mi><mi>p</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`ppv(y_true, y_pred, *, estimator=None, event_level='first', na_rm=True, case_weights=None, labels=None, prevalence=None)`

Aliases include `ppv_vec`.

```python
y_true = ['b', 'b', 'a', 'b', 'a', 'a']
y_pred = ['b', 'a', 'a', 'b', 'b', 'a']
case_weights = [2, 3, 5, 7, 11, 13]
labels = ['b', 'a']
rustscore.ppv(y_true=y_true, y_pred=y_pred, event_level='second', case_weights=case_weights, labels=labels)
```

```r
y_true <- c("b", "b", "a", "b", "a", "a")
y_pred <- c("b", "a", "a", "b", "b", "a")
case_weights <- c(2, 3, 5, 7, 11, 13)
labels <- c("b", "a")
rustscore::ppv(y_true = y_true, y_pred = y_pred, event_level = "second", case_weights = case_weights, labels = labels)
```

Expected result is `0.85714286`.

### j_index

Add sensitivity and specificity, then subtract one. Set estimator to binary, micro, macro, or macro_weighted. The default uses binary for two classes and macro otherwise. For binary scores, event_level selects the first or second class in labels or inferred ascending order. With na_rm, remove rows with missing labels or case weights. Undefined scores return NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>S</mi><mi>e</mi></msub><mo>&#x0002B;</mo><msub><mi>S</mi><mi>p</mi></msub><mo>&#x02212;</mo><mn>1</mn></mrow></math></div>

`j_index(y_true, y_pred, *, estimator=None, event_level='first', na_rm=True, case_weights=None, labels=None)`

Aliases include `j_index_vec`.

```python
y_true = ['b', 'b', 'a', 'b', 'a', 'a']
y_pred = ['b', 'a', 'a', 'b', 'b', 'a']
case_weights = [2, 3, 5, 7, 11, 13]
labels = ['b', 'a']
rustscore.j_index(y_true=y_true, y_pred=y_pred, event_level='second', case_weights=case_weights, labels=labels)
```

```r
y_true <- c("b", "b", "a", "b", "a", "a")
y_pred <- c("b", "a", "a", "b", "b", "a")
case_weights <- c(2, 3, 5, 7, 11, 13)
labels <- c("b", "a")
rustscore::j_index(y_true = y_true, y_pred = y_pred, event_level = "second", case_weights = case_weights, labels = labels)
```

Expected result is `0.37068966`.

### markedness

Add the precision of the event and non-event predictions, then subtract one. Set estimator to binary, micro, macro, or macro_weighted. The default uses binary for two classes and macro otherwise. For binary scores, event_level selects the first or second class in labels or inferred ascending order. With na_rm, remove rows with missing labels or case weights. Undefined scores return NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac><mo>&#x02212;</mo><mn>1</mn></mrow></math></div>

`markedness(y_true, y_pred, *, estimator=None, event_level='first', na_rm=True, case_weights=None, labels=None)`

Aliases include `markedness_vec`.

```python
y_true = ['b', 'b', 'a', 'b', 'a', 'a']
y_pred = ['b', 'a', 'a', 'b', 'b', 'a']
case_weights = [2, 3, 5, 7, 11, 13]
labels = ['b', 'a']
rustscore.markedness(y_true=y_true, y_pred=y_pred, event_level='second', case_weights=case_weights, labels=labels)
```

```r
y_true <- c("b", "b", "a", "b", "a", "a")
y_pred <- c("b", "a", "a", "b", "b", "a")
case_weights <- c(2, 3, 5, 7, 11, 13)
labels <- c("b", "a")
rustscore::markedness(y_true = y_true, y_pred = y_pred, event_level = "second", case_weights = case_weights, labels = labels)
```

Expected result is `0.30714286`.

### sens

Recall of the event label. Set estimator to binary, micro, macro, or macro_weighted. The default uses binary for two classes and macro otherwise. For binary scores, event_level selects the first or second class in labels or inferred ascending order. With na_rm, remove rows with missing labels or case weights. Undefined scores return NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`sens(y_true, y_pred, *, estimator=None, event_level='first', na_rm=True, case_weights=None, labels=None)`

Aliases include `sens_vec`.

```python
y_true = ['b', 'b', 'a', 'b', 'a', 'a']
y_pred = ['b', 'a', 'a', 'b', 'b', 'a']
case_weights = [2, 3, 5, 7, 11, 13]
labels = ['b', 'a']
rustscore.sens(y_true=y_true, y_pred=y_pred, event_level='second', case_weights=case_weights, labels=labels)
```

```r
y_true <- c("b", "b", "a", "b", "a", "a")
y_pred <- c("b", "a", "a", "b", "b", "a")
case_weights <- c(2, 3, 5, 7, 11, 13)
labels <- c("b", "a")
rustscore::sens(y_true = y_true, y_pred = y_pred, event_level = "second", case_weights = case_weights, labels = labels)
```

Expected result is `0.62068966`.

### spec

Recall of the non-event label. Set estimator to binary, micro, macro, or macro_weighted. The default uses binary for two classes and macro otherwise. For binary scores, event_level selects the first or second class in labels or inferred ascending order. With na_rm, remove rows with missing labels or case weights. Undefined scores return NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac></mrow></math></div>

`spec(y_true, y_pred, *, estimator=None, event_level='first', na_rm=True, case_weights=None, labels=None)`

Aliases include `spec_vec`.

```python
y_true = ['b', 'b', 'a', 'b', 'a', 'a']
y_pred = ['b', 'a', 'a', 'b', 'b', 'a']
case_weights = [2, 3, 5, 7, 11, 13]
labels = ['b', 'a']
rustscore.spec(y_true=y_true, y_pred=y_pred, event_level='second', case_weights=case_weights, labels=labels)
```

```r
y_true <- c("b", "b", "a", "b", "a", "a")
y_pred <- c("b", "a", "a", "b", "b", "a")
case_weights <- c(2, 3, 5, 7, 11, 13)
labels <- c("b", "a")
rustscore::spec(y_true = y_true, y_pred = y_pred, event_level = "second", case_weights = case_weights, labels = labels)
```

Expected result is `0.75`.

### sedi

Compare the logarithms of the hit and false-alarm rates, each clamped to [1e−9, 1 − 1e−9]. Set estimator to binary, micro, macro, or macro_weighted. The default uses binary for two classes and macro otherwise. For binary scores, event_level selects the first or second class in labels or inferred ascending order. With na_rm, remove rows with missing labels or case weights. Undefined scores return NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mi>log</mi><mi>F</mi><mo>&#x02212;</mo><mi>log</mi><mi>H</mi><mo>&#x02212;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>F</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>H</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>log</mi><mi>F</mi><mo>&#x0002B;</mo><mi>log</mi><mi>H</mi><mo>&#x0002B;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>F</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>log</mi><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>H</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`sedi(y_true, y_pred, *, estimator=None, event_level='first', na_rm=True, case_weights=None, labels=None)`

Aliases include `sedi_vec`.

```python
y_true = ['b', 'b', 'a', 'b', 'a', 'a']
y_pred = ['b', 'a', 'a', 'b', 'b', 'a']
case_weights = [2, 3, 5, 7, 11, 13]
labels = ['b', 'a']
rustscore.sedi(y_true=y_true, y_pred=y_pred, event_level='second', case_weights=case_weights, labels=labels)
```

```r
y_true <- c("b", "b", "a", "b", "a", "a")
y_pred <- c("b", "a", "a", "b", "b", "a")
case_weights <- c(2, 3, 5, 7, 11, 13)
labels <- c("b", "a")
rustscore::sedi(y_true = y_true, y_pred = y_pred, event_level = "second", case_weights = case_weights, labels = labels)
```

Expected result is `0.50991515`.

### class_likelihood_ratios

Return [LR+, LR−] using sensitivity, specificity and the two-by-two confusion matrix. Set labels to [negative, positive] to choose their order, or use ascending observed label order. Sample weights apply to the matrix entries. When false positives or true negatives are zero, use NaN, 1 for both, or a two-value fallback [LR+, LR−].

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">L</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0002B;</mo></msub><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><msub><mrow><mi mathvariant="normal">L</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x02212;</mo></msub><mo>&#x0003D;</mo><mfrac><mrow><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00028;</mo><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>T</mi><mi>N</mi><mo stretchy="false">&#x00028;</mo><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`class_likelihood_ratios(y_true, y_pred, *, labels=None, sample_weight=None, replace_undefined_by=None)`

```python
y_true = [0, 1, 0, 1, 0]
y_pred = [1, 1, 0, 0, 0]
rustscore.class_likelihood_ratios(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 1, 0, 1, 0)
y_pred <- c(1, 1, 0, 0, 0)
rustscore::class_likelihood_ratios(y_true = y_true, y_pred = y_pred)
```

Expected result is `[1.5, 0.75]`.

### zero_one_loss

Count each mismatched observation once. With multilabel indicators, a row is correct when all label decisions match. With normalize, divide by total observation weight.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>L</mi><mrow><mn>0</mn><mo>&#x0002F;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mi>n</mi></msubsup><msub><mi>w</mi><mi>i</mi></msub><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>Y</mi><mi>i</mi></msub><mo>&#x02260;</mo><msub><mover accent="true"><mi>Y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x0007D;</mo></mrow><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mi>n</mi></msubsup><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`zero_one_loss(y_true, y_pred, *, normalize=True, sample_weight=None)`

```python
y_true = [[1, 1], [0, 1], [0, 1]]
y_pred = [[1, 1], [1, 0], [1, 1]]
sample_weight = [1, 0.5, 2]
rustscore.zero_one_loss(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight, normalize=False)
```

```r
y_true <- matrix(c(1, 1, 0, 1, 0, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 1), nrow = 3, byrow = TRUE)
sample_weight <- c(1, 0.5, 2)
rustscore::zero_one_loss(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight, normalize = FALSE)
```

Expected result is `2.5`.

### hinge_loss

Average the positive part of one minus the decision margin. Use one signed decision per binary observation with the greater observed label as positive. For multiclass, supply one score per class in ascending label order. The Crammer–Singer margin subtracts the largest competing score from the target class score.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>L</mi><mrow><mi mathvariant="normal">h</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">g</mi><mi mathvariant="normal">e</mi></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mo>max</mo><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo>&#x0002C;</mo><mn>1</mn><mo>&#x02212;</mo><msub><mi>m</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>m</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mi>y</mi><mi>i</mi></msub><msub><mi>s</mi><mi>i</mi></msub><mtext>&#x000A0;</mtext><mtext>or</mtext><mtext>&#x000A0;</mtext><msub><mi>s</mi><mrow><mi>i</mi><mo>&#x0002C;</mo><msub><mi>y</mi><mi>i</mi></msub></mrow></msub><mo>&#x02212;</mo><msub><mo>max</mo><mrow><mi>j</mi><mo>&#x02260;</mo><msub><mi>y</mi><mi>i</mi></msub></mrow></msub><msub><mi>s</mi><mrow><mi>i</mi><mo>&#x0002C;</mo><mi>j</mi></mrow></msub></mrow></math></div>

`hinge_loss(y_true, pred_decision, *, labels=None, sample_weight=None)`

```python
y_true = [2, 0, 1]
pred_decision = [[-0.3, 0.8, 0.7], [1, 0.1, 0], [0.4, 0.3, 0.7]]
labels = [1, 2, 0]
sample_weight = [1, 2, 1]
rustscore.hinge_loss(y_true=y_true, pred_decision=pred_decision, labels=labels, sample_weight=sample_weight)
```

```r
y_true <- c(2, 0, 1)
pred_decision <- matrix(c(-0.3, 0.8, 0.7, 1, 0.1, 0, 0.4, 0.3, 0.7), nrow = 3, byrow = TRUE)
labels <- c(1, 2, 0)
sample_weight <- c(1, 2, 1)
rustscore::hinge_loss(y_true = y_true, pred_decision = pred_decision, labels = labels, sample_weight = sample_weight)
```

Expected result is `0.675`.

### multilabel_confusion_matrix

Return one matrix [[TN, FP], [FN, TP]] for each observed class or multilabel column. Set labels to select or order class labels or zero-based indicator columns. Set samplewise for one matrix per indicator row.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>C</mi><mi>k</mi></msub><mo>&#x0003D;</mo><mo>&#x00028;</mo><mtable><mtr><mtd><mi>T</mi><msub><mi>N</mi><mi>k</mi></msub></mtd><mtd><mi>F</mi><msub><mi>P</mi><mi>k</mi></msub></mtd></mtr><mtr><mtd><mi>F</mi><msub><mi>N</mi><mi>k</mi></msub></mtd><mtd><mi>T</mi><msub><mi>P</mi><mi>k</mi></msub></mtd></mtr></mtable><mo>&#x00029;</mo></mrow></math></div>

`multilabel_confusion_matrix(y_true, y_pred, *, labels=None, samplewise=False, sample_weight=None)`

```python
y_true = [[1, 1], [0, 1], [0, 1]]
y_pred = [[1, 1], [1, 0], [1, 1]]
labels = [1]
sample_weight = [1, 0.5, 2]
rustscore.multilabel_confusion_matrix(y_true=y_true, y_pred=y_pred, labels=labels, samplewise=True, sample_weight=sample_weight)
```

```r
y_true <- matrix(c(1, 1, 0, 1, 0, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 1), nrow = 3, byrow = TRUE)
labels <- c(1)
sample_weight <- c(1, 0.5, 2)
rustscore::multilabel_confusion_matrix(y_true = y_true, y_pred = y_pred, labels = labels, samplewise = TRUE, sample_weight = sample_weight)
```

Expected result is `[[[0, 0], [0, 1]], [[0, 0], [0.5, 0]], [[0, 0], [0, 2]]]`.

### precision_recall_fscore_support

Return [precision, recall, F-beta, support] in the selected label order. With averaging, return three scalar scores and null support. Use weighted, macro, micro, binary, or samples averaging. Set zero_division to 0, 1, or NaN; warn uses 0.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>R</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>F</mi><mi>&#x003B2;</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mi>T</mi><mi>P</mi></mrow><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mi>F</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>S</mi><mo>&#x0003D;</mo><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></math></div>

`precision_recall_fscore_support(y_true, y_pred, *, beta=1, labels=None, pos_label=1, average=None, sample_weight=None, zero_division='warn')`

```python
y_true = [0, 1, 2, 2, 1, 0]
y_pred = [0, 2, 1, 2, 1, 2]
labels = [2, 1, 0, 3]
sample_weight = [1, 2, 1, 1, 3, 2]
rustscore.precision_recall_fscore_support(y_true=y_true, y_pred=y_pred, labels=labels, sample_weight=sample_weight)
```

```r
y_true <- c(0, 1, 2, 2, 1, 0)
y_pred <- c(0, 2, 1, 2, 1, 2)
labels <- c(2, 1, 0, 3)
sample_weight <- c(1, 2, 1, 1, 3, 2)
rustscore::precision_recall_fscore_support(y_true = y_true, y_pred = y_pred, labels = labels, sample_weight = sample_weight)
```

Expected result is `[[0.2, 0.75, 1, 0], [0.5, 0.6, 0.33333333, 0], [0.28571429, 0.66666667, 0.5, 0], [2, 5, 3, 0]]`.

### d2_log_loss_score

Return one minus model log loss divided by the log loss from predicting the weighted class frequencies for every observation. Binary vectors give positive-class probabilities. Matrix columns follow ascending class order. With fewer than two probability rows, return NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msubsup><mi>D</mi><mrow><mi>log</mi></mrow><mn>2</mn></msubsup><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mo stretchy="false">[</mo><mo>&#x02212;</mo><mi>log</mi><msub><mover accent="true"><mi>p</mi><mo>&#x0005E;</mo></mover><mrow><mi>i</mi><mo>&#x0002C;</mo><msub><mi>y</mi><mi>i</mi></msub></mrow></msub><mo stretchy="false">]</mo></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mo stretchy="false">[</mo><mo>&#x02212;</mo><mi>log</mi><msub><mover><mi>p</mi><mo stretchy="true">&#x000AF;</mo></mover><mrow><msub><mi>y</mi><mi>i</mi></msub></mrow></msub><mo stretchy="false">]</mo></mrow></mfrac></mrow></math></div>

`d2_log_loss_score(y_true, y_proba, *, sample_weight=None, labels=None)`

```python
y_true = [0, 1, 1, 0]
y_proba = [0.2, 0.9, 0.6, 0.3]
sample_weight = [1, 3, 1, 2]
rustscore.d2_log_loss_score(y_true=y_true, y_proba=y_proba, sample_weight=sample_weight)
```

```r
y_true <- c(0, 1, 1, 0)
y_proba <- c(0.2, 0.9, 0.6, 0.3)
sample_weight <- c(1, 3, 1, 2)
rustscore::d2_log_loss_score(y_true = y_true, y_proba = y_proba, sample_weight = sample_weight)
```

Expected result is `0.63111527`.

### d2_brier_score

Return one minus Brier loss divided by the loss from predicting the weighted class frequencies for every observation. For a binary vector provide probabilities of pos_label. Matrix columns follow ascending class order. With fewer than two probability rows, return NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msubsup><mi>D</mi><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">r</mi></mrow><mn>2</mn></msubsup><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><msub><mo>&#x02211;</mo><mi>k</mi></msub><mo stretchy="false">&#x00028;</mo><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mi>k</mi><mo stretchy="false">&#x0007D;</mo><mo>&#x02212;</mo><msub><mover accent="true"><mi>p</mi><mo>&#x0005E;</mo></mover><mrow><mi>i</mi><mo>&#x0002C;</mo><mi>k</mi></mrow></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><msub><mo>&#x02211;</mo><mi>k</mi></msub><mo stretchy="false">&#x00028;</mo><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mi>k</mi><mo stretchy="false">&#x0007D;</mo><mo>&#x02212;</mo><msub><mover><mi>p</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>k</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></mfrac></mrow></math></div>

`d2_brier_score(y_true, y_proba, *, sample_weight=None, pos_label=None, labels=None)`

```python
y_true = ['no', 'yes', 'yes', 'no']
y_proba = [0.2, 0.9, 0.6, 0.3]
sample_weight = [1, 3, 1, 2]
rustscore.d2_brier_score(y_true=y_true, y_proba=y_proba, sample_weight=sample_weight, pos_label='yes')
```

```r
y_true <- c("no", "yes", "yes", "no")
y_proba <- c(0.2, 0.9, 0.6, 0.3)
sample_weight <- c(1, 3, 1, 2)
rustscore::d2_brier_score(y_true = y_true, y_proba = y_proba, sample_weight = sample_weight, pos_label = "yes")
```

Expected result is `0.76083333`.

### classification_report

Return [row names, rows] with a precision, recall, F1 and support row for each selected class. Include accuracy or micro average, macro and weighted averages, and samples average for multilabel indicators. The accuracy row is scalar. Set target_names to name rows in label order.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>P</mi><mi>k</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><msub><mi>P</mi><mi>k</mi></msub></mrow><mrow><mi>T</mi><msub><mi>P</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>F</mi><msub><mi>P</mi><mi>k</mi></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>R</mi><mi>k</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><msub><mi>P</mi><mi>k</mi></msub></mrow><mrow><mi>T</mi><msub><mi>P</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>F</mi><msub><mi>N</mi><mi>k</mi></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>F</mi><mrow><mn>1</mn><mo>&#x0002C;</mo><mi>k</mi></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mi>T</mi><msub><mi>P</mi><mi>k</mi></msub></mrow><mrow><mn>2</mn><mi>T</mi><msub><mi>P</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>F</mi><msub><mi>P</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>F</mi><msub><mi>N</mi><mi>k</mi></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>S</mi><mi>k</mi></msub><mo>&#x0003D;</mo><mi>T</mi><msub><mi>P</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>F</mi><msub><mi>N</mi><mi>k</mi></msub></mrow></math></div>

`classification_report(y_true, y_pred, *, labels=None, target_names=None, sample_weight=None, zero_division='warn')`

```python
y_true = [0, 1, 1, 0]
y_pred = [0, 1, 0, 0]
target_names = ['negative', 'positive']
rustscore.classification_report(y_true=y_true, y_pred=y_pred, target_names=target_names)
```

```r
y_true <- c(0, 1, 1, 0)
y_pred <- c(0, 1, 0, 0)
target_names <- c("negative", "positive")
rustscore::classification_report(y_true = y_true, y_pred = y_pred, target_names = target_names)
```

Expected result is `[[negative, positive, accuracy, macro avg, weighted avg], [[0.66666667, 1, 0.8, 2], [1, 0.5, 0.66666667, 2], 0.75, [0.83333333, 0.75, 0.73333333, 4], [0.83333333, 0.75, 0.73333333, 4]]]`.

### binary_accuracy

Use paired (N, ...) tensors. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">c</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`binary_accuracy(y_true, y_pred, *, threshold=0.5, multidim_average='global', ignore_index=None)`

```python
y_true = [0, 1, 1, 0, 0]
y_pred = [0.2, 0.7, 0.4, 0.8, 0.1]
rustscore.binary_accuracy(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 1, 1, 0, 0)
y_pred <- c(0.2, 0.7, 0.4, 0.8, 0.1)
rustscore::binary_accuracy(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.6`.

### binary_f1_score

Use paired (N, ...) tensors. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>F</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mi>T</mi><mi>P</mi></mrow><mrow><mn>2</mn><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`binary_f1_score(y_true, y_pred, *, threshold=0.5, multidim_average='global', ignore_index=None, zero_division=0)`

```python
y_true = [0, 1, 1, 0, 0]
y_pred = [0.2, 0.7, 0.4, 0.8, 0.1]
rustscore.binary_f1_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 1, 1, 0, 0)
y_pred <- c(0.2, 0.7, 0.4, 0.8, 0.1)
rustscore::binary_f1_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.5`.

### binary_fbeta_score

Use paired (N, ...) tensors. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>F</mi><mi>&#x003B2;</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mi>T</mi><mi>P</mi></mrow><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mi>F</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac></mrow></math></div>

`binary_fbeta_score(y_true, y_pred, *, beta, threshold=0.5, multidim_average='global', ignore_index=None, zero_division=0)`

```python
y_true = [0, 1, 1, 0, 0]
y_pred = [0.2, 0.7, 0.4, 0.8, 0.1]
rustscore.binary_fbeta_score(y_true=y_true, y_pred=y_pred, beta=2.0)
```

```r
y_true <- c(0, 1, 1, 0, 0)
y_pred <- c(0.2, 0.7, 0.4, 0.8, 0.1)
rustscore::binary_fbeta_score(y_true = y_true, y_pred = y_pred, beta = 2.0)
```

Expected result is `0.5`.

### binary_precision

Use paired (N, ...) tensors. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac></mrow></math></div>

`binary_precision(y_true, y_pred, *, threshold=0.5, multidim_average='global', ignore_index=None, zero_division=0)`

```python
y_true = [0, 1, 1, 0, 0]
y_pred = [0.2, 0.7, 0.4, 0.8, 0.1]
rustscore.binary_precision(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 1, 1, 0, 0)
y_pred <- c(0.2, 0.7, 0.4, 0.8, 0.1)
rustscore::binary_precision(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.5`.

### binary_recall

Use paired (N, ...) tensors. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>R</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`binary_recall(y_true, y_pred, *, threshold=0.5, multidim_average='global', ignore_index=None, zero_division=0)`

```python
y_true = [0, 1, 1, 0, 0]
y_pred = [0.2, 0.7, 0.4, 0.8, 0.1]
rustscore.binary_recall(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 1, 1, 0, 0)
y_pred <- c(0.2, 0.7, 0.4, 0.8, 0.1)
rustscore::binary_recall(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.5`.

### binary_specificity

Use paired (N, ...) tensors. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>S</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac></mrow></math></div>

`binary_specificity(y_true, y_pred, *, threshold=0.5, multidim_average='global', ignore_index=None)`

```python
y_true = [0, 1, 1, 0, 0]
y_pred = [0.2, 0.7, 0.4, 0.8, 0.1]
rustscore.binary_specificity(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 1, 1, 0, 0)
y_pred <- c(0.2, 0.7, 0.4, 0.8, 0.1)
rustscore::binary_specificity(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.66666667`.

### binary_hamming_distance

Use paired (N, ...) tensors. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>d</mi><mi>H</mi></msub><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">c</mi></mrow></mrow></math></div>

`binary_hamming_distance(y_true, y_pred, *, threshold=0.5, multidim_average='global', ignore_index=None)`

```python
y_true = [0, 1, 1, 0, 0]
y_pred = [0.2, 0.7, 0.4, 0.8, 0.1]
rustscore.binary_hamming_distance(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 1, 1, 0, 0)
y_pred <- c(0.2, 0.7, 0.4, 0.8, 0.1)
rustscore::binary_hamming_distance(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.4`.

### binary_jaccard_index

Use paired (N, ...) tensors. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>J</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`binary_jaccard_index(y_true, y_pred, *, threshold=0.5, ignore_index=None, zero_division=0)`

```python
y_true = [0, 1, 1, 0, 0]
y_pred = [0.2, 0.7, 0.4, 0.8, 0.1]
rustscore.binary_jaccard_index(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 1, 1, 0, 0)
y_pred <- c(0.2, 0.7, 0.4, 0.8, 0.1)
rustscore::binary_jaccard_index(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.33333333`.

### multiclass_accuracy

Use zero-based label tensors (N, ...) or prediction scores (N, C, ...). Per-class accuracy is recall. Hamming distance uses one minus accuracy. Top-k counts a score row as its target class when that target is among the k largest scores. Ties use ascending class index. Reduce with micro, macro, weighted, or none. Weighted uses target support. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">c</mi></mrow><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">o</mi></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>k</mi></msub><mi>T</mi><msub><mi>P</mi><mi>k</mi></msub></mrow><mrow><msub><mo>&#x02211;</mo><mi>k</mi></msub><mo stretchy="false">&#x00028;</mo><mi>T</mi><msub><mi>P</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>F</mi><msub><mi>N</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><msub><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">c</mi></mrow><mi>k</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><msub><mi>P</mi><mi>k</mi></msub></mrow><mrow><mi>T</mi><msub><mi>P</mi><mi>k</mi></msub><mo>&#x0002B;</mo><mi>F</mi><msub><mi>N</mi><mi>k</mi></msub></mrow></mfrac></mrow></math></div>

`multiclass_accuracy(y_true, y_pred, *, num_classes=None, average='macro', top_k=1, multidim_average='global', ignore_index=None)`

```python
y_true = [0, 1, 2, 2, 1]
y_pred = [0, 2, 2, 0, 1]
rustscore.multiclass_accuracy(y_true=y_true, y_pred=y_pred, num_classes=3)
```

```r
y_true <- c(0, 1, 2, 2, 1)
y_pred <- c(0, 2, 2, 0, 1)
rustscore::multiclass_accuracy(y_true = y_true, y_pred = y_pred, num_classes = 3)
```

Expected result is `0.66666667`.

### multiclass_f1_score

Use zero-based label tensors (N, ...) or prediction scores (N, C, ...). Top-k counts a score row as its target class when that target is among the k largest scores. Ties use ascending class index. Reduce with micro, macro, weighted, or none. Weighted uses target support. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>F</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mi>T</mi><mi>P</mi></mrow><mrow><mn>2</mn><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`multiclass_f1_score(y_true, y_pred, *, num_classes, average='macro', top_k=1, multidim_average='global', ignore_index=None, zero_division=0)`

```python
y_true = [0, 1, 2, 2, 1]
y_pred = [0, 2, 2, 0, 1]
rustscore.multiclass_f1_score(y_true=y_true, y_pred=y_pred, num_classes=3)
```

```r
y_true <- c(0, 1, 2, 2, 1)
y_pred <- c(0, 2, 2, 0, 1)
rustscore::multiclass_f1_score(y_true = y_true, y_pred = y_pred, num_classes = 3)
```

Expected result is `0.61111111`.

### multiclass_fbeta_score

Use zero-based label tensors (N, ...) or prediction scores (N, C, ...). Top-k counts a score row as its target class when that target is among the k largest scores. Ties use ascending class index. Reduce with micro, macro, weighted, or none. Weighted uses target support. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>F</mi><mi>&#x003B2;</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mi>T</mi><mi>P</mi></mrow><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mi>F</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac></mrow></math></div>

`multiclass_fbeta_score(y_true, y_pred, *, beta, num_classes, average='macro', top_k=1, multidim_average='global', ignore_index=None, zero_division=0)`

```python
y_true = [0, 1, 2, 2, 1]
y_pred = [0, 2, 2, 0, 1]
rustscore.multiclass_fbeta_score(y_true=y_true, y_pred=y_pred, num_classes=3, beta=2.0)
```

```r
y_true <- c(0, 1, 2, 2, 1)
y_pred <- c(0, 2, 2, 0, 1)
rustscore::multiclass_fbeta_score(y_true = y_true, y_pred = y_pred, num_classes = 3, beta = 2.0)
```

Expected result is `0.62962963`.

### multiclass_precision

Use zero-based label tensors (N, ...) or prediction scores (N, C, ...). Top-k counts a score row as its target class when that target is among the k largest scores. Ties use ascending class index. Reduce with micro, macro, weighted, or none. Weighted uses target support. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac></mrow></math></div>

`multiclass_precision(y_true, y_pred, *, num_classes, average='macro', top_k=1, multidim_average='global', ignore_index=None, zero_division=0)`

```python
y_true = [0, 1, 2, 2, 1]
y_pred = [0, 2, 2, 0, 1]
rustscore.multiclass_precision(y_true=y_true, y_pred=y_pred, num_classes=3)
```

```r
y_true <- c(0, 1, 2, 2, 1)
y_pred <- c(0, 2, 2, 0, 1)
rustscore::multiclass_precision(y_true = y_true, y_pred = y_pred, num_classes = 3)
```

Expected result is `0.66666667`.

### multiclass_recall

Use zero-based label tensors (N, ...) or prediction scores (N, C, ...). Top-k counts a score row as its target class when that target is among the k largest scores. Ties use ascending class index. Reduce with micro, macro, weighted, or none. Weighted uses target support. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>R</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`multiclass_recall(y_true, y_pred, *, num_classes, average='macro', top_k=1, multidim_average='global', ignore_index=None, zero_division=0)`

```python
y_true = [0, 1, 2, 2, 1]
y_pred = [0, 2, 2, 0, 1]
rustscore.multiclass_recall(y_true=y_true, y_pred=y_pred, num_classes=3)
```

```r
y_true <- c(0, 1, 2, 2, 1)
y_pred <- c(0, 2, 2, 0, 1)
rustscore::multiclass_recall(y_true = y_true, y_pred = y_pred, num_classes = 3)
```

Expected result is `0.66666667`.

### multiclass_specificity

Use zero-based label tensors (N, ...) or prediction scores (N, C, ...). Top-k counts a score row as its target class when that target is among the k largest scores. Ties use ascending class index. Reduce with micro, macro, weighted, or none. Weighted uses target support. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>S</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac></mrow></math></div>

`multiclass_specificity(y_true, y_pred, *, num_classes, average='macro', top_k=1, multidim_average='global', ignore_index=None)`

```python
y_true = [0, 1, 2, 2, 1]
y_pred = [0, 2, 2, 0, 1]
rustscore.multiclass_specificity(y_true=y_true, y_pred=y_pred, num_classes=3)
```

```r
y_true <- c(0, 1, 2, 2, 1)
y_pred <- c(0, 2, 2, 0, 1)
rustscore::multiclass_specificity(y_true = y_true, y_pred = y_pred, num_classes = 3)
```

Expected result is `0.80555556`.

### multiclass_hamming_distance

Use zero-based label tensors (N, ...) or prediction scores (N, C, ...). Per-class accuracy is recall. Hamming distance uses one minus accuracy. Top-k counts a score row as its target class when that target is among the k largest scores. Ties use ascending class index. Reduce with micro, macro, weighted, or none. Weighted uses target support. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>d</mi><mi>H</mi></msub><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">c</mi></mrow></mrow></math></div>

`multiclass_hamming_distance(y_true, y_pred, *, num_classes, average='macro', top_k=1, multidim_average='global', ignore_index=None)`

```python
y_true = [0, 1, 2, 2, 1]
y_pred = [0, 2, 2, 0, 1]
rustscore.multiclass_hamming_distance(y_true=y_true, y_pred=y_pred, num_classes=3)
```

```r
y_true <- c(0, 1, 2, 2, 1)
y_pred <- c(0, 2, 2, 0, 1)
rustscore::multiclass_hamming_distance(y_true = y_true, y_pred = y_pred, num_classes = 3)
```

Expected result is `0.33333333`.

### multiclass_jaccard_index

Use zero-based label tensors (N, ...) or prediction scores (N, C, ...). Reduce with micro, macro, weighted, or none. Weighted uses target support. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>J</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`multiclass_jaccard_index(y_true, y_pred, *, num_classes, average='macro', ignore_index=None, zero_division=0)`

```python
y_true = [0, 1, 2, 2, 1]
y_pred = [0, 2, 2, 0, 1]
rustscore.multiclass_jaccard_index(y_true=y_true, y_pred=y_pred, num_classes=3)
```

```r
y_true <- c(0, 1, 2, 2, 1)
y_pred <- c(0, 2, 2, 0, 1)
rustscore::multiclass_jaccard_index(y_true = y_true, y_pred = y_pred, num_classes = 3)
```

Expected result is `0.44444444`.

### multiclass_exact_match

Use zero-based label tensors (N, ...) or prediction scores (N, C, ...). A sample is correct when every position matches. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>E</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><mo>&#x02200;</mo><mi>j</mi><mi>:</mi><msub><mi>Y</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><msub><mover><mi>Y</mi><mo>&#x0005E;</mo></mover><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`multiclass_exact_match(y_true, y_pred, *, num_classes, multidim_average='global', ignore_index=None)`

```python
y_true = [0, 1, 2, 2, 1]
y_pred = [0, 2, 2, 0, 1]
rustscore.multiclass_exact_match(y_true=y_true, y_pred=y_pred, num_classes=3)
```

```r
y_true <- c(0, 1, 2, 2, 1)
y_pred <- c(0, 2, 2, 0, 1)
rustscore::multiclass_exact_match(y_true = y_true, y_pred = y_pred, num_classes = 3)
```

Expected result is `0.6`.

### multilabel_accuracy

Use indicator tensors (N, C, ...) with the label axis second. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. Reduce with micro, macro, weighted, or none. Weighted uses target support. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">c</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`multilabel_accuracy(y_true, y_pred, *, num_labels, threshold=0.5, average='macro', multidim_average='global', ignore_index=None)`

```python
y_true = [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
y_pred = [[1, 1, 1], [0, 1, 0], [0, 0, 1]]
rustscore.multilabel_accuracy(y_true=y_true, y_pred=y_pred, num_labels=3)
```

```r
y_true <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 0, 0, 0, 1), nrow = 3, byrow = TRUE)
rustscore::multilabel_accuracy(y_true = y_true, y_pred = y_pred, num_labels = 3)
```

Expected result is `0.55555556`.

### multilabel_f1_score

Use indicator tensors (N, C, ...) with the label axis second. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. Reduce with micro, macro, weighted, or none. Weighted uses target support. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>F</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mi>T</mi><mi>P</mi></mrow><mrow><mn>2</mn><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`multilabel_f1_score(y_true, y_pred, *, num_labels, threshold=0.5, average='macro', multidim_average='global', ignore_index=None, zero_division=0)`

```python
y_true = [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
y_pred = [[1, 1, 1], [0, 1, 0], [0, 0, 1]]
rustscore.multilabel_f1_score(y_true=y_true, y_pred=y_pred, num_labels=3)
```

```r
y_true <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 0, 0, 0, 1), nrow = 3, byrow = TRUE)
rustscore::multilabel_f1_score(y_true = y_true, y_pred = y_pred, num_labels = 3)
```

Expected result is `0.61111111`.

### multilabel_fbeta_score

Use indicator tensors (N, C, ...) with the label axis second. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. Reduce with micro, macro, weighted, or none. Weighted uses target support. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>F</mi><mi>&#x003B2;</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mi>T</mi><mi>P</mi></mrow><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mi>F</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac></mrow></math></div>

`multilabel_fbeta_score(y_true, y_pred, *, beta, num_labels, threshold=0.5, average='macro', multidim_average='global', ignore_index=None, zero_division=0)`

```python
y_true = [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
y_pred = [[1, 1, 1], [0, 1, 0], [0, 0, 1]]
rustscore.multilabel_fbeta_score(y_true=y_true, y_pred=y_pred, num_labels=3, beta=2.0)
```

```r
y_true <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 0, 0, 0, 1), nrow = 3, byrow = TRUE)
rustscore::multilabel_fbeta_score(y_true = y_true, y_pred = y_pred, num_labels = 3, beta = 2.0)
```

Expected result is `0.62962963`.

### multilabel_precision

Use indicator tensors (N, C, ...) with the label axis second. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. Reduce with micro, macro, weighted, or none. Weighted uses target support. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac></mrow></math></div>

`multilabel_precision(y_true, y_pred, *, num_labels, threshold=0.5, average='macro', multidim_average='global', ignore_index=None, zero_division=0)`

```python
y_true = [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
y_pred = [[1, 1, 1], [0, 1, 0], [0, 0, 1]]
rustscore.multilabel_precision(y_true=y_true, y_pred=y_pred, num_labels=3)
```

```r
y_true <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 0, 0, 0, 1), nrow = 3, byrow = TRUE)
rustscore::multilabel_precision(y_true = y_true, y_pred = y_pred, num_labels = 3)
```

Expected result is `0.66666667`.

### multilabel_recall

Use indicator tensors (N, C, ...) with the label axis second. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. Reduce with micro, macro, weighted, or none. Weighted uses target support. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>R</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`multilabel_recall(y_true, y_pred, *, num_labels, threshold=0.5, average='macro', multidim_average='global', ignore_index=None, zero_division=0)`

```python
y_true = [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
y_pred = [[1, 1, 1], [0, 1, 0], [0, 0, 1]]
rustscore.multilabel_recall(y_true=y_true, y_pred=y_pred, num_labels=3)
```

```r
y_true <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 0, 0, 0, 1), nrow = 3, byrow = TRUE)
rustscore::multilabel_recall(y_true = y_true, y_pred = y_pred, num_labels = 3)
```

Expected result is `0.66666667`.

### multilabel_specificity

Use indicator tensors (N, C, ...) with the label axis second. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. Reduce with micro, macro, weighted, or none. Weighted uses target support. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>S</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac></mrow></math></div>

`multilabel_specificity(y_true, y_pred, *, num_labels, threshold=0.5, average='macro', multidim_average='global', ignore_index=None)`

```python
y_true = [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
y_pred = [[1, 1, 1], [0, 1, 0], [0, 0, 1]]
rustscore.multilabel_specificity(y_true=y_true, y_pred=y_pred, num_labels=3)
```

```r
y_true <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 0, 0, 0, 1), nrow = 3, byrow = TRUE)
rustscore::multilabel_specificity(y_true = y_true, y_pred = y_pred, num_labels = 3)
```

Expected result is `0.5`.

### multilabel_hamming_distance

Use indicator tensors (N, C, ...) with the label axis second. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. Reduce with micro, macro, weighted, or none. Weighted uses target support. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>d</mi><mi>H</mi></msub><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">c</mi></mrow></mrow></math></div>

`multilabel_hamming_distance(y_true, y_pred, *, num_labels, threshold=0.5, average='macro', multidim_average='global', ignore_index=None)`

```python
y_true = [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
y_pred = [[1, 1, 1], [0, 1, 0], [0, 0, 1]]
rustscore.multilabel_hamming_distance(y_true=y_true, y_pred=y_pred, num_labels=3)
```

```r
y_true <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 0, 0, 0, 1), nrow = 3, byrow = TRUE)
rustscore::multilabel_hamming_distance(y_true = y_true, y_pred = y_pred, num_labels = 3)
```

Expected result is `0.44444444`.

### multilabel_jaccard_index

Use indicator tensors (N, C, ...) with the label axis second. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. Reduce with micro, macro, weighted, or none. Weighted uses target support. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>J</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`multilabel_jaccard_index(y_true, y_pred, *, num_labels, threshold=0.5, average='macro', ignore_index=None, zero_division=0)`

```python
y_true = [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
y_pred = [[1, 1, 1], [0, 1, 0], [0, 0, 1]]
rustscore.multilabel_jaccard_index(y_true=y_true, y_pred=y_pred, num_labels=3)
```

```r
y_true <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 0, 0, 0, 1), nrow = 3, byrow = TRUE)
rustscore::multilabel_jaccard_index(y_true = y_true, y_pred = y_pred, num_labels = 3)
```

Expected result is `0.44444444`.

### multilabel_exact_match

Use indicator tensors (N, C, ...) with the label axis second. Floating predictions outside [0, 1] trigger sigmoid for the full tensor. A value is positive when strictly above threshold. Integer predictions are label decisions. A position is correct when every label at that position matches. Samplewise reports one score or one class vector per batch element and requires an extra spatial axis. ignore_index skips matching target values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>E</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><mo>&#x02200;</mo><mi>j</mi><mi>:</mi><msub><mi>Y</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><msub><mover><mi>Y</mi><mo>&#x0005E;</mo></mover><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`multilabel_exact_match(y_true, y_pred, *, num_labels, threshold=0.5, multidim_average='global', ignore_index=None)`

```python
y_true = [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
y_pred = [[1, 0, 1], [0, 1, 0], [0, 0, 1]]
rustscore.multilabel_exact_match(y_true=y_true, y_pred=y_pred, num_labels=3)
```

```r
y_true <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 0, 1, 0, 1, 0, 0, 0, 1), nrow = 3, byrow = TRUE)
rustscore::multilabel_exact_match(y_true = y_true, y_pred = y_pred, num_labels = 3)
```

Expected result is `0.33333333`.

### binary_auroc

Use paired target and score arrays (N, ...). If any scored value is outside [0, 1], apply sigmoid. Mask observations selected by ignore_index. Use exact distinct scores, an explicit threshold list, or an integer count of evenly spaced thresholds from zero to one. Fixed grids use TorchMetrics default float32 threshold precision. Use max_fpr to compute standardized partial AUROC.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">U</mi><mi mathvariant="normal">R</mi><mi mathvariant="normal">O</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><msubsup><mo>&#x0222B;</mo><mn>0</mn><mn>1</mn></msubsup><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>u</mi><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mi>d</mi><mi>u</mi></mrow></math></div>

`binary_auroc(y_true, y_pred, *, max_fpr=None, thresholds=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.1, 0.4, 0.35, 0.8]
rustscore.binary_auroc(y_true=y_true, y_pred=y_pred, max_fpr=0.5)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.1, 0.4, 0.35, 0.8)
rustscore::binary_auroc(y_true = y_true, y_pred = y_pred, max_fpr = 0.5)
```

Expected result is `0.66666667`.

### binary_average_precision

Use paired target and score arrays (N, ...). If any scored value is outside [0, 1], apply sigmoid. Mask observations selected by ignore_index. Use exact distinct scores, an explicit threshold list, or an integer count of evenly spaced thresholds from zero to one. Fixed grids use TorchMetrics default float32 threshold precision.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>j</mi></munder><mo stretchy="false">&#x00028;</mo><msub><mi>R</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mi>R</mi><mrow><mi>j</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00029;</mo><msub><mi>P</mi><mi>j</mi></msub></mrow></math></div>

`binary_average_precision(y_true, y_pred, *, thresholds=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.1, 0.4, 0.35, 0.8]
rustscore.binary_average_precision(y_true=y_true, y_pred=y_pred, thresholds=3)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.1, 0.4, 0.35, 0.8)
rustscore::binary_average_precision(y_true = y_true, y_pred = y_pred, thresholds = 3)
```

Expected result is `0.75`.

### binary_roc

Use paired target and score arrays (N, ...). If any scored value is outside [0, 1], apply sigmoid. Mask observations selected by ignore_index. Use exact distinct scores, an explicit threshold list, or an integer count of evenly spaced thresholds from zero to one. Fixed grids use TorchMetrics default float32 threshold precision. Return [FPR, TPR, thresholds].

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>T</mi><mi>N</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`binary_roc(y_true, y_pred, *, thresholds=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.1, 0.4, 0.35, 0.8]
rustscore.binary_roc(y_true=y_true, y_pred=y_pred, thresholds=3)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.1, 0.4, 0.35, 0.8)
rustscore::binary_roc(y_true = y_true, y_pred = y_pred, thresholds = 3)
```

Expected result is `[[0, 0, 1], [0, 0.5, 1], [1, 0.5, 0]]`.

### binary_precision_recall_curve

Use paired target and score arrays (N, ...). If any scored value is outside [0, 1], apply sigmoid. Mask observations selected by ignore_index. Use exact distinct scores, an explicit threshold list, or an integer count of evenly spaced thresholds from zero to one. Fixed grids use TorchMetrics default float32 threshold precision. Return [precision, recall, thresholds].

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mi>R</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`binary_precision_recall_curve(y_true, y_pred, *, thresholds=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.1, 0.4, 0.35, 0.8]
rustscore.binary_precision_recall_curve(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.1, 0.4, 0.35, 0.8)
rustscore::binary_precision_recall_curve(y_true = y_true, y_pred = y_pred)
```

Expected result is `[[0.5, 0.66666667, 0.5, 1, 1], [1, 1, 0.5, 0.5, 0], [0.1, 0.35, 0.4, 0.8]]`.

### binary_calibration_error

Use paired target and score arrays (N, ...). If any scored value is outside [0, 1], apply sigmoid. Mask observations selected by ignore_index. Compare each bin’s mean probability of the event to its event frequency. Choose l1, l2, or max across uniform confidence bins.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>j</mi></munder><mfrac><mrow><msub><mi>n</mi><mi>j</mi></msub></mrow><mrow><mi>N</mi></mrow></mfrac><mo stretchy="false">&#x0007C;</mo><msub><mover><mi>c</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>j</mi></msub><mo>&#x02212;</mo><msub><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>j</mi></msub><mo stretchy="false">&#x0007C;</mo><mo>&#x0002C;</mo><mspace width="2em" /><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><msqrt><mrow><msub><mo>&#x02211;</mo><mi>j</mi></msub><mfrac><mrow><msub><mi>n</mi><mi>j</mi></msub></mrow><mrow><mi>N</mi></mrow></mfrac><mo stretchy="false">&#x00028;</mo><msub><mover><mi>c</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>j</mi></msub><mo>&#x02212;</mo><msub><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>j</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></msqrt></mrow></math></div>

`binary_calibration_error(y_true, y_pred, *, n_bins=15, norm='l1', ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.1, 0.4, 0.35, 0.8]
rustscore.binary_calibration_error(y_true=y_true, y_pred=y_pred, n_bins=2)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.1, 0.4, 0.35, 0.8)
rustscore::binary_calibration_error(y_true = y_true, y_pred = y_pred, n_bins = 2)
```

Expected result is `0.0875`.

### multiclass_auroc

Use score tensors (N, C, ...) and zero-based integer targets (N, ...). If any scored value is outside [0, 1], apply softmax across the classes. Mask observations selected by ignore_index. Use exact distinct scores, an explicit threshold list, or an integer count of evenly spaced thresholds from zero to one. Fixed grids use TorchMetrics default float32 threshold precision. Reduce one-vs-rest scores with macro, weighted, or none.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">U</mi><mi mathvariant="normal">R</mi><mi mathvariant="normal">O</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><msubsup><mo>&#x0222B;</mo><mn>0</mn><mn>1</mn></msubsup><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>u</mi><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mi>d</mi><mi>u</mi></mrow></math></div>

`multiclass_auroc(y_true, y_pred, *, num_classes, average='macro', thresholds=None, ignore_index=None)`

```python
y_true = [0, 1, 2, 1]
y_pred = [[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2]]
rustscore.multiclass_auroc(y_true=y_true, y_pred=y_pred, num_classes=3)
```

```r
y_true <- c(0, 1, 2, 1)
y_pred <- matrix(c(0.6, 0.3, 0.1, 0.3, 0.4, 0.3, 0.1, 0.7, 0.2, 0.2, 0.6, 0.2), nrow = 4, byrow = TRUE)
rustscore::multiclass_auroc(y_true = y_true, y_pred = y_pred, num_classes = 3)
```

Expected result is `0.66666667`.

### multiclass_average_precision

Use score tensors (N, C, ...) and zero-based integer targets (N, ...). If any scored value is outside [0, 1], apply softmax across the classes. Mask observations selected by ignore_index. Use exact distinct scores, an explicit threshold list, or an integer count of evenly spaced thresholds from zero to one. Fixed grids use TorchMetrics default float32 threshold precision. Reduce one-vs-rest scores with macro, weighted, or none.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>j</mi></munder><mo stretchy="false">&#x00028;</mo><msub><mi>R</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mi>R</mi><mrow><mi>j</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00029;</mo><msub><mi>P</mi><mi>j</mi></msub></mrow></math></div>

`multiclass_average_precision(y_true, y_pred, *, num_classes, average='macro', thresholds=None, ignore_index=None)`

```python
y_true = [0, 1, 2, 1]
y_pred = [[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2]]
rustscore.multiclass_average_precision(y_true=y_true, y_pred=y_pred, num_classes=3, average='weighted')
```

```r
y_true <- c(0, 1, 2, 1)
y_pred <- matrix(c(0.6, 0.3, 0.1, 0.3, 0.4, 0.3, 0.1, 0.7, 0.2, 0.2, 0.6, 0.2), nrow = 4, byrow = TRUE)
rustscore::multiclass_average_precision(y_true = y_true, y_pred = y_pred, num_classes = 3, average = "weighted")
```

Expected result is `0.625`.

### multiclass_roc

Use score tensors (N, C, ...) and zero-based integer targets (N, ...). If any scored value is outside [0, 1], apply softmax across the classes. Mask observations selected by ignore_index. Use exact distinct scores, an explicit threshold list, or an integer count of evenly spaced thresholds from zero to one. Fixed grids use TorchMetrics default float32 threshold precision. Return [FPR, TPR, thresholds]. Class-wise output shares a single threshold vector for a fixed grid and uses one vector per class otherwise. Choose micro or macro for a single curve, or none for each class.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>T</mi><mi>N</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`multiclass_roc(y_true, y_pred, *, num_classes, thresholds=None, average=None, ignore_index=None)`

```python
y_true = [0, 1, 2, 1]
y_pred = [[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2]]
rustscore.multiclass_roc(y_true=y_true, y_pred=y_pred, num_classes=3, thresholds=3)
```

```r
y_true <- c(0, 1, 2, 1)
y_pred <- matrix(c(0.6, 0.3, 0.1, 0.3, 0.4, 0.3, 0.1, 0.7, 0.2, 0.2, 0.6, 0.2), nrow = 4, byrow = TRUE)
rustscore::multiclass_roc(y_true = y_true, y_pred = y_pred, num_classes = 3, thresholds = 3)
```

Expected result is `[[[0, 0, 1], [0, 0.5, 1], [0, 0, 1]], [[0, 1, 1], [0, 0.5, 1], [0, 0, 1]], [1, 0.5, 0]]`.

### multiclass_precision_recall_curve

Use score tensors (N, C, ...) and zero-based integer targets (N, ...). If any scored value is outside [0, 1], apply softmax across the classes. Mask observations selected by ignore_index. Use exact distinct scores, an explicit threshold list, or an integer count of evenly spaced thresholds from zero to one. Fixed grids use TorchMetrics default float32 threshold precision. Return [precision, recall, thresholds]. Class-wise output shares a single threshold vector for a fixed grid and uses one vector per class otherwise. Choose micro or macro for a single curve, or none for each class.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mi>R</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`multiclass_precision_recall_curve(y_true, y_pred, *, num_classes, thresholds=None, average=None, ignore_index=None)`

```python
y_true = [0, 1, 2, 1]
y_pred = [[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2]]
rustscore.multiclass_precision_recall_curve(y_true=y_true, y_pred=y_pred, num_classes=3, thresholds=3, average='micro')
```

```r
y_true <- c(0, 1, 2, 1)
y_pred <- matrix(c(0.6, 0.3, 0.1, 0.3, 0.4, 0.3, 0.1, 0.7, 0.2, 0.2, 0.6, 0.2), nrow = 4, byrow = TRUE)
rustscore::multiclass_precision_recall_curve(y_true = y_true, y_pred = y_pred, num_classes = 3, thresholds = 3, average = "micro")
```

Expected result is `[[0.33333333, 0.66666667, NaN, 1], [1, 0.5, 0, 0], [0, 0.5, 1]]`.

### multiclass_calibration_error

Use score tensors (N, C, ...) and zero-based integer targets (N, ...). If any scored value is outside [0, 1], apply softmax across the classes. Mask observations selected by ignore_index. Compare each bin’s mean top-class confidence to its accuracy. Choose l1, l2, or max across uniform confidence bins. The example compares the analytic value with the mixed-precision bin accumulation used by the upstream calculation.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>j</mi></munder><mfrac><mrow><msub><mi>n</mi><mi>j</mi></msub></mrow><mrow><mi>N</mi></mrow></mfrac><mo stretchy="false">&#x0007C;</mo><msub><mover><mi>c</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>j</mi></msub><mo>&#x02212;</mo><msub><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>j</mi></msub><mo stretchy="false">&#x0007C;</mo><mo>&#x0002C;</mo><mspace width="2em" /><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><msqrt><mrow><msub><mo>&#x02211;</mo><mi>j</mi></msub><mfrac><mrow><msub><mi>n</mi><mi>j</mi></msub></mrow><mrow><mi>N</mi></mrow></mfrac><mo stretchy="false">&#x00028;</mo><msub><mover><mi>c</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>j</mi></msub><mo>&#x02212;</mo><msub><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>j</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></msqrt></mrow></math></div>

`multiclass_calibration_error(y_true, y_pred, *, num_classes, n_bins=15, norm='l1', ignore_index=None)`

```python
y_true = [0, 1, 2, 1]
y_pred = [[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2]]
rustscore.multiclass_calibration_error(y_true=y_true, y_pred=y_pred, num_classes=3, n_bins=2, norm='l2')
```

```r
y_true <- c(0, 1, 2, 1)
y_pred <- matrix(c(0.6, 0.3, 0.1, 0.3, 0.4, 0.3, 0.1, 0.7, 0.2, 0.2, 0.6, 0.2), nrow = 4, byrow = TRUE)
rustscore::multiclass_calibration_error(y_true = y_true, y_pred = y_pred, num_classes = 3, n_bins = 2, norm = "l2")
```

Expected result is `0.30138569`.

The absolute tolerance for this example is `1e-08`.

### multilabel_auroc

Use score and indicator tensors (N, C, ...). If any scored value is outside [0, 1], apply sigmoid. Mask observations selected by ignore_index. Use exact distinct scores, an explicit threshold list, or an integer count of evenly spaced thresholds from zero to one. Fixed grids use TorchMetrics default float32 threshold precision. Reduce one-vs-rest scores with micro, macro, weighted, or none.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">U</mi><mi mathvariant="normal">R</mi><mi mathvariant="normal">O</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><msubsup><mo>&#x0222B;</mo><mn>0</mn><mn>1</mn></msubsup><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>u</mi><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mi>d</mi><mi>u</mi></mrow></math></div>

`multilabel_auroc(y_true, y_pred, *, num_labels, average='macro', thresholds=None, ignore_index=None)`

```python
y_true = [[1, 0], [0, 1], [1, 1]]
y_pred = [[0.8, 0.3], [0.4, 0.9], [0.35, 0.2]]
rustscore.multilabel_auroc(y_true=y_true, y_pred=y_pred, num_labels=2, average='micro')
```

```r
y_true <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0.8, 0.3, 0.4, 0.9, 0.35, 0.2), nrow = 3, byrow = TRUE)
rustscore::multilabel_auroc(y_true = y_true, y_pred = y_pred, num_labels = 2, average = "micro")
```

Expected result is `0.625`.

### multilabel_average_precision

Use score and indicator tensors (N, C, ...). If any scored value is outside [0, 1], apply sigmoid. Mask observations selected by ignore_index. Use exact distinct scores, an explicit threshold list, or an integer count of evenly spaced thresholds from zero to one. Fixed grids use TorchMetrics default float32 threshold precision. Reduce one-vs-rest scores with micro, macro, weighted, or none.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>j</mi></munder><mo stretchy="false">&#x00028;</mo><msub><mi>R</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mi>R</mi><mrow><mi>j</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00029;</mo><msub><mi>P</mi><mi>j</mi></msub></mrow></math></div>

`multilabel_average_precision(y_true, y_pred, *, num_labels, average='macro', thresholds=None, ignore_index=None)`

```python
y_true = [[1, 0], [0, 1], [1, 1]]
y_pred = [[0.8, 0.3], [0.4, 0.9], [0.35, 0.2]]
rustscore.multilabel_average_precision(y_true=y_true, y_pred=y_pred, num_labels=2)
```

```r
y_true <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0.8, 0.3, 0.4, 0.9, 0.35, 0.2), nrow = 3, byrow = TRUE)
rustscore::multilabel_average_precision(y_true = y_true, y_pred = y_pred, num_labels = 2)
```

Expected result is `0.83333333`.

### multilabel_roc

Use score and indicator tensors (N, C, ...). If any scored value is outside [0, 1], apply sigmoid. Mask observations selected by ignore_index. Use exact distinct scores, an explicit threshold list, or an integer count of evenly spaced thresholds from zero to one. Fixed grids use TorchMetrics default float32 threshold precision. Return [FPR, TPR, thresholds]. Class-wise output shares a single threshold vector for a fixed grid and uses one vector per class otherwise.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>T</mi><mi>N</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`multilabel_roc(y_true, y_pred, *, num_labels, thresholds=None, ignore_index=None)`

```python
y_true = [[1, 0], [0, 1], [1, 1]]
y_pred = [[0.8, 0.3], [0.4, 0.9], [0.35, 0.2]]
thresholds = [0.25, 0.5, 0.75]
rustscore.multilabel_roc(y_true=y_true, y_pred=y_pred, num_labels=2, thresholds=thresholds)
```

```r
y_true <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0.8, 0.3, 0.4, 0.9, 0.35, 0.2), nrow = 3, byrow = TRUE)
thresholds <- c(0.25, 0.5, 0.75)
rustscore::multilabel_roc(y_true = y_true, y_pred = y_pred, num_labels = 2, thresholds = thresholds)
```

Expected result is `[[[0, 0, 1], [0, 0, 1]], [[0.5, 0.5, 1], [0.5, 0.5, 0.5]], [0.75, 0.5, 0.25]]`.

### multilabel_precision_recall_curve

Use score and indicator tensors (N, C, ...). If any scored value is outside [0, 1], apply sigmoid. Mask observations selected by ignore_index. Use exact distinct scores, an explicit threshold list, or an integer count of evenly spaced thresholds from zero to one. Fixed grids use TorchMetrics default float32 threshold precision. Return [precision, recall, thresholds]. Class-wise output shares a single threshold vector for a fixed grid and uses one vector per class otherwise.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mi>R</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`multilabel_precision_recall_curve(y_true, y_pred, *, num_labels, thresholds=None, ignore_index=None)`

```python
y_true = [[1, 0], [0, 1], [1, 1]]
y_pred = [[0.8, 0.3], [0.4, 0.9], [0.35, 0.2]]
rustscore.multilabel_precision_recall_curve(y_true=y_true, y_pred=y_pred, num_labels=2)
```

```r
y_true <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0.8, 0.3, 0.4, 0.9, 0.35, 0.2), nrow = 3, byrow = TRUE)
rustscore::multilabel_precision_recall_curve(y_true = y_true, y_pred = y_pred, num_labels = 2)
```

Expected result is `[[[0.66666667, 0.5, 1, 1], [0.66666667, 0.5, 1, 1]], [[1, 0.5, 0.5, 0], [1, 0.5, 0.5, 0]], [[0.35, 0.4, 0.8], [0.2, 0.3, 0.9]]]`.

### binary_eer

Choose the first ROC point minimizing the absolute gap between the false positive and false negative rates, then average those two rates. Supply paired score and label arrays (N, ...). Fixed threshold grids use TorchMetrics default float32 precision.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><msup><mi>t</mi><mo>&#x022C6;</mo></msup><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><msup><mi>t</mi><mo>&#x022C6;</mo></msup><mo stretchy="false">&#x00029;</mo></mrow><mn>2</mn></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msup><mi>t</mi><mo>&#x022C6;</mo></msup><mo>&#x02208;</mo><mi>\arg</mi><msub><mo>min</mo><mi>t</mi></msub><mo stretchy="false">&#x0007C;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007C;</mo></mrow></math></div>

`binary_eer(y_true, y_pred, *, thresholds=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.1, 0.4, 0.35, 0.8]
rustscore.binary_eer(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.1, 0.4, 0.35, 0.8)
rustscore::binary_eer(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.5`.

### binary_logauc

Integrate true-positive rate over log10 false-positive rate within fpr_range, then divide by the log width. Exact curves need negative targets for interior FPR bounds. Repeated FPR values in a fixed grid can yield Inf or NaN. Supply paired score and label arrays (N, ...). Fixed threshold grids use TorchMetrics default float32 precision.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">l</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">g</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">U</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msubsup><mo>&#x0222B;</mo><mrow><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mi>a</mi></mrow><mrow><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mi>b</mi></mrow></msubsup><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><msup><mn>10</mn><mi>u</mi></msup><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mi>d</mi><mi>u</mi></mrow><mrow><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>b</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>a</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`binary_logauc(y_true, y_pred, *, fpr_range=[0.001, 0.1], thresholds=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.1, 0.4, 0.35, 0.8]
fpr_range = [0.01, 0.1]
rustscore.binary_logauc(y_true=y_true, y_pred=y_pred, fpr_range=fpr_range)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.1, 0.4, 0.35, 0.8)
fpr_range <- c(0.01, 0.1)
rustscore::binary_logauc(y_true = y_true, y_pred = y_pred, fpr_range = fpr_range)
```

Expected result is `0.5`.

### binary_precision_at_fixed_recall

Find the highest precision among thresholds whose recall reaches min_recall. Supply paired score and label arrays (N, ...). Return [score, threshold]. Ties favor a higher constrained rate and then a higher threshold. Zero returns a NaN threshold. Fixed threshold grids use TorchMetrics default float32 precision. The reference curve uses float32 rate accumulation.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>t</mi><mi>:</mi><mspace width="0.278em" /><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">l</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>r</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`binary_precision_at_fixed_recall(y_true, y_pred, *, min_recall, thresholds=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.1, 0.4, 0.35, 0.8]
rustscore.binary_precision_at_fixed_recall(y_true=y_true, y_pred=y_pred, min_recall=0.75)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.1, 0.4, 0.35, 0.8)
rustscore::binary_precision_at_fixed_recall(y_true = y_true, y_pred = y_pred, min_recall = 0.75)
```

Expected result is `[0.66666667, 0.35]`.

The absolute tolerance for this example is `5e-08`.

### binary_recall_at_fixed_precision

Find the highest recall among thresholds whose precision reaches min_precision. Supply paired score and label arrays (N, ...). Return [score, threshold]. Ties favor a higher constrained rate and then a higher threshold. Zero returns a NaN threshold. Fixed threshold grids use TorchMetrics default float32 precision.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>t</mi><mi>:</mi><mspace width="0.278em" /><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>p</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">l</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`binary_recall_at_fixed_precision(y_true, y_pred, *, min_precision, thresholds=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.1, 0.4, 0.35, 0.8]
rustscore.binary_recall_at_fixed_precision(y_true=y_true, y_pred=y_pred, min_precision=0.9)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.1, 0.4, 0.35, 0.8)
rustscore::binary_recall_at_fixed_precision(y_true = y_true, y_pred = y_pred, min_precision = 0.9)
```

Expected result is `[0.5, 0.8]`.

### binary_sensitivity_at_specificity

Find the highest sensitivity among ROC thresholds whose specificity reaches min_specificity. Supply paired score and label arrays (N, ...). Return [score, threshold]. A tie keeps the first ROC point. An infeasible constraint returns [0, 1000000]. Fixed threshold grids use TorchMetrics default float32 precision.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>t</mi><mi>:</mi><mspace width="0.278em" /><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>s</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`binary_sensitivity_at_specificity(y_true, y_pred, *, min_specificity, thresholds=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.1, 0.4, 0.35, 0.8]
rustscore.binary_sensitivity_at_specificity(y_true=y_true, y_pred=y_pred, min_specificity=0.75)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.1, 0.4, 0.35, 0.8)
rustscore::binary_sensitivity_at_specificity(y_true = y_true, y_pred = y_pred, min_specificity = 0.75)
```

Expected result is `[0.5, 0.8]`.

### binary_specificity_at_sensitivity

Find the highest specificity among ROC thresholds whose sensitivity reaches min_sensitivity. Supply paired score and label arrays (N, ...). Return [score, threshold]. A tie keeps the first ROC point. An infeasible constraint returns [0, 1000000]. Fixed threshold grids use TorchMetrics default float32 precision.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>t</mi><mi>:</mi><mspace width="0.278em" /><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>s</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`binary_specificity_at_sensitivity(y_true, y_pred, *, min_sensitivity, thresholds=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.1, 0.4, 0.35, 0.8]
rustscore.binary_specificity_at_sensitivity(y_true=y_true, y_pred=y_pred, min_sensitivity=0.75)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.1, 0.4, 0.35, 0.8)
rustscore::binary_specificity_at_sensitivity(y_true = y_true, y_pred = y_pred, min_sensitivity = 0.75)
```

Expected result is `[0.5, 0.35]`.

### multiclass_eer

Choose the first ROC point minimizing the absolute gap between the false positive and false negative rates, then average those two rates. Supply scores (N, C, ...) and zero-based class labels (N, ...). Supports either one score per class or micro and macro ROC reduction. Fixed threshold grids use TorchMetrics default float32 precision. The reference curve uses float32 rate accumulation.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><msup><mi>t</mi><mo>&#x022C6;</mo></msup><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><msup><mi>t</mi><mo>&#x022C6;</mo></msup><mo stretchy="false">&#x00029;</mo></mrow><mn>2</mn></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msup><mi>t</mi><mo>&#x022C6;</mo></msup><mo>&#x02208;</mo><mi>\arg</mi><msub><mo>min</mo><mi>t</mi></msub><mo stretchy="false">&#x0007C;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007C;</mo></mrow></math></div>

`multiclass_eer(y_true, y_pred, *, num_classes, thresholds=None, average=None, ignore_index=None)`

```python
y_true = [0, 1, 2, 1]
y_pred = [[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2]]
rustscore.multiclass_eer(y_true=y_true, y_pred=y_pred, num_classes=3)
```

```r
y_true <- c(0, 1, 2, 1)
y_pred <- matrix(c(0.6, 0.3, 0.1, 0.3, 0.4, 0.3, 0.1, 0.7, 0.2, 0.2, 0.6, 0.2), nrow = 4, byrow = TRUE)
rustscore::multiclass_eer(y_true = y_true, y_pred = y_pred, num_classes = 3)
```

Expected result is `[0, 0.5, 0.66666667]`.

The absolute tolerance for this example is `5e-08`.

### multiclass_logauc

Integrate true-positive rate over log10 false-positive rate within fpr_range, then divide by the log width. Exact curves need negative targets for interior FPR bounds. Repeated FPR values in a fixed grid can yield Inf or NaN. Supply scores (N, C, ...) and zero-based class labels (N, ...). Use macro to average the one-vs-rest areas or none to return each area. Fixed threshold grids use TorchMetrics default float32 precision.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">l</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">g</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">U</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msubsup><mo>&#x0222B;</mo><mrow><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mi>a</mi></mrow><mrow><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mi>b</mi></mrow></msubsup><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><msup><mn>10</mn><mi>u</mi></msup><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mi>d</mi><mi>u</mi></mrow><mrow><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>b</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>a</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`multiclass_logauc(y_true, y_pred, *, num_classes, fpr_range=[0.001, 0.1], average='macro', thresholds=None, ignore_index=None)`

```python
y_true = [0, 1, 2, 1]
y_pred = [[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2]]
rustscore.multiclass_logauc(y_true=y_true, y_pred=y_pred, num_classes=3)
```

```r
y_true <- c(0, 1, 2, 1)
y_pred <- matrix(c(0.6, 0.3, 0.1, 0.3, 0.4, 0.3, 0.1, 0.7, 0.2, 0.2, 0.6, 0.2), nrow = 4, byrow = TRUE)
rustscore::multiclass_logauc(y_true = y_true, y_pred = y_pred, num_classes = 3)
```

Expected result is `0.33333333`.

### multiclass_precision_at_fixed_recall

Find the highest precision among thresholds whose recall reaches min_recall. Supply scores (N, C, ...) and zero-based class labels (N, ...). Return two vectors [scores, thresholds] in class order. Ties favor a higher constrained rate and then a higher threshold. Zero returns a NaN threshold. Fixed threshold grids use TorchMetrics default float32 precision. The reference curve uses float32 rate accumulation.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>t</mi><mi>:</mi><mspace width="0.278em" /><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">l</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>r</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`multiclass_precision_at_fixed_recall(y_true, y_pred, *, num_classes, min_recall, thresholds=None, ignore_index=None)`

```python
y_true = [0, 1, 2, 1]
y_pred = [[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2]]
rustscore.multiclass_precision_at_fixed_recall(y_true=y_true, y_pred=y_pred, num_classes=3, min_recall=0.75)
```

```r
y_true <- c(0, 1, 2, 1)
y_pred <- matrix(c(0.6, 0.3, 0.1, 0.3, 0.4, 0.3, 0.1, 0.7, 0.2, 0.2, 0.6, 0.2), nrow = 4, byrow = TRUE)
rustscore::multiclass_precision_at_fixed_recall(y_true = y_true, y_pred = y_pred, num_classes = 3, min_recall = 0.75)
```

Expected result is `[[1, 0.66666667, 0.33333333], [0.6, 0.4, 0.2]]`.

The absolute tolerance for this example is `5e-08`.

### multiclass_recall_at_fixed_precision

Find the highest recall among thresholds whose precision reaches min_precision. Supply scores (N, C, ...) and zero-based class labels (N, ...). Return two vectors [scores, thresholds] in class order. Ties favor a higher constrained rate and then a higher threshold. Zero returns a NaN threshold. Fixed threshold grids use TorchMetrics default float32 precision.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>t</mi><mi>:</mi><mspace width="0.278em" /><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>p</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">l</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`multiclass_recall_at_fixed_precision(y_true, y_pred, *, num_classes, min_precision, thresholds=None, ignore_index=None)`

```python
y_true = [0, 1, 2, 1]
y_pred = [[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2]]
rustscore.multiclass_recall_at_fixed_precision(y_true=y_true, y_pred=y_pred, num_classes=3, min_precision=0.9)
```

```r
y_true <- c(0, 1, 2, 1)
y_pred <- matrix(c(0.6, 0.3, 0.1, 0.3, 0.4, 0.3, 0.1, 0.7, 0.2, 0.2, 0.6, 0.2), nrow = 4, byrow = TRUE)
rustscore::multiclass_recall_at_fixed_precision(y_true = y_true, y_pred = y_pred, num_classes = 3, min_precision = 0.9)
```

Expected result is `[[1, 0, 0], [0.6, NaN, NaN]]`.

### multiclass_sensitivity_at_specificity

Find the highest sensitivity among ROC thresholds whose specificity reaches min_specificity. Supply scores (N, C, ...) and zero-based class labels (N, ...). Return two vectors [scores, thresholds] in class order. A tie keeps the first ROC point. An infeasible constraint returns [0, 1000000]. Fixed threshold grids use TorchMetrics default float32 precision.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>t</mi><mi>:</mi><mspace width="0.278em" /><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>s</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`multiclass_sensitivity_at_specificity(y_true, y_pred, *, num_classes, min_specificity, thresholds=None, ignore_index=None)`

```python
y_true = [0, 1, 2, 1]
y_pred = [[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2]]
rustscore.multiclass_sensitivity_at_specificity(y_true=y_true, y_pred=y_pred, num_classes=3, min_specificity=0.75)
```

```r
y_true <- c(0, 1, 2, 1)
y_pred <- matrix(c(0.6, 0.3, 0.1, 0.3, 0.4, 0.3, 0.1, 0.7, 0.2, 0.2, 0.6, 0.2), nrow = 4, byrow = TRUE)
rustscore::multiclass_sensitivity_at_specificity(y_true = y_true, y_pred = y_pred, num_classes = 3, min_specificity = 0.75)
```

Expected result is `[[1, 0, 0], [0.6, 1, 1]]`.

### multiclass_specificity_at_sensitivity

Find the highest specificity among ROC thresholds whose sensitivity reaches min_sensitivity. Supply scores (N, C, ...) and zero-based class labels (N, ...). Return two vectors [scores, thresholds] in class order. A tie keeps the first ROC point. An infeasible constraint returns [0, 1000000]. Fixed threshold grids use TorchMetrics default float32 precision. The reference curve uses float32 rate accumulation.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>t</mi><mi>:</mi><mspace width="0.278em" /><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>s</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`multiclass_specificity_at_sensitivity(y_true, y_pred, *, num_classes, min_sensitivity, thresholds=None, ignore_index=None)`

```python
y_true = [0, 1, 2, 1]
y_pred = [[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2]]
rustscore.multiclass_specificity_at_sensitivity(y_true=y_true, y_pred=y_pred, num_classes=3, min_sensitivity=0.75)
```

```r
y_true <- c(0, 1, 2, 1)
y_pred <- matrix(c(0.6, 0.3, 0.1, 0.3, 0.4, 0.3, 0.1, 0.7, 0.2, 0.2, 0.6, 0.2), nrow = 4, byrow = TRUE)
rustscore::multiclass_specificity_at_sensitivity(y_true = y_true, y_pred = y_pred, num_classes = 3, min_sensitivity = 0.75)
```

Expected result is `[[1, 0.5, 0.33333333], [0.6, 0.4, 0.2]]`.

The absolute tolerance for this example is `5e-08`.

### multilabel_eer

Choose the first ROC point minimizing the absolute gap between the false positive and false negative rates, then average those two rates. Supply matching score and label tensors (N, C, ...). Fixed threshold grids use TorchMetrics default float32 precision.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><msup><mi>t</mi><mo>&#x022C6;</mo></msup><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><msup><mi>t</mi><mo>&#x022C6;</mo></msup><mo stretchy="false">&#x00029;</mo></mrow><mn>2</mn></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msup><mi>t</mi><mo>&#x022C6;</mo></msup><mo>&#x02208;</mo><mi>\arg</mi><msub><mo>min</mo><mi>t</mi></msub><mo stretchy="false">&#x0007C;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007C;</mo></mrow></math></div>

`multilabel_eer(y_true, y_pred, *, num_labels, thresholds=None, ignore_index=None)`

```python
y_true = [[1, 0], [0, 1], [1, 1]]
y_pred = [[0.8, 0.3], [0.4, 0.9], [0.35, 0.2]]
rustscore.multilabel_eer(y_true=y_true, y_pred=y_pred, num_labels=2)
```

```r
y_true <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0.8, 0.3, 0.4, 0.9, 0.35, 0.2), nrow = 3, byrow = TRUE)
rustscore::multilabel_eer(y_true = y_true, y_pred = y_pred, num_labels = 2)
```

Expected result is `[0.25, 0.25]`.

### multilabel_logauc

Integrate true-positive rate over log10 false-positive rate within fpr_range, then divide by the log width. Exact curves need negative targets for interior FPR bounds. Repeated FPR values in a fixed grid can yield Inf or NaN. Supply matching score and label tensors (N, C, ...). Use macro to average the one-vs-rest areas or none to return each area. Fixed threshold grids use TorchMetrics default float32 precision.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">l</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">g</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">U</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msubsup><mo>&#x0222B;</mo><mrow><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mi>a</mi></mrow><mrow><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mi>b</mi></mrow></msubsup><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><msup><mn>10</mn><mi>u</mi></msup><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mi>d</mi><mi>u</mi></mrow><mrow><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>b</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>a</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`multilabel_logauc(y_true, y_pred, *, num_labels, fpr_range=[0.001, 0.1], average='macro', thresholds=None, ignore_index=None)`

```python
y_true = [[1, 0], [0, 1], [1, 1]]
y_pred = [[0.8, 0.3], [0.4, 0.9], [0.35, 0.2]]
rustscore.multilabel_logauc(y_true=y_true, y_pred=y_pred, num_labels=2)
```

```r
y_true <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0.8, 0.3, 0.4, 0.9, 0.35, 0.2), nrow = 3, byrow = TRUE)
rustscore::multilabel_logauc(y_true = y_true, y_pred = y_pred, num_labels = 2)
```

Expected result is `0.5`.

### multilabel_precision_at_fixed_recall

Find the highest precision among thresholds whose recall reaches min_recall. Supply matching score and label tensors (N, C, ...). Return two vectors [scores, thresholds] in class order. Ties favor a higher constrained rate and then a higher threshold. Zero returns a NaN threshold. Fixed threshold grids use TorchMetrics default float32 precision. The reference curve uses float32 rate accumulation.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>t</mi><mi>:</mi><mspace width="0.278em" /><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">l</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>r</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`multilabel_precision_at_fixed_recall(y_true, y_pred, *, num_labels, min_recall, thresholds=None, ignore_index=None)`

```python
y_true = [[1, 0], [0, 1], [1, 1]]
y_pred = [[0.8, 0.3], [0.4, 0.9], [0.35, 0.2]]
rustscore.multilabel_precision_at_fixed_recall(y_true=y_true, y_pred=y_pred, num_labels=2, min_recall=0.75)
```

```r
y_true <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0.8, 0.3, 0.4, 0.9, 0.35, 0.2), nrow = 3, byrow = TRUE)
rustscore::multilabel_precision_at_fixed_recall(y_true = y_true, y_pred = y_pred, num_labels = 2, min_recall = 0.75)
```

Expected result is `[[0.66666667, 0.66666667], [0.35, 0.2]]`.

The absolute tolerance for this example is `5e-08`.

### multilabel_recall_at_fixed_precision

Find the highest recall among thresholds whose precision reaches min_precision. Supply matching score and label tensors (N, C, ...). Return two vectors [scores, thresholds] in class order. Ties favor a higher constrained rate and then a higher threshold. Zero returns a NaN threshold. Fixed threshold grids use TorchMetrics default float32 precision.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>t</mi><mi>:</mi><mspace width="0.278em" /><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>p</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">l</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`multilabel_recall_at_fixed_precision(y_true, y_pred, *, num_labels, min_precision, thresholds=None, ignore_index=None)`

```python
y_true = [[1, 0], [0, 1], [1, 1]]
y_pred = [[0.8, 0.3], [0.4, 0.9], [0.35, 0.2]]
rustscore.multilabel_recall_at_fixed_precision(y_true=y_true, y_pred=y_pred, num_labels=2, min_precision=0.9)
```

```r
y_true <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0.8, 0.3, 0.4, 0.9, 0.35, 0.2), nrow = 3, byrow = TRUE)
rustscore::multilabel_recall_at_fixed_precision(y_true = y_true, y_pred = y_pred, num_labels = 2, min_precision = 0.9)
```

Expected result is `[[0.5, 0.5], [0.8, 0.9]]`.

### multilabel_sensitivity_at_specificity

Find the highest sensitivity among ROC thresholds whose specificity reaches min_specificity. Supply matching score and label tensors (N, C, ...). Return two vectors [scores, thresholds] in class order. A tie keeps the first ROC point. An infeasible constraint returns [0, 1000000]. Fixed threshold grids use TorchMetrics default float32 precision.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>t</mi><mi>:</mi><mspace width="0.278em" /><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>s</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`multilabel_sensitivity_at_specificity(y_true, y_pred, *, num_labels, min_specificity, thresholds=None, ignore_index=None)`

```python
y_true = [[1, 0], [0, 1], [1, 1]]
y_pred = [[0.8, 0.3], [0.4, 0.9], [0.35, 0.2]]
rustscore.multilabel_sensitivity_at_specificity(y_true=y_true, y_pred=y_pred, num_labels=2, min_specificity=0.75)
```

```r
y_true <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0.8, 0.3, 0.4, 0.9, 0.35, 0.2), nrow = 3, byrow = TRUE)
rustscore::multilabel_sensitivity_at_specificity(y_true = y_true, y_pred = y_pred, num_labels = 2, min_specificity = 0.75)
```

Expected result is `[[0.5, 0.5], [0.8, 0.9]]`.

### multilabel_specificity_at_sensitivity

Find the highest specificity among ROC thresholds whose sensitivity reaches min_sensitivity. Supply matching score and label tensors (N, C, ...). Return two vectors [scores, thresholds] in class order. A tie keeps the first ROC point. An infeasible constraint returns [0, 1000000]. Fixed threshold grids use TorchMetrics default float32 precision.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>t</mi><mi>:</mi><mspace width="0.278em" /><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>s</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`multilabel_specificity_at_sensitivity(y_true, y_pred, *, num_labels, min_sensitivity, thresholds=None, ignore_index=None)`

```python
y_true = [[1, 0], [0, 1], [1, 1]]
y_pred = [[0.8, 0.3], [0.4, 0.9], [0.35, 0.2]]
rustscore.multilabel_specificity_at_sensitivity(y_true=y_true, y_pred=y_pred, num_labels=2, min_sensitivity=0.75)
```

```r
y_true <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0.8, 0.3, 0.4, 0.9, 0.35, 0.2), nrow = 3, byrow = TRUE)
rustscore::multilabel_specificity_at_sensitivity(y_true = y_true, y_pred = y_pred, num_labels = 2, min_sensitivity = 0.75)
```

Expected result is `[[0, 0], [0.35, 0.2]]`.

### classification_cost

For each observation, multiply every predicted probability by its cost for the observed class and sum. Average with case weights when supplied. The default cost is zero for a correct class and one otherwise. Supply a truth-by-prediction cost matrix in class order for custom costs. A binary score vector contains probabilities for event_level, with the complementary probability inferred.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">t</mi></mrow><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>w</mi></msub><munder><mo>&#x02211;</mo><mi>k</mi></munder><msub><mi>p</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><msub><mi>C</mi><mrow><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002C;</mo><mi>k</mi></mrow></msub></mrow></math></div>

`classification_cost(y_true, y_pred, *, costs=None, event_level='first', labels=None, case_weights=None, na_rm=True)`

Aliases include `classification_cost_vec`.

```python
y_true = ['z', 'm', 'a', 'z', 'm']
y_pred = [[0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.2, 0.5, 0.3], [0.4, 0.3, 0.3], [0.2, 0.6, 0.2]]
labels = ['z', 'a', 'm']
case_weights = [2, 1, 3, 0, 4]
costs = [[0, 2, 7], [5, 0, 1], [6, 4, 3]]
rustscore.classification_cost(y_true=y_true, y_pred=y_pred, labels=labels, case_weights=case_weights, costs=costs)
```

```r
y_true <- c("z", "m", "a", "z", "m")
y_pred <- matrix(c(0.7, 0.2, 0.1, 0.1, 0.1, 0.8, 0.2, 0.5, 0.3, 0.4, 0.3, 0.3, 0.2, 0.6, 0.2), nrow = 5, byrow = TRUE)
labels <- c("z", "a", "m")
case_weights <- c(2, 1, 3, 0, 4)
costs <- matrix(c(0, 2, 7, 5, 0, 1, 6, 4, 3), nrow = 3, byrow = TRUE)
rustscore::classification_cost(y_true = y_true, y_pred = y_pred, labels = labels, case_weights = case_weights, costs = costs)
```

Expected result is `2.63`.

### ranked_prob_score

For each row, compare cumulative class probabilities with cumulative one-hot truth. Sum squared differences, divide by the number of classes minus one, and average with optional case weights. Pass labels in ordinal order or use an ordered factor in R. With omitted labels, use ascending class order.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">S</mi></mrow><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>w</mi></msub><mfrac><mrow><msub><mo>&#x02211;</mo><mi>k</mi></msub><msup><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><msub><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x02264;</mo><mi>k</mi></mrow></msub><msub><mi>p</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02212;</mo><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">[</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02264;</mo><mi>k</mi><mo stretchy="false">]</mo><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mn>2</mn></msup></mrow><mrow><mi>K</mi><mo>&#x02212;</mo><mn>1</mn></mrow></mfrac></mrow></math></div>

`ranked_prob_score(y_true, y_pred, *, labels=None, case_weights=None, na_rm=True)`

Aliases include `ranked_prob_score_vec`.

```python
y_true = ['z', 'm', 'a', 'z', 'm']
y_pred = [[0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.2, 0.5, 0.3], [0.4, 0.3, 0.3], [0.2, 0.6, 0.2]]
labels = ['z', 'a', 'm']
case_weights = [2, 1, 3, 0, 4]
rustscore.ranked_prob_score(y_true=y_true, y_pred=y_pred, labels=labels, case_weights=case_weights)
```

```r
y_true <- c("z", "m", "a", "z", "m")
y_pred <- matrix(c(0.7, 0.2, 0.1, 0.1, 0.1, 0.8, 0.2, 0.5, 0.3, 0.4, 0.3, 0.3, 0.2, 0.6, 0.2), nrow = 5, byrow = TRUE)
labels <- c("z", "a", "m")
case_weights <- c(2, 1, 3, 0, 4)
rustscore::ranked_prob_score(y_true = y_true, y_pred = y_pred, labels = labels, case_weights = case_weights)
```

Expected result is `0.168`.

### brier_class

Average one-half of the squared Euclidean distance between each probability row and its one-hot reference. Binary score vectors use the probability of event_level and its complement. The one-half scaling also applies to multiclass inputs. Set labels to the class order of matrix columns.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">r</mi></mrow><mo>&#x0003D;</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><msub><mo>mean</mo><mi>w</mi></msub><munder><mo>&#x02211;</mo><mi>k</mi></munder><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x02212;</mo><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">[</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mi>k</mi><mo stretchy="false">]</mo><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></math></div>

`brier_class(y_true, y_pred, *, event_level='first', labels=None, case_weights=None, na_rm=True)`

Aliases include `brier_class_vec`.

```python
y_true = ['z', 'm', 'a', 'z', 'm']
y_pred = [[0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.2, 0.5, 0.3], [0.4, 0.3, 0.3], [0.2, 0.6, 0.2]]
labels = ['z', 'a', 'm']
case_weights = [2, 1, 3, 0, 4]
rustscore.brier_class(y_true=y_true, y_pred=y_pred, labels=labels, case_weights=case_weights)
```

```r
y_true <- c("z", "m", "a", "z", "m")
y_pred <- matrix(c(0.7, 0.2, 0.1, 0.1, 0.1, 0.8, 0.2, 0.5, 0.3, 0.4, 0.3, 0.3, 0.2, 0.6, 0.2), nrow = 5, byrow = TRUE)
labels <- c("z", "a", "m")
case_weights <- c(2, 1, 3, 0, 4)
rustscore::brier_class(y_true = y_true, y_pred = y_pred, labels = labels, case_weights = case_weights)
```

Expected result is `0.282`.

### mn_log_loss

Clip the probability assigned to the observed class between float64 epsilon and one minus epsilon. Take its negative natural logarithm. Report the weighted mean by default or the weighted sum with sum=True. Binary score vectors use the probability for event_level and its complement.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>L</mi><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>w</mi></msub><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mo>&#x02212;</mo><mi>log</mi><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mo>clip</mo><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mrow><mi>i</mi><mo>&#x0002C;</mo><msub><mi>y</mi><mi>i</mi></msub></mrow></msub><mo>&#x0002C;</mo><mi>&#x003F5;</mi><mo>&#x0002C;</mo><mn>1</mn><mo>&#x02212;</mo><mi>&#x003F5;</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo stretchy="true" fence="true" form="postfix">]</mo></mrow></mrow></math></div>

`mn_log_loss(y_true, y_pred, *, sum=False, event_level='first', labels=None, case_weights=None, na_rm=True)`

Aliases include `mn_log_loss_vec`.

```python
y_true = ['z', 'm', 'a', 'z', 'm']
y_pred = [[0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.2, 0.5, 0.3], [0.4, 0.3, 0.3], [0.2, 0.6, 0.2]]
labels = ['z', 'a', 'm']
case_weights = [2, 1, 3, 0, 4]
rustscore.mn_log_loss(y_true=y_true, y_pred=y_pred, sum=True, labels=labels, case_weights=case_weights)
```

```r
y_true <- c("z", "m", "a", "z", "m")
y_pred <- matrix(c(0.7, 0.2, 0.1, 0.1, 0.1, 0.8, 0.2, 0.5, 0.3, 0.4, 0.3, 0.3, 0.2, 0.6, 0.2), nrow = 5, byrow = TRUE)
labels <- c("z", "a", "m")
case_weights <- c(2, 1, 3, 0, 4)
rustscore::mn_log_loss(y_true = y_true, y_pred = y_pred, sum = TRUE, labels = labels, case_weights = case_weights)
```

Expected result is `9.4536866`.

### gain_curve

Group tied scores after sorting in descending order. Return four series with an origin row, in the order tested weight, event weight, tested percentage, and found percentage. Binary score vectors use event_level. A score matrix returns one group of four series per class in labels order, or ascending class order when labels are omitted.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>G</mi><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mn>100</mn><mspace width="0.167em" /><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">[</mo><msub><mi>p</mi><mi>i</mi></msub><mo>&#x02265;</mo><mi>s</mi><mo stretchy="false">]</mo><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">[</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mrow><mi mathvariant="normal">e</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">t</mi></mrow><mo stretchy="false">]</mo></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">[</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mrow><mi mathvariant="normal">e</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">t</mi></mrow><mo stretchy="false">]</mo></mrow></mfrac></mrow></math></div>

`gain_curve(y_true, y_pred, *, event_level='first', labels=None, case_weights=None, na_rm=True)`

```python
y_true = ['z', 'a', 'z', 'a', 'a', 'z']
y_pred = [1, 0, 0.9, 0.2, 0.6, 0.6]
labels = ['z', 'a']
case_weights = [2, 1, 1, 3, 2, 0]
rustscore.gain_curve(y_true=y_true, y_pred=y_pred, labels=labels, case_weights=case_weights)
```

```r
y_true <- c("z", "a", "z", "a", "a", "z")
y_pred <- c(1, 0, 0.9, 0.2, 0.6, 0.6)
labels <- c("z", "a")
case_weights <- c(2, 1, 1, 3, 2, 0)
rustscore::gain_curve(y_true = y_true, y_pred = y_pred, labels = labels, case_weights = case_weights)
```

Expected result is `[[0, 2, 3, 5, 8, 9], [0, 2, 3, 3, 3, 3], [0, 22.222222, 33.333333, 55.555556, 88.888889, 100], [0, 66.666667, 100, 100, 100, 100]]`.

### lift_curve

Build the gain curve and replace its fourth series with found percentage divided by tested percentage. Lift is NaN at the origin. A score matrix produces one group of four series per class in class order.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">L</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">t</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>G</mi><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mn>100</mn><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">[</mo><msub><mi>p</mi><mi>i</mi></msub><mo>&#x02265;</mo><mi>s</mi><mo stretchy="false">]</mo><mo>&#x0002F;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`lift_curve(y_true, y_pred, *, event_level='first', labels=None, case_weights=None, na_rm=True)`

```python
y_true = ['z', 'a', 'z', 'a', 'a', 'z']
y_pred = [1, 0, 0.9, 0.2, 0.6, 0.6]
labels = ['z', 'a']
case_weights = [2, 1, 1, 3, 2, 0]
rustscore.lift_curve(y_true=y_true, y_pred=y_pred, event_level='second', labels=labels, case_weights=case_weights)
```

```r
y_true <- c("z", "a", "z", "a", "a", "z")
y_pred <- c(1, 0, 0.9, 0.2, 0.6, 0.6)
labels <- c("z", "a")
case_weights <- c(2, 1, 1, 3, 2, 0)
rustscore::lift_curve(y_true = y_true, y_pred = y_pred, event_level = "second", labels = labels, case_weights = case_weights)
```

Expected result is `[[0, 2, 3, 5, 8, 9], [0, 0, 0, 2, 5, 6], [0, 22.222222, 33.333333, 55.555556, 88.888889, 100], [NaN, 0, 0, 0.6, 0.9375, 1]]`.

### roc_dist

Take the Euclidean norm of (one minus sensitivity, one minus specificity). For macro and macro-weighted estimators, compute the distance for each class and then average. Micro combines one-vs-rest counts before computing the distance.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>d</mi><mo>&#x0003D;</mo><msqrt><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mrow><mi mathvariant="normal">s</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mrow><mi mathvariant="normal">s</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></msqrt></mrow></math></div>

`roc_dist(y_true, y_pred, *, estimator=None, event_level='first', labels=None, case_weights=None, na_rm=True)`

Aliases include `roc_dist_vec`.

```python
y_true = ['z', 'm', 'a', 'z', 'm']
y_pred = ['a', 'm', 'm', 'z', 'z']
labels = ['z', 'a', 'm']
case_weights = [2, 1, 3, 0, 4]
rustscore.roc_dist(y_true=y_true, y_pred=y_pred, estimator='macro_weighted', labels=labels, case_weights=case_weights)
```

```r
y_true <- c("z", "m", "a", "z", "m")
y_pred <- c("a", "m", "m", "z", "z")
labels <- c("z", "a", "m")
case_weights <- c(2, 1, 3, 0, 4)
rustscore::roc_dist(y_true = y_true, y_pred = y_pred, estimator = "macro_weighted", labels = labels, case_weights = case_weights)
```

Expected result is `1.0356115`.

### evaluate_accuracy

Compare one class label or one complete indicator row per sample. With normalize=False return the sum of weights of matching samples. Otherwise divide by total sample weight.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>A</mi><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">[</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mover accent="true"><mrow><mi>y</mi></mrow><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">]</mo></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`evaluate_accuracy(y_true, y_pred, *, normalize=True, sample_weight=None)`

```python
y_true = [[0, 1], [1, 0]]
y_pred = [[0, 1], [1, 1]]
sample_weight = [2, 1]
rustscore.evaluate_accuracy(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight)
```

```r
y_true <- matrix(c(0, 1, 1, 0), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(0, 1, 1, 1), nrow = 2, byrow = TRUE)
sample_weight <- c(2, 1)
rustscore::evaluate_accuracy(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight)
```

Expected result is `0.66666667`.

### evaluate_precision

Divide true positives by predicted positives. For multilabel indicators select micro, macro, weighted, samples, or None. Select labels in the requested order. A one-label result is scalar. The warn fallback returns zero. Evaluate 0.4.6 returns a scalar for one selected label with NumPy 2.3.5. RustScore preserves that scalar when Evaluate raises a conversion error under NumPy 2.5.5.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow></mrow></mfrac></mrow></math></div>

`evaluate_precision(y_true, y_pred, *, labels=None, pos_label=1, average='binary', sample_weight=None, zero_division='warn')`

```python
y_true = [0, 0, 1, 1]
y_pred = [0, 1, 1, 1]
rustscore.evaluate_precision(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0, 1, 1, 1)
rustscore::evaluate_precision(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.66666667`.

### evaluate_recall

Divide true positives by actual positives. For multilabel indicators select micro, macro, weighted, samples, or None. Select labels in the requested order. A one-label result is scalar. The warn fallback returns zero. Evaluate 0.4.6 returns a scalar for one selected label with NumPy 2.3.5. RustScore preserves that scalar when Evaluate raises a conversion error under NumPy 2.5.5.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>R</mi><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></mfrac></mrow></math></div>

`evaluate_recall(y_true, y_pred, *, labels=None, pos_label=1, average='binary', sample_weight=None, zero_division='warn')`

```python
y_true = [0, 0, 1, 1]
y_pred = [0, 1, 1, 1]
rustscore.evaluate_recall(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0, 1, 1, 1)
rustscore::evaluate_recall(y_true = y_true, y_pred = y_pred)
```

Expected result is `1`.

### evaluate_f1

Calculate the harmonic mean of precision and recall for the selected labels. For multilabel indicators select micro, macro, weighted, samples, or None. A one-label result is scalar. Undefined F1 is zero. Evaluate 0.4.6 returns a scalar for one selected label with NumPy 2.3.5. RustScore preserves that scalar when Evaluate raises a conversion error under NumPy 2.5.5.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>F</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow></mrow><mrow><mn>2</mn><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></mfrac></mrow></math></div>

`evaluate_f1(y_true, y_pred, *, labels=None, pos_label=1, average='binary', sample_weight=None)`

```python
y_true = [[1, 0], [0, 1]]
y_pred = [[1, 1], [0, 1]]
rustscore.evaluate_f1(y_true=y_true, y_pred=y_pred, average='micro')
```

```r
y_true <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(1, 1, 0, 1), nrow = 2, byrow = TRUE)
rustscore::evaluate_f1(y_true = y_true, y_pred = y_pred, average = "micro")
```

Expected result is `0.8`.

### evaluate_matthews_correlation

Use multiclass Matthews correlation for a label vector. For a label matrix calculate Matthews correlation independently for each column. Return the scores in column order unless average is macro.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>c</mi><mi>s</mi><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>k</mi></msub><msub><mi>p</mi><mi>k</mi></msub><msub><mi>t</mi><mi>k</mi></msub></mrow><mrow><msqrt><mrow><mo stretchy="false">&#x00028;</mo><msup><mi>s</mi><mn>2</mn></msup><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>k</mi></msub><msubsup><mi>p</mi><mi>k</mi><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msup><mi>s</mi><mn>2</mn></msup><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>k</mi></msub><msubsup><mi>t</mi><mi>k</mi><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo></mrow></msqrt></mrow></mfrac></mrow></math></div>

`evaluate_matthews_correlation(y_true, y_pred, *, sample_weight=None, average=None)`

```python
y_true = [[0, 0], [1, 1], [1, 0]]
y_pred = [[0, 1], [1, 1], [1, 0]]
rustscore.evaluate_matthews_correlation(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- matrix(c(0, 0, 1, 1, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0, 1, 1, 1, 1, 0), nrow = 3, byrow = TRUE)
rustscore::evaluate_matthews_correlation(y_true = y_true, y_pred = y_pred)
```

Expected result is `[1, 0.5]`.

### evaluate_brier_score

Use the float32 probability storage convention. For a probability vector, score squared distance to the selected positive-class indicator. For a score matrix, compare with the target indicator matrix or sorted one-hot classes. Halve the sum of squared errors if there are two columns.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>B</mi><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><msub><mo>&#x02211;</mo><mi>k</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x02212;</mo><msub><mi>p</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow><mrow><mi>s</mi><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`evaluate_brier_score(y_true, y_pred, *, sample_weight=None, pos_label=1)`

```python
y_true = [[1, 1], [0, 0]]
y_pred = [[0.25, 0.75], [0.25, 0.75]]
rustscore.evaluate_brier_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- matrix(c(1, 1, 0, 0), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(0.25, 0.75, 0.25, 0.75), nrow = 2, byrow = TRUE)
rustscore::evaluate_brier_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.3125`.

### xnli_score

Return the proportion of equal labels. The default task compares integer labels. The sts-b configuration compares values after float32 storage conversion.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>A</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">[</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mover accent="true"><mrow><mi>y</mi></mrow><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">]</mo></mrow></math></div>

`xnli_score(y_true, y_pred, *, task='default')`

```python
y_true = [0, 1, 2]
y_pred = [0, 2, 2]
rustscore.xnli_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 1, 2)
y_pred <- c(0, 2, 2)
rustscore::xnli_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.66666667`.

### binary_stat_scores

Return TP, FP, TN, FN, and true-label support in that order. Target values equal to ignore_index are excluded. Floating predictions outside [0, 1] trigger sigmoid. Scores are positive strictly above threshold. Samplewise reduction requires a spatial axis and preserves the batch dimension.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">s</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">s</mi></mrow><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mi>T</mi><mi>P</mi><mo>&#x0002C;</mo><mi>F</mi><mi>P</mi><mo>&#x0002C;</mo><mi>T</mi><mi>N</mi><mo>&#x0002C;</mo><mi>F</mi><mi>N</mi><mo>&#x0002C;</mo><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`binary_stat_scores(y_true, y_pred, *, threshold=0.5, multidim_average='global', ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.2, 0.3, 0.4, 0.8]
rustscore.binary_stat_scores(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.2, 0.3, 0.4, 0.8)
rustscore::binary_stat_scores(y_true = y_true, y_pred = y_pred)
```

Expected result is `[1, 0, 2, 1, 2]`.

### binary_negative_predictive_value

Divide true negatives by predicted negatives, TN + FN. Target values equal to ignore_index are excluded. Floating predictions outside [0, 1] trigger sigmoid. Scores are positive strictly above threshold. Samplewise reduction requires a spatial axis and preserves the batch dimension.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">N</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">V</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`binary_negative_predictive_value(y_true, y_pred, *, threshold=0.5, multidim_average='global', ignore_index=None, zero_division=0)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.2, 0.3, 0.4, 0.8]
rustscore.binary_negative_predictive_value(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.2, 0.3, 0.4, 0.8)
rustscore::binary_negative_predictive_value(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.66666667`.

### binary_matthews_corrcoef

Compute correlation from observed agreement and actual and predicted label marginals. Target values equal to ignore_index are excluded. Floating predictions outside [0, 1] trigger sigmoid. Scores are positive strictly above threshold.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>c</mi><mi>s</mi><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>t</mi><mi>i</mi></msub><msub><mi>p</mi><mi>i</mi></msub></mrow><mrow><msqrt><mrow><mo stretchy="false">&#x00028;</mo><msup><mi>s</mi><mn>2</mn></msup><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msubsup><mi>t</mi><mi>i</mi><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msup><mi>s</mi><mn>2</mn></msup><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msubsup><mi>p</mi><mi>i</mi><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo></mrow></msqrt></mrow></mfrac></mrow></math></div>

`binary_matthews_corrcoef(y_true, y_pred, *, threshold=0.5, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.2, 0.3, 0.4, 0.8]
rustscore.binary_matthews_corrcoef(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.2, 0.3, 0.4, 0.8)
rustscore::binary_matthews_corrcoef(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.57735027`.

### binary_confusion_matrix

Rows are actual classes and columns are predicted classes. Normalize by true class, predicted class, or total with true, pred, or all. Target values equal to ignore_index are excluded. Floating predictions outside [0, 1] trigger sigmoid. Scores are positive strictly above threshold.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>C</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>k</mi></munder><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>k</mi></msub><mo>&#x0003D;</mo><mi>i</mi><mo>&#x0002C;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>k</mi></msub><mo>&#x0003D;</mo><mi>j</mi><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`binary_confusion_matrix(y_true, y_pred, *, threshold=0.5, normalize=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.2, 0.3, 0.4, 0.8]
rustscore.binary_confusion_matrix(y_true=y_true, y_pred=y_pred, normalize='true')
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.2, 0.3, 0.4, 0.8)
rustscore::binary_confusion_matrix(y_true = y_true, y_pred = y_pred, normalize = "true")
```

Expected result is `[[1, 0], [0.5, 0.5]]`.

### binary_cohen_kappa

Adjust agreement for chance using nominal, linear, or quadratic disagreement weights. Target values equal to ignore_index are excluded. Floating predictions outside [0, 1] trigger sigmoid. Scores are positive strictly above threshold.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x003BA;</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>w</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>C</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mrow><mrow><msub><mo>&#x02211;</mo><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>w</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>t</mi><mi>i</mi></msub><msub><mi>p</mi><mi>j</mi></msub><mo>&#x0002F;</mo><mi>s</mi></mrow></mfrac></mrow></math></div>

`binary_cohen_kappa(y_true, y_pred, *, threshold=0.5, weights=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.2, 0.3, 0.4, 0.8]
rustscore.binary_cohen_kappa(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.2, 0.3, 0.4, 0.8)
rustscore::binary_cohen_kappa(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.5`.

### multiclass_stat_scores

Return TP, FP, TN, FN, and true-label support in that order. Target values equal to ignore_index are excluded. Samplewise reduction requires a spatial axis and preserves the batch dimension. Top-k uses score columns, with ties in ascending class index.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">s</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">s</mi></mrow><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mi>T</mi><mi>P</mi><mo>&#x0002C;</mo><mi>F</mi><mi>P</mi><mo>&#x0002C;</mo><mi>T</mi><mi>N</mi><mo>&#x0002C;</mo><mi>F</mi><mi>N</mi><mo>&#x0002C;</mo><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`multiclass_stat_scores(y_true, y_pred, *, num_classes, average='macro', top_k=1, multidim_average='global', ignore_index=None)`

```python
y_true = [0, 1, 2, 2, 1]
y_pred = [0, 2, 2, 0, 1]
rustscore.multiclass_stat_scores(y_true=y_true, y_pred=y_pred, num_classes=3)
```

```r
y_true <- c(0, 1, 2, 2, 1)
y_pred <- c(0, 2, 2, 0, 1)
rustscore::multiclass_stat_scores(y_true = y_true, y_pred = y_pred, num_classes = 3)
```

Expected result is `[1, 0.66666667, 2.6666667, 0.66666667, 1.6666667]`.

### multiclass_negative_predictive_value

Divide true negatives by predicted negatives, TN + FN. Target values equal to ignore_index are excluded. Samplewise reduction requires a spatial axis and preserves the batch dimension. Top-k uses score columns, with ties in ascending class index.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">N</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">V</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`multiclass_negative_predictive_value(y_true, y_pred, *, num_classes, average='macro', top_k=1, multidim_average='global', ignore_index=None, zero_division=0)`

```python
y_true = [0, 1, 2, 2, 1]
y_pred = [0, 2, 2, 0, 1]
rustscore.multiclass_negative_predictive_value(y_true=y_true, y_pred=y_pred, num_classes=3)
```

```r
y_true <- c(0, 1, 2, 2, 1)
y_pred <- c(0, 2, 2, 0, 1)
rustscore::multiclass_negative_predictive_value(y_true = y_true, y_pred = y_pred, num_classes = 3)
```

Expected result is `0.80555556`.

### multiclass_matthews_corrcoef

Compute correlation from observed agreement and actual and predicted label marginals. Target values equal to ignore_index are excluded.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>c</mi><mi>s</mi><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>t</mi><mi>i</mi></msub><msub><mi>p</mi><mi>i</mi></msub></mrow><mrow><msqrt><mrow><mo stretchy="false">&#x00028;</mo><msup><mi>s</mi><mn>2</mn></msup><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msubsup><mi>t</mi><mi>i</mi><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msup><mi>s</mi><mn>2</mn></msup><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msubsup><mi>p</mi><mi>i</mi><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo></mrow></msqrt></mrow></mfrac></mrow></math></div>

`multiclass_matthews_corrcoef(y_true, y_pred, *, num_classes, ignore_index=None)`

```python
y_true = [0, 1, 2, 2, 1]
y_pred = [0, 2, 2, 0, 1]
rustscore.multiclass_matthews_corrcoef(y_true=y_true, y_pred=y_pred, num_classes=3)
```

```r
y_true <- c(0, 1, 2, 2, 1)
y_pred <- c(0, 2, 2, 0, 1)
rustscore::multiclass_matthews_corrcoef(y_true = y_true, y_pred = y_pred, num_classes = 3)
```

Expected result is `0.4375`.

### multiclass_confusion_matrix

Rows are actual classes and columns are predicted classes. Normalize by true class, predicted class, or total with true, pred, or all. Target values equal to ignore_index are excluded.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>C</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>k</mi></munder><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>k</mi></msub><mo>&#x0003D;</mo><mi>i</mi><mo>&#x0002C;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>k</mi></msub><mo>&#x0003D;</mo><mi>j</mi><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`multiclass_confusion_matrix(y_true, y_pred, *, num_classes, normalize=None, ignore_index=None)`

```python
y_true = [0, 1, 2, 2, 1]
y_pred = [0, 2, 2, 0, 1]
rustscore.multiclass_confusion_matrix(y_true=y_true, y_pred=y_pred, num_classes=3, normalize='true')
```

```r
y_true <- c(0, 1, 2, 2, 1)
y_pred <- c(0, 2, 2, 0, 1)
rustscore::multiclass_confusion_matrix(y_true = y_true, y_pred = y_pred, num_classes = 3, normalize = "true")
```

Expected result is `[[1, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5]]`.

### multiclass_cohen_kappa

Adjust agreement for chance using nominal, linear, or quadratic disagreement weights. Target values equal to ignore_index are excluded.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x003BA;</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>w</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>C</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mrow><mrow><msub><mo>&#x02211;</mo><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>w</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>t</mi><mi>i</mi></msub><msub><mi>p</mi><mi>j</mi></msub><mo>&#x0002F;</mo><mi>s</mi></mrow></mfrac></mrow></math></div>

`multiclass_cohen_kappa(y_true, y_pred, *, num_classes, weights=None, ignore_index=None)`

```python
y_true = [0, 1, 2, 2, 1]
y_pred = [0, 2, 2, 0, 1]
rustscore.multiclass_cohen_kappa(y_true=y_true, y_pred=y_pred, num_classes=3, weights='quadratic')
```

```r
y_true <- c(0, 1, 2, 2, 1)
y_pred <- c(0, 2, 2, 0, 1)
rustscore::multiclass_cohen_kappa(y_true = y_true, y_pred = y_pred, num_classes = 3, weights = "quadratic")
```

Expected result is `0.28571429`.

### multilabel_stat_scores

Return TP, FP, TN, FN, and true-label support in that order. Target values equal to ignore_index are excluded. Floating predictions outside [0, 1] trigger sigmoid. Scores are positive strictly above threshold. Samplewise reduction requires a spatial axis and preserves the batch dimension. For weighted samplewise scores, normalize support across the whole batch.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">s</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">s</mi></mrow><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mi>T</mi><mi>P</mi><mo>&#x0002C;</mo><mi>F</mi><mi>P</mi><mo>&#x0002C;</mo><mi>T</mi><mi>N</mi><mo>&#x0002C;</mo><mi>F</mi><mi>N</mi><mo>&#x0002C;</mo><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`multilabel_stat_scores(y_true, y_pred, *, num_labels, threshold=0.5, average='macro', multidim_average='global', ignore_index=None)`

```python
y_true = [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
y_pred = [[1, 1, 1], [0, 1, 0], [0, 0, 1]]
rustscore.multilabel_stat_scores(y_true=y_true, y_pred=y_pred, num_labels=3, average='none')
```

```r
y_true <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 0, 0, 0, 1), nrow = 3, byrow = TRUE)
rustscore::multilabel_stat_scores(y_true = y_true, y_pred = y_pred, num_labels = 3, average = "none")
```

Expected result is `[[1, 0, 1, 1, 2], [1, 1, 0, 1, 2], [1, 1, 1, 0, 1]]`.

### multilabel_negative_predictive_value

Divide true negatives by predicted negatives, TN + FN. Target values equal to ignore_index are excluded. Floating predictions outside [0, 1] trigger sigmoid. Scores are positive strictly above threshold. Samplewise reduction requires a spatial axis and preserves the batch dimension.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">N</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">V</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`multilabel_negative_predictive_value(y_true, y_pred, *, num_labels, threshold=0.5, average='macro', multidim_average='global', ignore_index=None, zero_division=0)`

```python
y_true = [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
y_pred = [[1, 1, 1], [0, 1, 0], [0, 0, 1]]
rustscore.multilabel_negative_predictive_value(y_true=y_true, y_pred=y_pred, num_labels=3)
```

```r
y_true <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 0, 0, 0, 1), nrow = 3, byrow = TRUE)
rustscore::multilabel_negative_predictive_value(y_true = y_true, y_pred = y_pred, num_labels = 3)
```

Expected result is `0.5`.

### multilabel_matthews_corrcoef

Compute correlation from observed agreement and actual and predicted label marginals. Target values equal to ignore_index are excluded. Floating predictions outside [0, 1] trigger sigmoid. Scores are positive strictly above threshold. Pool all label-specific confusion matrices before computing the coefficient.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>c</mi><mi>s</mi><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>t</mi><mi>i</mi></msub><msub><mi>p</mi><mi>i</mi></msub></mrow><mrow><msqrt><mrow><mo stretchy="false">&#x00028;</mo><msup><mi>s</mi><mn>2</mn></msup><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msubsup><mi>t</mi><mi>i</mi><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msup><mi>s</mi><mn>2</mn></msup><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msubsup><mi>p</mi><mi>i</mi><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo></mrow></msqrt></mrow></mfrac></mrow></math></div>

`multilabel_matthews_corrcoef(y_true, y_pred, *, num_labels, threshold=0.5, ignore_index=None)`

```python
y_true = [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
y_pred = [[1, 1, 1], [0, 1, 0], [0, 0, 1]]
rustscore.multilabel_matthews_corrcoef(y_true=y_true, y_pred=y_pred, num_labels=3)
```

```r
y_true <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 0, 0, 0, 1), nrow = 3, byrow = TRUE)
rustscore::multilabel_matthews_corrcoef(y_true = y_true, y_pred = y_pred, num_labels = 3)
```

Expected result is `0.1`.

### torch_multilabel_confusion_matrix

Rows are actual classes and columns are predicted classes. Normalize by true class, predicted class, or total with true, pred, or all. Target values equal to ignore_index are excluded. Floating predictions outside [0, 1] trigger sigmoid. Scores are positive strictly above threshold. Results contain one 2 × 2 matrix per label.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>C</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>k</mi></munder><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>k</mi></msub><mo>&#x0003D;</mo><mi>i</mi><mo>&#x0002C;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>k</mi></msub><mo>&#x0003D;</mo><mi>j</mi><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`torch_multilabel_confusion_matrix(y_true, y_pred, *, num_labels, threshold=0.5, normalize=None, ignore_index=None)`

```python
y_true = [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
y_pred = [[1, 1, 1], [0, 1, 0], [0, 0, 1]]
rustscore.torch_multilabel_confusion_matrix(y_true=y_true, y_pred=y_pred, num_labels=3)
```

```r
y_true <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 0, 0, 0, 1), nrow = 3, byrow = TRUE)
rustscore::torch_multilabel_confusion_matrix(y_true = y_true, y_pred = y_pred, num_labels = 3)
```

Expected result is `[[[1, 0], [1, 1]], [[0, 1], [1, 1]], [[1, 1], [0, 1]]]`.

### stat_scores

Return TP, FP, TN, FN, and true-label support in that order. Select task and supply num_classes or num_labels for the corresponding axis.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">s</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">s</mi></mrow><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mi>T</mi><mi>P</mi><mo>&#x0002C;</mo><mi>F</mi><mi>P</mi><mo>&#x0002C;</mo><mi>T</mi><mi>N</mi><mo>&#x0002C;</mo><mi>F</mi><mi>N</mi><mo>&#x0002C;</mo><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`stat_scores(y_true, y_pred, *, task, threshold=0.5, num_classes=None, num_labels=None, average='micro', multidim_average='global', top_k=1, ignore_index=None)`

```python
y_true = [0, 1, 2, 2, 1]
y_pred = [0, 2, 2, 0, 1]
rustscore.stat_scores(y_true=y_true, y_pred=y_pred, task='multiclass', num_classes=3)
```

```r
y_true <- c(0, 1, 2, 2, 1)
y_pred <- c(0, 2, 2, 0, 1)
rustscore::stat_scores(y_true = y_true, y_pred = y_pred, task = "multiclass", num_classes = 3)
```

Expected result is `[3, 2, 8, 2, 5]`.

### negative_predictive_value

Divide true negatives by predicted negatives, TN + FN. Select task and supply num_classes or num_labels for the corresponding axis.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">N</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">V</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`negative_predictive_value(y_true, y_pred, *, task, threshold=0.5, num_classes=None, num_labels=None, average='micro', multidim_average='global', top_k=1, ignore_index=None, zero_division=0)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.2, 0.3, 0.4, 0.8]
rustscore.negative_predictive_value(y_true=y_true, y_pred=y_pred, task='binary')
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.2, 0.3, 0.4, 0.8)
rustscore::negative_predictive_value(y_true = y_true, y_pred = y_pred, task = "binary")
```

Expected result is `0.66666667`.

### matthews_corrcoef

Compute correlation from observed agreement and actual and predicted label marginals. Select task and supply num_classes or num_labels for the corresponding axis.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>c</mi><mi>s</mi><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>t</mi><mi>i</mi></msub><msub><mi>p</mi><mi>i</mi></msub></mrow><mrow><msqrt><mrow><mo stretchy="false">&#x00028;</mo><msup><mi>s</mi><mn>2</mn></msup><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msubsup><mi>t</mi><mi>i</mi><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msup><mi>s</mi><mn>2</mn></msup><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msubsup><mi>p</mi><mi>i</mi><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo></mrow></msqrt></mrow></mfrac></mrow></math></div>

`matthews_corrcoef(y_true, y_pred, *, task, threshold=0.5, num_classes=None, num_labels=None, ignore_index=None)`

```python
y_true = [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
y_pred = [[1, 1, 1], [0, 1, 0], [0, 0, 1]]
rustscore.matthews_corrcoef(y_true=y_true, y_pred=y_pred, task='multilabel', num_labels=3)
```

```r
y_true <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 0, 0, 0, 1), nrow = 3, byrow = TRUE)
rustscore::matthews_corrcoef(y_true = y_true, y_pred = y_pred, task = "multilabel", num_labels = 3)
```

Expected result is `0.1`.

### torch_confusion_matrix

Rows are actual classes and columns are predicted classes. Normalize by true class, predicted class, or total with true, pred, or all. Select task and supply num_classes or num_labels for the corresponding axis.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>C</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>k</mi></munder><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>k</mi></msub><mo>&#x0003D;</mo><mi>i</mi><mo>&#x0002C;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>k</mi></msub><mo>&#x0003D;</mo><mi>j</mi><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`torch_confusion_matrix(y_true, y_pred, *, task, threshold=0.5, num_classes=None, num_labels=None, normalize=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.2, 0.3, 0.4, 0.8]
rustscore.torch_confusion_matrix(y_true=y_true, y_pred=y_pred, task='binary', normalize='pred')
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.2, 0.3, 0.4, 0.8)
rustscore::torch_confusion_matrix(y_true = y_true, y_pred = y_pred, task = "binary", normalize = "pred")
```

Expected result is `[[0.66666667, 0], [0.33333333, 1]]`.

### cohen_kappa

Adjust agreement for chance using nominal, linear, or quadratic disagreement weights. Select binary or multiclass and supply num_classes for the multiclass task.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x003BA;</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>w</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>C</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mrow><mrow><msub><mo>&#x02211;</mo><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>w</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>t</mi><mi>i</mi></msub><msub><mi>p</mi><mi>j</mi></msub><mo>&#x0002F;</mo><mi>s</mi></mrow></mfrac></mrow></math></div>

`cohen_kappa(y_true, y_pred, *, task, threshold=0.5, num_classes=None, weights=None, ignore_index=None)`

```python
y_true = [0, 1, 2, 2, 1]
y_pred = [0, 2, 2, 0, 1]
rustscore.cohen_kappa(y_true=y_true, y_pred=y_pred, task='multiclass', num_classes=3)
```

```r
y_true <- c(0, 1, 2, 2, 1)
y_pred <- c(0, 2, 2, 0, 1)
rustscore::cohen_kappa(y_true = y_true, y_pred = y_pred, task = "multiclass", num_classes = 3)
```

Expected result is `0.41176471`.

### yardstick_roc_auc

Binary ROC AUC gives half credit for tied scores and uses the first class as the event by default. Multiclass defaults to Hand–Till without case weights and macro one-vs-rest with case weights. Explicit estimators are binary, hand_till, macro, and macro_weighted. For Hand–Till, average both directed AUCs for each pair of observed classes and then average over the pairs.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">U</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><msubsup><mo>&#x0222B;</mo><mn>0</mn><mn>1</mn></msubsup><mrow><mi mathvariant="normal">s</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mi>d</mi><mrow><mi mathvariant="normal">s</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`yardstick_roc_auc(y_true, y_pred, *, estimator=None, event_level='first', labels=None, case_weights=None, na_rm=True)`

Aliases include `roc_auc`, `roc_auc_vec`.

```python
y_true = ['z', 'm', 'a', 'z', 'm']
y_pred = [[0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.2, 0.5, 0.3], [0.4, 0.3, 0.3], [0.2, 0.6, 0.2]]
labels = ['z', 'a', 'm']
rustscore.yardstick_roc_auc(y_true=y_true, y_pred=y_pred, labels=labels)
```

```r
y_true <- c("z", "m", "a", "z", "m")
y_pred <- matrix(c(0.7, 0.2, 0.1, 0.1, 0.1, 0.8, 0.2, 0.5, 0.3, 0.4, 0.3, 0.3, 0.2, 0.6, 0.2), nrow = 5, byrow = TRUE)
labels <- c("z", "a", "m")
rustscore::yardstick_roc_auc(y_true = y_true, y_pred = y_pred, labels = labels)
```

Expected result is `0.79166667`.

### yardstick_roc_curve

Return threshold, specificity, and sensitivity series in that order, with endpoints at negative and positive infinity. Case weights of zero are excluded. A probability matrix produces one group of series per class in class order. For an explicit threshold grid, yardstick sorts unique values in [0, 1] and uses the event and control counts at the lowest retained threshold as denominators.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo stretchy="false">&#x00028;</mo><mi>T</mi><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">p</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">e</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mi>s</mi><mo>&#x0002C;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>N</mi></mrow></mfrac><mo>&#x0002C;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>P</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`yardstick_roc_curve(y_true, y_pred, *, event_level='first', labels=None, case_weights=None, na_rm=True, thresholds=None)`

```python
y_true = ['z', 'a', 'z', 'a', 'a', 'z']
y_pred = [1, 0, 0.9, 0.2, 0.6, 0.6]
labels = ['z', 'a']
case_weights = [2, 1, 1, 3, 2, 0]
thresholds = [0.5, 0.3, 0.8, 0.3]
rustscore.yardstick_roc_curve(y_true=y_true, y_pred=y_pred, labels=labels, case_weights=case_weights, thresholds=thresholds)
```

```r
y_true <- c("z", "a", "z", "a", "a", "z")
y_pred <- c(1, 0, 0.9, 0.2, 0.6, 0.6)
labels <- c("z", "a")
case_weights <- c(2, 1, 1, 3, 2, 0)
thresholds <- c(0.5, 0.3, 0.8, 0.3)
rustscore::yardstick_roc_curve(y_true = y_true, y_pred = y_pred, labels = labels, case_weights = case_weights, thresholds = thresholds)
```

Expected result is `[[-Infinity, 0.3, 0.5, 0.8, Infinity], [0, 0, 0, 1, 1], [1, 1, 1, 1, 0]]`.

### yardstick_pr_auc

Integrate precision over increasing recall with trapezoids beginning at recall zero and precision one. For a multiclass probability matrix, average one-vs-rest areas equally or weight them by observed class support. The binary event defaults to the first class.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi><mtext>&#x000A0;</mtext><mi mathvariant="normal">A</mi><mi mathvariant="normal">U</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003E;</mo><mn>0</mn></mrow></munder><mo stretchy="false">&#x00028;</mo><msub><mi>r</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>r</mi><mrow><mi>i</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00029;</mo><mfrac><mrow><msub><mi>p</mi><mi>i</mi></msub><mo>&#x0002B;</mo><msub><mi>p</mi><mrow><mi>i</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub></mrow><mn>2</mn></mfrac></mrow></math></div>

`yardstick_pr_auc(y_true, y_pred, *, estimator=None, event_level='first', labels=None, case_weights=None, na_rm=True)`

Aliases include `pr_auc`, `pr_auc_vec`.

```python
y_true = ['z', 'a', 'z', 'a', 'a', 'z']
y_pred = [1, 0, 0.9, 0.2, 0.6, 0.6]
labels = ['z', 'a']
case_weights = [2, 1, 1, 3, 2, 0]
rustscore.yardstick_pr_auc(y_true=y_true, y_pred=y_pred, event_level='second', labels=labels, case_weights=case_weights)
```

```r
y_true <- c("z", "a", "z", "a", "a", "z")
y_pred <- c(1, 0, 0.9, 0.2, 0.6, 0.6)
labels <- c("z", "a")
case_weights <- c(2, 1, 1, 3, 2, 0)
rustscore::yardstick_pr_auc(y_true = y_true, y_pred = y_pred, event_level = "second", labels = labels, case_weights = case_weights)
```

Expected result is `0.43055556`.

### yardstick_pr_curve

Return threshold, recall, and precision series in that order. Begin at an infinite threshold, zero recall, and precision one. Group equal scores and exclude zero-weight observations. A probability matrix produces one group of series per class in class order.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>r</mi><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>P</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>p</mi><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`yardstick_pr_curve(y_true, y_pred, *, event_level='first', labels=None, case_weights=None, na_rm=True)`

Aliases include `pr_curve`.

```python
y_true = ['z', 'a', 'z', 'a', 'a', 'z']
y_pred = [1, 0, 0.9, 0.2, 0.6, 0.6]
labels = ['z', 'a']
case_weights = [2, 1, 1, 3, 2, 0]
rustscore.yardstick_pr_curve(y_true=y_true, y_pred=y_pred, labels=labels, case_weights=case_weights)
```

```r
y_true <- c("z", "a", "z", "a", "a", "z")
y_pred <- c(1, 0, 0.9, 0.2, 0.6, 0.6)
labels <- c("z", "a")
case_weights <- c(2, 1, 1, 3, 2, 0)
rustscore::yardstick_pr_curve(y_true = y_true, y_pred = y_pred, labels = labels, case_weights = case_weights)
```

Expected result is `[[Infinity, 1, 0.9, 0.6, 0.2, 0], [0, 0.66666667, 1, 1, 1, 1], [1, 1, 1, 0.6, 0.375, 0.33333333]]`.

### yardstick_average_precision

Sum each threshold's precision times its increase in recall. Default to a first-class event for binary input and macro one-vs-rest for multiclass input. With macro_weighted, weight by observed class support. Recall is undefined when all active rows are controls.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003E;</mo><mn>0</mn></mrow></munder><mo stretchy="false">&#x00028;</mo><msub><mi>r</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>r</mi><mrow><mi>i</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00029;</mo><msub><mi>p</mi><mi>i</mi></msub></mrow></math></div>

`yardstick_average_precision(y_true, y_pred, *, estimator=None, event_level='first', labels=None, case_weights=None, na_rm=True)`

Aliases include `average_precision_vec`.

```python
y_true = ['z', 'a', 'z', 'a', 'a', 'z']
y_pred = [1, 0, 0.9, 0.2, 0.6, 0.6]
labels = ['z', 'a']
case_weights = [2, 1, 1, 3, 2, 0]
rustscore.yardstick_average_precision(y_true=y_true, y_pred=y_pred, event_level='second', labels=labels, case_weights=case_weights)
```

```r
y_true <- c("z", "a", "z", "a", "a", "z")
y_pred <- c(1, 0, 0.9, 0.2, 0.6, 0.6)
labels <- c("z", "a")
case_weights <- c(2, 1, 1, 3, 2, 0)
rustscore::yardstick_average_precision(y_true = y_true, y_pred = y_pred, event_level = "second", labels = labels, case_weights = case_weights)
```

Expected result is `0.55694444`.

### roc_aunu

Compute the case-weighted ROC area for each class against all others. Average class areas with equal weight. Supply one probability column per class in class order.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">U</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x0003D;</mo><mfrac><mn>1</mn><mi>K</mi></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mi>K</mi></munderover><msub><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">U</mi><mi mathvariant="normal">C</mi></mrow><mi>k</mi></msub></mrow></math></div>

`roc_aunu(y_true, y_pred, *, labels=None, case_weights=None, na_rm=True)`

Aliases include `roc_aunu_vec`.

```python
y_true = ['z', 'm', 'a', 'z', 'm']
y_pred = [[0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.2, 0.5, 0.3], [0.4, 0.3, 0.3], [0.2, 0.6, 0.2]]
labels = ['z', 'a', 'm']
case_weights = [2, 1, 3, 0, 4]
rustscore.roc_aunu(y_true=y_true, y_pred=y_pred, labels=labels, case_weights=case_weights)
```

```r
y_true <- c("z", "m", "a", "z", "m")
y_pred <- matrix(c(0.7, 0.2, 0.1, 0.1, 0.1, 0.8, 0.2, 0.5, 0.3, 0.4, 0.3, 0.3, 0.2, 0.6, 0.2), nrow = 5, byrow = TRUE)
labels <- c("z", "a", "m")
case_weights <- c(2, 1, 3, 0, 4)
rustscore::roc_aunu(y_true = y_true, y_pred = y_pred, labels = labels, case_weights = case_weights)
```

Expected result is `0.64952381`.

### roc_aunp

Compute each one-vs-rest ROC area and average using class support as the weight. With case weights, class support is the sum of case weights for the class. Supply one probability column per class in class order.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">U</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>k</mi></msub><msub><mi>n</mi><mi>k</mi></msub><msub><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">U</mi><mi mathvariant="normal">C</mi></mrow><mi>k</mi></msub></mrow><mrow><msub><mo>&#x02211;</mo><mi>k</mi></msub><msub><mi>n</mi><mi>k</mi></msub></mrow></mfrac></mrow></math></div>

`roc_aunp(y_true, y_pred, *, labels=None, case_weights=None, na_rm=True)`

Aliases include `roc_aunp_vec`.

```python
y_true = ['z', 'm', 'a', 'z', 'm']
y_pred = [[0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.2, 0.5, 0.3], [0.4, 0.3, 0.3], [0.2, 0.6, 0.2]]
labels = ['z', 'a', 'm']
case_weights = [2, 1, 3, 0, 4]
rustscore.roc_aunp(y_true=y_true, y_pred=y_pred, labels=labels, case_weights=case_weights)
```

```r
y_true <- c("z", "m", "a", "z", "m")
y_pred <- matrix(c(0.7, 0.2, 0.1, 0.1, 0.1, 0.8, 0.2, 0.5, 0.3, 0.4, 0.3, 0.3, 0.2, 0.6, 0.2), nrow = 5, byrow = TRUE)
labels <- c("z", "a", "m")
case_weights <- c(2, 1, 3, 0, 4)
rustscore::roc_aunp(y_true = y_true, y_pred = y_pred, labels = labels, case_weights = case_weights)
```

Expected result is `0.58857143`.

### gain_capture

Integrate the cumulative gain curve and subtract the random-order area. Divide by the analogous area for perfect ordering. In multiclass mode, average one-vs-rest captures equally or use class support with macro_weighted. Binary scores apply to event_level.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msubsup><mo>&#x0222B;</mo><mn>0</mn><mn>1</mn></msubsup><mi>G</mi><mo stretchy="false">&#x00028;</mo><mi>u</mi><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mi>d</mi><mi>u</mi><mo>&#x02212;</mo><mn>1</mn><mo>&#x0002F;</mo><mn>2</mn></mrow><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>&#x003C0;</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002F;</mo><mn>2</mn></mrow></mfrac></mrow></math></div>

`gain_capture(y_true, y_pred, *, estimator=None, event_level='first', labels=None, case_weights=None, na_rm=True)`

Aliases include `gain_capture_vec`.

```python
y_true = ['z', 'm', 'a', 'z', 'm']
y_pred = [[0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.2, 0.5, 0.3], [0.4, 0.3, 0.3], [0.2, 0.6, 0.2]]
labels = ['z', 'a', 'm']
case_weights = [2, 1, 3, 0, 4]
rustscore.gain_capture(y_true=y_true, y_pred=y_pred, estimator='macro_weighted', labels=labels, case_weights=case_weights)
```

```r
y_true <- c("z", "m", "a", "z", "m")
y_pred <- matrix(c(0.7, 0.2, 0.1, 0.1, 0.1, 0.8, 0.2, 0.5, 0.3, 0.4, 0.3, 0.3, 0.2, 0.6, 0.2), nrow = 5, byrow = TRUE)
labels <- c("z", "a", "m")
case_weights <- c(2, 1, 3, 0, 4)
rustscore::gain_capture(y_true = y_true, y_pred = y_pred, estimator = "macro_weighted", labels = labels, case_weights = case_weights)
```

Expected result is `0.17714286`.

### binary_groups_stat_rates

Return [group names, rate rows] where each row contains TP, FP, TN, and FN as fractions of the group’s observations. Supply one group ID per batch element. Output group numbers index the observed groups in ascending ID order. An entirely ignored group has NaN rates.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi mathvariant="bold">r</mi><mi>g</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mi>T</mi><msub><mi>P</mi><mi>g</mi></msub><mo>&#x0002C;</mo><mi>F</mi><msub><mi>P</mi><mi>g</mi></msub><mo>&#x0002C;</mo><mi>T</mi><msub><mi>N</mi><mi>g</mi></msub><mo>&#x0002C;</mo><mi>F</mi><msub><mi>N</mi><mi>g</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>T</mi><msub><mi>P</mi><mi>g</mi></msub><mo>&#x0002B;</mo><mi>F</mi><msub><mi>P</mi><mi>g</mi></msub><mo>&#x0002B;</mo><mi>T</mi><msub><mi>N</mi><mi>g</mi></msub><mo>&#x0002B;</mo><mi>F</mi><msub><mi>N</mi><mi>g</mi></msub></mrow></mfrac></mrow></math></div>

`binary_groups_stat_rates(y_true, y_pred, *, groups, num_groups, threshold=0.5, ignore_index=None)`

```python
y_true = [1, 1, 0, 1]
y_pred = [0, 1, 1, 1]
groups = [2, 0, 2, 0]
rustscore.binary_groups_stat_rates(y_true=y_true, y_pred=y_pred, groups=groups, num_groups=3)
```

```r
y_true <- c(1, 1, 0, 1)
y_pred <- c(0, 1, 1, 1)
groups <- c(2, 0, 2, 0)
rustscore::binary_groups_stat_rates(y_true = y_true, y_pred = y_pred, groups = groups, num_groups = 3)
```

Expected result is `[[group_0, group_1], [[1, 0, 0, 0], [0, 0.5, 0, 0.5]]]`.

### binary_fairness

Return [comparison names, ratios] with the lowest rate divided by the highest. Demographic parity compares predicted-positive rates. Equal opportunity compares true-positive rates. Set task to demographic_parity, equal_opportunity, or all. Demographic parity alone accepts null targets. Comparison indices follow the ascending order of the observed group IDs.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">D</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>min</mo><mi>g</mi></msub><mo stretchy="false">&#x00028;</mo><mi>T</mi><msub><mi>P</mi><mi>g</mi></msub><mo>&#x0002B;</mo><mi>F</mi><msub><mi>P</mi><mi>g</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002F;</mo><msub><mi>n</mi><mi>g</mi></msub></mrow><mrow><msub><mo>max</mo><mi>g</mi></msub><mo stretchy="false">&#x00028;</mo><mi>T</mi><msub><mi>P</mi><mi>g</mi></msub><mo>&#x0002B;</mo><mi>F</mi><msub><mi>P</mi><mi>g</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002F;</mo><msub><mi>n</mi><mi>g</mi></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">O</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>min</mo><mi>g</mi></msub><mi>T</mi><msub><mi>P</mi><mi>g</mi></msub><mo>&#x0002F;</mo><mo stretchy="false">&#x00028;</mo><mi>T</mi><msub><mi>P</mi><mi>g</mi></msub><mo>&#x0002B;</mo><mi>F</mi><msub><mi>N</mi><mi>g</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mo>max</mo><mi>g</mi></msub><mi>T</mi><msub><mi>P</mi><mi>g</mi></msub><mo>&#x0002F;</mo><mo stretchy="false">&#x00028;</mo><mi>T</mi><msub><mi>P</mi><mi>g</mi></msub><mo>&#x0002B;</mo><mi>F</mi><msub><mi>N</mi><mi>g</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`binary_fairness(y_true, y_pred, *, groups, task='all', threshold=0.5, ignore_index=None)`

```python
y_true = [1, 1, 0, 1]
y_pred = [0, 1, 1, 1]
groups = [2, 0, 2, 0]
rustscore.binary_fairness(y_true=y_true, y_pred=y_pred, groups=groups)
```

```r
y_true <- c(1, 1, 0, 1)
y_pred <- c(0, 1, 1, 1)
groups <- c(2, 0, 2, 0)
rustscore::binary_fairness(y_true = y_true, y_pred = y_pred, groups = groups)
```

Expected result is `[[DP_1_0, EO_1_0], [0.5, 0]]`.

### auroc

Select binary, multiclass, or multilabel with task. Supply num_classes or num_labels as needed. Binary max_fpr gives standardized partial AUROC. Reduce class-wise scores with macro, weighted, or none. Multilabel also supports micro. Thresholds accept exact data cutoffs, an integer count, or a list of values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">U</mi><mi mathvariant="normal">R</mi><mi mathvariant="normal">O</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><msubsup><mo>&#x0222B;</mo><mn>0</mn><mn>1</mn></msubsup><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>u</mi><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mi>d</mi><mi>u</mi></mrow></math></div>

`auroc(y_true, y_pred, *, task, thresholds=None, num_classes=None, num_labels=None, average='macro', max_fpr=None, ignore_index=None)`

```python
y_true = [[1, 0], [0, 1], [1, 1]]
y_pred = [[0.8, 0.3], [0.4, 0.9], [0.35, 0.2]]
rustscore.auroc(y_true=y_true, y_pred=y_pred, task='multilabel', num_labels=2, average='micro')
```

```r
y_true <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0.8, 0.3, 0.4, 0.9, 0.35, 0.2), nrow = 3, byrow = TRUE)
rustscore::auroc(y_true = y_true, y_pred = y_pred, task = "multilabel", num_labels = 2, average = "micro")
```

Expected result is `0.625`.

### average_precision

Select binary, multiclass, or multilabel with task. Supply num_classes or num_labels as needed. Compute area from recall increments times precision. Reduce class-wise scores with macro, weighted, or none. Multilabel also supports micro. Thresholds accept exact data cutoffs, an integer count, or a list of values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>j</mi></munder><mo stretchy="false">&#x00028;</mo><msub><mi>R</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mi>R</mi><mrow><mi>j</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00029;</mo><msub><mi>P</mi><mi>j</mi></msub></mrow></math></div>

`average_precision(y_true, y_pred, *, task, thresholds=None, num_classes=None, num_labels=None, average='macro', ignore_index=None)`

```python
y_true = [0, 1, 2, 1]
y_pred = [[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2]]
rustscore.average_precision(y_true=y_true, y_pred=y_pred, task='multiclass', num_classes=3, average='weighted')
```

```r
y_true <- c(0, 1, 2, 1)
y_pred <- matrix(c(0.6, 0.3, 0.1, 0.3, 0.4, 0.3, 0.1, 0.7, 0.2, 0.2, 0.6, 0.2), nrow = 4, byrow = TRUE)
rustscore::average_precision(y_true = y_true, y_pred = y_pred, task = "multiclass", num_classes = 3, average = "weighted")
```

Expected result is `0.625`.

### roc

Select binary, multiclass, or multilabel with task. Supply num_classes or num_labels as needed. Return [FPR, TPR, thresholds] with one curve for binary and one per class or label by default. Multiclass also supports micro and macro curves. Thresholds accept exact data cutoffs, an integer count, or a list of values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>T</mi><mi>N</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`roc(y_true, y_pred, *, task, thresholds=None, num_classes=None, num_labels=None, average=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.1, 0.4, 0.35, 0.8]
rustscore.roc(y_true=y_true, y_pred=y_pred, task='binary', thresholds=3)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.1, 0.4, 0.35, 0.8)
rustscore::roc(y_true = y_true, y_pred = y_pred, task = "binary", thresholds = 3)
```

Expected result is `[[0, 0, 1], [0, 0.5, 1], [1, 0.5, 0]]`.

### torch_precision_recall_curve

Select binary, multiclass, or multilabel with task. Supply num_classes or num_labels as needed. Return [precision, recall, thresholds] with one curve for binary and one per class or label by default. Multiclass also supports micro and macro curves. Thresholds accept exact data cutoffs, an integer count, or a list of values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mi>R</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`torch_precision_recall_curve(y_true, y_pred, *, task, thresholds=None, num_classes=None, num_labels=None, average=None, ignore_index=None)`

```python
y_true = [[1, 0], [0, 1], [1, 1]]
y_pred = [[0.8, 0.3], [0.4, 0.9], [0.35, 0.2]]
rustscore.torch_precision_recall_curve(y_true=y_true, y_pred=y_pred, task='multilabel', num_labels=2, average='micro')
```

```r
y_true <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0.8, 0.3, 0.4, 0.9, 0.35, 0.2), nrow = 3, byrow = TRUE)
rustscore::torch_precision_recall_curve(y_true = y_true, y_pred = y_pred, task = "multilabel", num_labels = 2, average = "micro")
```

Expected result is `[[[0.66666667, 0.5, 1, 1], [0.66666667, 0.5, 1, 1]], [[1, 0.5, 0.5, 0], [1, 0.5, 0.5, 0]], [[0.35, 0.4, 0.8], [0.2, 0.3, 0.9]]]`.

### calibration_error

Select binary or multiclass with task and supply num_classes for multiclass. Use equal-width confidence bins and an l1, l2, or max norm. Binary uses the positive-class probability and multiclass uses top-class confidence. When ignore_index masks every target, l1 returns NaN and l2 and max return zero.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>j</mi></munder><mfrac><mrow><msub><mi>n</mi><mi>j</mi></msub></mrow><mrow><mi>N</mi></mrow></mfrac><mo stretchy="false">&#x0007C;</mo><msub><mover><mi>c</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>j</mi></msub><mo>&#x02212;</mo><msub><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>j</mi></msub><mo stretchy="false">&#x0007C;</mo><mo>&#x0002C;</mo><mspace width="2em" /><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><msqrt><mrow><msub><mo>&#x02211;</mo><mi>j</mi></msub><mfrac><mrow><msub><mi>n</mi><mi>j</mi></msub></mrow><mrow><mi>N</mi></mrow></mfrac><mo stretchy="false">&#x00028;</mo><msub><mover><mi>c</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>j</mi></msub><mo>&#x02212;</mo><msub><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>j</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></msqrt></mrow></math></div>

`calibration_error(y_true, y_pred, *, task, n_bins=15, norm='l1', num_classes=None, ignore_index=None)`

```python
y_true = [0, 1, 2, 1]
y_pred = [[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2]]
rustscore.calibration_error(y_true=y_true, y_pred=y_pred, task='multiclass', num_classes=3, n_bins=2, norm='l2')
```

```r
y_true <- c(0, 1, 2, 1)
y_pred <- matrix(c(0.6, 0.3, 0.1, 0.3, 0.4, 0.3, 0.1, 0.7, 0.2, 0.2, 0.6, 0.2), nrow = 4, byrow = TRUE)
rustscore::calibration_error(y_true = y_true, y_pred = y_pred, task = "multiclass", num_classes = 3, n_bins = 2, norm = "l2")
```

Expected result is `0.30138569`.

The absolute tolerance for this example is `5e-09`.

### eer

Select binary, multiclass, or multilabel with task. Supply num_classes or num_labels as needed. Choose the first point where the absolute gap between false-positive and false-negative rates is minimal. Multiclass supports micro and macro ROC interpolation. Thresholds accept exact data cutoffs, an integer count, or a list of values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><msup><mi>t</mi><mo>&#x022C6;</mo></msup><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><msup><mi>t</mi><mo>&#x022C6;</mo></msup><mo stretchy="false">&#x00029;</mo></mrow><mrow><mn>2</mn></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msup><mi>t</mi><mo>&#x022C6;</mo></msup><mo>&#x02208;</mo><mi>\arg</mi><msub><mo>min</mo><mi>t</mi></msub><mo stretchy="false">&#x0007C;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007C;</mo></mrow></math></div>

`eer(y_true, y_pred, *, task, thresholds=None, num_classes=None, num_labels=None, average=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.1, 0.4, 0.35, 0.8]
rustscore.eer(y_true=y_true, y_pred=y_pred, task='binary', thresholds=3)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.1, 0.4, 0.35, 0.8)
rustscore::eer(y_true = y_true, y_pred = y_pred, task = "binary", thresholds = 3)
```

Expected result is `0.25`.

### logauc

Select binary, multiclass, or multilabel with task. Supply num_classes or num_labels as needed. Integrate true-positive rates over the log10 FPR interval. By default, return one score per class or label. Set average to macro to pool them. Thresholds accept exact data cutoffs, an integer count, or a list of values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">l</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">g</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">U</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msubsup><mo>&#x0222B;</mo><mrow><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mi>a</mi></mrow><mrow><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mi>b</mi></mrow></msubsup><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><msup><mn>10</mn><mi>u</mi></msup><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mi>d</mi><mi>u</mi></mrow><mrow><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>b</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>a</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`logauc(y_true, y_pred, *, task, thresholds=None, num_classes=None, num_labels=None, fpr_range=[0.001, 0.1], average=None, ignore_index=None)`

```python
y_true = [[1, 0], [0, 1], [1, 1]]
y_pred = [[0.8, 0.3], [0.4, 0.9], [0.35, 0.2]]
rustscore.logauc(y_true=y_true, y_pred=y_pred, task='multilabel', num_labels=2)
```

```r
y_true <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0.8, 0.3, 0.4, 0.9, 0.35, 0.2), nrow = 3, byrow = TRUE)
rustscore::logauc(y_true = y_true, y_pred = y_pred, task = "multilabel", num_labels = 2)
```

Expected result is `[0.5, 0.5]`.

### precision_at_fixed_recall

Select binary, multiclass, or multilabel with task. Supply num_classes or num_labels as needed. Return the largest precision satisfying min_recall and its threshold. Binary returns two numbers and other tasks return two vectors. Thresholds accept exact data cutoffs, an integer count, or a list of values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>t</mi><mi>:</mi><mspace width="0.278em" /><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">l</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>r</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`precision_at_fixed_recall(y_true, y_pred, *, task, min_recall, thresholds=None, num_classes=None, num_labels=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.1, 0.4, 0.35, 0.8]
rustscore.precision_at_fixed_recall(y_true=y_true, y_pred=y_pred, task='binary', min_recall=0.75)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.1, 0.4, 0.35, 0.8)
rustscore::precision_at_fixed_recall(y_true = y_true, y_pred = y_pred, task = "binary", min_recall = 0.75)
```

Expected result is `[0.66666667, 0.35]`.

The absolute tolerance for this example is `2e-08`.

### recall_at_fixed_precision

Select binary, multiclass, or multilabel with task. Supply num_classes or num_labels as needed. Return the largest recall satisfying min_precision and its threshold. Binary returns two numbers and other tasks return two vectors. Thresholds accept exact data cutoffs, an integer count, or a list of values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>t</mi><mi>:</mi><mspace width="0.278em" /><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>p</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">l</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`recall_at_fixed_precision(y_true, y_pred, *, task, min_precision, thresholds=None, num_classes=None, num_labels=None, ignore_index=None)`

```python
y_true = [0, 1, 2, 1]
y_pred = [[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2]]
rustscore.recall_at_fixed_precision(y_true=y_true, y_pred=y_pred, task='multiclass', num_classes=3, min_precision=0.9)
```

```r
y_true <- c(0, 1, 2, 1)
y_pred <- matrix(c(0.6, 0.3, 0.1, 0.3, 0.4, 0.3, 0.1, 0.7, 0.2, 0.2, 0.6, 0.2), nrow = 4, byrow = TRUE)
rustscore::recall_at_fixed_precision(y_true = y_true, y_pred = y_pred, task = "multiclass", num_classes = 3, min_precision = 0.9)
```

Expected result is `[[1, 0, 0], [0.6, NaN, NaN]]`.

### sensitivity_at_specificity

Select binary, multiclass, or multilabel with task. Supply num_classes or num_labels as needed. Return the largest sensitivity satisfying min_specificity and its threshold. Binary returns two numbers and other tasks return two vectors. Thresholds accept exact data cutoffs, an integer count, or a list of values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>t</mi><mi>:</mi><mspace width="0.278em" /><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>s</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`sensitivity_at_specificity(y_true, y_pred, *, task, min_specificity, thresholds=None, num_classes=None, num_labels=None, ignore_index=None)`

```python
y_true = [[1, 0], [0, 1], [1, 1]]
y_pred = [[0.8, 0.3], [0.4, 0.9], [0.35, 0.2]]
rustscore.sensitivity_at_specificity(y_true=y_true, y_pred=y_pred, task='multilabel', num_labels=2, min_specificity=0.75)
```

```r
y_true <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0.8, 0.3, 0.4, 0.9, 0.35, 0.2), nrow = 3, byrow = TRUE)
rustscore::sensitivity_at_specificity(y_true = y_true, y_pred = y_pred, task = "multilabel", num_labels = 2, min_specificity = 0.75)
```

Expected result is `[[0.5, 0.5], [0.8, 0.9]]`.

### specificity_at_sensitivity

Select binary, multiclass, or multilabel with task. Supply num_classes or num_labels as needed. Return the largest specificity satisfying min_sensitivity and its threshold. Binary returns two numbers and other tasks return two vectors. Thresholds accept exact data cutoffs, an integer count, or a list of values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>t</mi><mi>:</mi><mspace width="0.278em" /><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>s</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`specificity_at_sensitivity(y_true, y_pred, *, task, min_sensitivity, thresholds=None, num_classes=None, num_labels=None, ignore_index=None)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.1, 0.4, 0.35, 0.8]
rustscore.specificity_at_sensitivity(y_true=y_true, y_pred=y_pred, task='binary', min_sensitivity=0.75)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.1, 0.4, 0.35, 0.8)
rustscore::specificity_at_sensitivity(y_true = y_true, y_pred = y_pred, task = "binary", min_sensitivity = 0.75)
```

Expected result is `[0.5, 0.35]`.

### sklearn_precision_score

Divide true positives by predicted positives. Binary mode selects pos_label, default 1. Choose binary, micro, macro, weighted, samples, or null for per-label results. Use zero, one, NaN, or warn for an undefined ratio.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac></mrow></math></div>

`sklearn_precision_score(y_true, y_pred, *, labels=None, pos_label=1, average='binary', sample_weight=None, zero_division='warn')`

```python
y_true = [0, 1, 1, 0, 1]
y_pred = [1, 1, 0, 0, 1]
rustscore.sklearn_precision_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 1, 1, 0, 1)
y_pred <- c(1, 1, 0, 0, 1)
rustscore::sklearn_precision_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.66666667`.

### sklearn_recall_score

Divide true positives by actual positives. Binary mode selects pos_label, default 1. Choose binary, micro, macro, weighted, samples, or null for per-label results. Use zero, one, NaN, or warn for an undefined ratio.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>R</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`sklearn_recall_score(y_true, y_pred, *, labels=None, pos_label=1, average='binary', sample_weight=None, zero_division='warn')`

```python
y_true = [0, 1, 1, 0, 1]
y_pred = [1, 1, 0, 0, 1]
sample_weight = [1, 2, 3, 4, 5]
rustscore.sklearn_recall_score(y_true=y_true, y_pred=y_pred, pos_label=0, sample_weight=sample_weight)
```

```r
y_true <- c(0, 1, 1, 0, 1)
y_pred <- c(1, 1, 0, 0, 1)
sample_weight <- c(1, 2, 3, 4, 5)
rustscore::sklearn_recall_score(y_true = y_true, y_pred = y_pred, pos_label = 0, sample_weight = sample_weight)
```

Expected result is `0.8`.

### sklearn_f1_score

Compute the harmonic mean of precision and recall from confusion counts. Choose binary, micro, macro, weighted, samples, or null for per-label results. Use zero, one, NaN, or warn for an undefined ratio.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>F</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mi>T</mi><mi>P</mi></mrow><mrow><mn>2</mn><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`sklearn_f1_score(y_true, y_pred, *, labels=None, pos_label=1, average='binary', sample_weight=None, zero_division='warn')`

```python
y_true = [0, 1, 1, 0, 1]
y_pred = [1, 1, 0, 0, 1]
sample_weight = [1, 2, 3, 4, 5]
rustscore.sklearn_f1_score(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight)
```

```r
y_true <- c(0, 1, 1, 0, 1)
y_pred <- c(1, 1, 0, 0, 1)
sample_weight <- c(1, 2, 3, 4, 5)
rustscore::sklearn_f1_score(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight)
```

Expected result is `0.77777778`.

### sklearn_fbeta_score

Weight recall relative to precision by beta squared. Beta zero gives precision and infinity gives recall. Choose binary, micro, macro, weighted, samples, or null for per-label results. Use zero, one, NaN, or warn for an undefined ratio.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>F</mi><mi>&#x003B2;</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mi>T</mi><mi>P</mi></mrow><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mi>F</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac></mrow></math></div>

`sklearn_fbeta_score(y_true, y_pred, *, beta, labels=None, pos_label=1, average='binary', sample_weight=None, zero_division='warn')`

```python
y_true = [0, 1, 1, 0, 1]
y_pred = [1, 1, 0, 0, 1]
sample_weight = [1, 2, 3, 4, 5]
rustscore.sklearn_fbeta_score(y_true=y_true, y_pred=y_pred, beta=2, sample_weight=sample_weight)
```

```r
y_true <- c(0, 1, 1, 0, 1)
y_pred <- c(1, 1, 0, 0, 1)
sample_weight <- c(1, 2, 3, 4, 5)
rustscore::sklearn_fbeta_score(y_true = y_true, y_pred = y_pred, beta = 2, sample_weight = sample_weight)
```

Expected result is `0.72916667`.

### sklearn_jaccard_score

Divide intersecting positive labels by the union of true and predicted positives. Choose binary, micro, macro, weighted, samples, or null for per-label results. Use zero, one, or warn for an undefined ratio.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>J</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`sklearn_jaccard_score(y_true, y_pred, *, labels=None, pos_label=1, average='binary', sample_weight=None, zero_division='warn')`

```python
y_true = [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
y_pred = [[1, 1, 1], [0, 1, 0], [0, 0, 1]]
sample_weight = [2, 1, 1]
rustscore.sklearn_jaccard_score(y_true=y_true, y_pred=y_pred, average='samples', sample_weight=sample_weight)
```

```r
y_true <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 0, 0, 0, 1), nrow = 3, byrow = TRUE)
sample_weight <- c(2, 1, 1)
rustscore::sklearn_jaccard_score(y_true = y_true, y_pred = y_pred, average = "samples", sample_weight = sample_weight)
```

Expected result is `0.45833333`.

### sklearn_balanced_accuracy_score

Average per-class recall over the classes with defined recall. Set adjusted to remove the uniform chance baseline.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">A</mi></mrow><mo>&#x0003D;</mo><mfrac><mn>1</mn><mi>K</mi></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>K</mi></mrow></munderover><msub><mi>R</mi><mi>k</mi></msub><mo>&#x0002C;</mo><mspace width="1em" /><msub><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">A</mi></mrow><mrow><mrow><mi mathvariant="normal">a</mi><mi mathvariant="normal">d</mi><mi mathvariant="normal">j</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">A</mi></mrow><mo>&#x02212;</mo><mn>1</mn><mo>&#x0002F;</mo><mi>K</mi></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mn>1</mn><mo>&#x0002F;</mo><mi>K</mi></mrow></mfrac></mrow></math></div>

`sklearn_balanced_accuracy_score(y_true, y_pred, *, sample_weight=None, adjusted=False)`

```python
y_true = [0, 1, 1, 0, 1]
y_pred = [1, 1, 0, 0, 1]
sample_weight = [1, 2, 3, 4, 5]
rustscore.sklearn_balanced_accuracy_score(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight, adjusted=True)
```

```r
y_true <- c(0, 1, 1, 0, 1)
y_pred <- c(1, 1, 0, 0, 1)
sample_weight <- c(1, 2, 3, 4, 5)
rustscore::sklearn_balanced_accuracy_score(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight, adjusted = TRUE)
```

Expected result is `0.5`.

### sklearn_hamming_loss

Average the fraction of mismatched labels. Multilabel rows contribute one comparison per indicator column.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>L</mi><mrow><mi>&#x00048;</mi></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><msub><mo>&#x02211;</mo><mi>j</mi></msub><mn mathvariant="bold">1</mn><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02260;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo stretchy="false">&#x0007D;</mo></mrow><mrow><mi>C</mi><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`sklearn_hamming_loss(y_true, y_pred, *, sample_weight=None)`

```python
y_true = [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
y_pred = [[1, 1, 1], [0, 1, 0], [0, 0, 1]]
sample_weight = [2, 1, 1]
rustscore.sklearn_hamming_loss(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight)
```

```r
y_true <- matrix(c(1, 0, 1, 1, 1, 0, 0, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 1, 1, 0, 1, 0, 0, 0, 1), nrow = 3, byrow = TRUE)
sample_weight <- c(2, 1, 1)
rustscore::sklearn_hamming_loss(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight)
```

Expected result is `0.41666667`.

### sklearn_cohen_kappa_score

Compare observed and expected disagreement with optional linear or quadratic weights. Use replace_undefined_by for zero expected disagreement; its default is NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x003BA;</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>w</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>C</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mrow><mrow><msub><mo>&#x02211;</mo><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>w</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>t</mi><mi>i</mi></msub><msub><mi>p</mi><mi>j</mi></msub><mo>&#x0002F;</mo><mi>s</mi></mrow></mfrac></mrow></math></div>

`sklearn_cohen_kappa_score(y1, y2, *, labels=None, weights=None, sample_weight=None, replace_undefined_by=None)`

```python
y1 = [0, 1, 2, 2, 1]
y2 = [0, 2, 2, 0, 1]
rustscore.sklearn_cohen_kappa_score(y1=y1, y2=y2, weights='quadratic')
```

```r
y1 <- c(0, 1, 2, 2, 1)
y2 <- c(0, 2, 2, 0, 1)
rustscore::sklearn_cohen_kappa_score(y1 = y1, y2 = y2, weights = "quadratic")
```

Expected result is `0.28571429`.

### sklearn_matthews_corrcoef

Compute the coefficient from class marginals. Either constant margin gives zero.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>c</mi><mi>s</mi><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>t</mi><mi>i</mi></msub><msub><mi>p</mi><mi>i</mi></msub></mrow><mrow><msqrt><mrow><mo stretchy="false">&#x00028;</mo><msup><mi>s</mi><mn>2</mn></msup><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msubsup><mi>t</mi><mi>i</mi><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msup><mi>s</mi><mn>2</mn></msup><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msubsup><mi>p</mi><mi>i</mi><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo></mrow></msqrt></mrow></mfrac></mrow></math></div>

`sklearn_matthews_corrcoef(y_true, y_pred, *, sample_weight=None)`

```python
y_true = [0, 1, 1, 0, 1]
y_pred = [1, 1, 0, 0, 1]
sample_weight = [1, 2, 3, 4, 5]
rustscore.sklearn_matthews_corrcoef(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight)
```

```r
y_true <- c(0, 1, 1, 0, 1)
y_pred <- c(1, 1, 0, 0, 1)
sample_weight <- c(1, 2, 3, 4, 5)
rustscore::sklearn_matthews_corrcoef(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight)
```

Expected result is `0.47245559`.

### sklearn_confusion_matrix

Use actual labels as rows and predictions as columns. Labels select and order the output classes. With normalize, divide by the actual class, predicted class, or the total.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>C</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>k</mi></munder><msub><mi>w</mi><mi>k</mi></msub><mn mathvariant="bold">1</mn><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>k</mi></msub><mo>&#x0003D;</mo><mi>i</mi><mo>&#x0002C;</mo><mtext>&#x000A0;</mtext><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>k</mi></msub><mo>&#x0003D;</mo><mi>j</mi><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`sklearn_confusion_matrix(y_true, y_pred, *, labels=None, sample_weight=None, normalize=None)`

```python
y_true = [0, 1, 2, 2]
y_pred = [2, 2, 1, 2]
labels = [2, 1]
sample_weight = [1, 2, 3, 4]
rustscore.sklearn_confusion_matrix(y_true=y_true, y_pred=y_pred, labels=labels, sample_weight=sample_weight, normalize='true')
```

```r
y_true <- c(0, 1, 2, 2)
y_pred <- c(2, 2, 1, 2)
labels <- c(2, 1)
sample_weight <- c(1, 2, 3, 4)
rustscore::sklearn_confusion_matrix(y_true = y_true, y_pred = y_pred, labels = labels, sample_weight = sample_weight, normalize = "true")
```

Expected result is `[[0.57142857, 0.42857143], [1, 0]]`.

### sklearn_log_loss

Clip probabilities at float64 machine precision and sum negative natural log probabilities for the true labels. Normalize by total sample weight by default. Provide y_proba in ascending class order.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>L</mi><mrow><mi>log</mi></mrow></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><msub><mo>&#x02211;</mo><mi>c</mi></msub><msub><mi>y</mi><mrow><mi>i</mi><mi>c</mi></mrow></msub><mi>log</mi><msub><mi>p</mi><mrow><mi>i</mi><mi>c</mi></mrow></msub></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`sklearn_log_loss(y_true, y_proba, *, normalize=True, sample_weight=None, labels=None)`

```python
y_true = ['b', 'a', 'b']
y_proba = [0.8, 0.2, 0.4]
labels = ['b', 'a']
sample_weight = [1, 2, 3]
rustscore.sklearn_log_loss(y_true=y_true, y_proba=y_proba, normalize=False, labels=labels, sample_weight=sample_weight)
```

```r
y_true <- c("b", "a", "b")
y_proba <- c(0.8, 0.2, 0.4)
labels <- c("b", "a")
sample_weight <- c(1, 2, 3)
rustscore::sklearn_log_loss(y_true = y_true, y_proba = y_proba, normalize = FALSE, labels = labels, sample_weight = sample_weight)
```

Expected result is `3.4183028`.

### yardstick_accuracy

Take the fraction of matching labels. Inputs pair class labels and optional nonnegative case weights. Preserve unused classes and event order with labels. R factors supply truth levels when labels is omitted. Otherwise levels are sorted. At least two classes are required. With na_rm=True, discard pairs with missing values or weights. With na_rm=False, return NaN if any pair is missing.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>Accuracy</mo><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mspace width="0.167em" /><mo stretchy="false">[</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">]</mo></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`yardstick_accuracy(truth, estimate, *, na_rm=True, case_weights=None, labels=None)`

```python
truth = [0, 0, 1, 1]
estimate = [0, 0, 0, 1]
rustscore.yardstick_accuracy(truth=truth, estimate=estimate)
```

```r
truth <- c(0, 0, 1, 1)
estimate <- c(0, 0, 0, 1)
rustscore::yardstick_accuracy(truth = truth, estimate = estimate)
```

Expected result is `0.75`.

### yardstick_bal_accuracy

Average sensitivity and specificity. Use the binary event at the first level by default. A second event level is optional. Multiclass supports macro, micro, and macro_weighted, which uses actual support. Undefined class results are omitted when averaging. Inputs pair class labels and optional nonnegative case weights. Preserve unused classes and event order with labels. R factors supply truth levels when labels is omitted. Otherwise levels are sorted. At least two classes are required. With na_rm=True, discard pairs with missing values or weights. With na_rm=False, return NaN if any pair is missing.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>BA</mo><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mo>TPR</mo><mo>&#x0002B;</mo><mo>TNR</mo><mo stretchy="false">&#x00029;</mo><mo>&#x0002F;</mo><mn>2</mn></mrow></math></div>

`yardstick_bal_accuracy(truth, estimate, *, estimator=None, event_level='first', na_rm=True, case_weights=None, labels=None)`

```python
truth = [0, 0, 1, 1]
estimate = [0, 0, 0, 1]
rustscore.yardstick_bal_accuracy(truth=truth, estimate=estimate)
```

```r
truth <- c(0, 0, 1, 1)
estimate <- c(0, 0, 0, 1)
rustscore::yardstick_bal_accuracy(truth = truth, estimate = estimate)
```

Expected result is `0.75`.

### yardstick_precision

Divide true positives by predictions of the event. Use the binary event at the first level by default. A second event level is optional. Multiclass supports macro, micro, and macro_weighted, which uses actual support. Undefined class results are omitted when averaging. Inputs pair class labels and optional nonnegative case weights. Preserve unused classes and event order with labels. R factors supply truth levels when labels is omitted. Otherwise levels are sorted. At least two classes are required. With na_rm=True, discard pairs with missing values or weights. With na_rm=False, return NaN if any pair is missing.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>Precision</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac></mrow></math></div>

`yardstick_precision(truth, estimate, *, estimator=None, event_level='first', na_rm=True, case_weights=None, labels=None)`

```python
truth = [0, 0, 1, 1]
estimate = [0, 0, 0, 1]
rustscore.yardstick_precision(truth=truth, estimate=estimate)
```

```r
truth <- c(0, 0, 1, 1)
estimate <- c(0, 0, 0, 1)
rustscore::yardstick_precision(truth = truth, estimate = estimate)
```

Expected result is `0.66666667`.

### yardstick_recall

Divide true positives by actual observations of the event. Use the binary event at the first level by default. A second event level is optional. Multiclass supports macro, micro, and macro_weighted, which uses actual support. Undefined class results are omitted when averaging. Inputs pair class labels and optional nonnegative case weights. Preserve unused classes and event order with labels. R factors supply truth levels when labels is omitted. Otherwise levels are sorted. At least two classes are required. With na_rm=True, discard pairs with missing values or weights. With na_rm=False, return NaN if any pair is missing.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>Recall</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`yardstick_recall(truth, estimate, *, estimator=None, event_level='first', na_rm=True, case_weights=None, labels=None)`

```python
truth = [0, 0, 1, 1]
estimate = [0, 0, 0, 1]
rustscore.yardstick_recall(truth=truth, estimate=estimate)
```

```r
truth <- c(0, 0, 1, 1)
estimate <- c(0, 0, 0, 1)
rustscore::yardstick_recall(truth = truth, estimate = estimate)
```

Expected result is `1`.

### yardstick_f_meas

Combine precision and recall with beta. An undefined precision or recall gives NaN for that class. Use the binary event at the first level by default. A second event level is optional. Multiclass supports macro, micro, and macro_weighted, which uses actual support. Undefined class results are omitted when averaging. Inputs pair class labels and optional nonnegative case weights. Preserve unused classes and event order with labels. R factors supply truth levels when labels is omitted. Otherwise levels are sorted. At least two classes are required. With na_rm=True, discard pairs with missing values or weights. With na_rm=False, return NaN if any pair is missing.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>F</mi><mi>&#x003B2;</mi></msub><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mfrac><mrow><mi>P</mi><mi>R</mi></mrow><mrow><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mi>P</mi><mo>&#x0002B;</mo><mi>R</mi></mrow></mfrac></mrow></math></div>

`yardstick_f_meas(truth, estimate, *, beta=1.0, estimator=None, event_level='first', na_rm=True, case_weights=None, labels=None)`

```python
truth = [0, 0, 1, 1]
estimate = [0, 0, 0, 1]
rustscore.yardstick_f_meas(truth=truth, estimate=estimate)
```

```r
truth <- c(0, 0, 1, 1)
estimate <- c(0, 0, 0, 1)
rustscore::yardstick_f_meas(truth = truth, estimate = estimate)
```

Expected result is `0.8`.

### yardstick_mcc

Compare observed agreement with agreement expected from the class marginals. Degenerate marginals return NaN. Inputs pair class labels and optional nonnegative case weights. Preserve unused classes and event order with labels. R factors supply truth levels when labels is omitted. Otherwise levels are sorted. At least two classes are required. With na_rm=True, discard pairs with missing values or weights. With na_rm=False, return NaN if any pair is missing.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>MCC</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>c</mi><mi>t</mi><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>a</mi><mi>i</mi></msub><msub><mi>p</mi><mi>i</mi></msub></mrow><mrow><msqrt><mrow><mo stretchy="false">&#x00028;</mo><msup><mi>t</mi><mn>2</mn></msup><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msubsup><mi>a</mi><mi>i</mi><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msup><mi>t</mi><mn>2</mn></msup><mo>&#x02212;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><msubsup><mi>p</mi><mi>i</mi><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo></mrow></msqrt></mrow></mfrac></mrow></math></div>

`yardstick_mcc(truth, estimate, *, na_rm=True, case_weights=None, labels=None)`

```python
truth = [0, 0, 1, 1]
estimate = [0, 0, 0, 1]
rustscore.yardstick_mcc(truth=truth, estimate=estimate)
```

```r
truth <- c(0, 0, 1, 1)
estimate <- c(0, 0, 0, 1)
rustscore::yardstick_mcc(truth = truth, estimate = estimate)
```

Expected result is `0.57735027`.

### yardstick_kap

Scale weighted disagreement by chance disagreement. Use none, linear, or quadratic weighting over the given label order. Inputs pair class labels and optional nonnegative case weights. Preserve unused classes and event order with labels. R factors supply truth levels when labels is omitted. Otherwise levels are sorted. At least two classes are required. With na_rm=True, discard pairs with missing values or weights. With na_rm=False, return NaN if any pair is missing.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>&#x003BA;</mi><mi>w</mi></msub><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0002C;</mo><mi>j</mi></mrow></msub><msub><mi>w</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>O</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mrow><mrow><msub><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0002C;</mo><mi>j</mi></mrow></msub><msub><mi>w</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>E</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mrow></mfrac></mrow></math></div>

`yardstick_kap(truth, estimate, *, weighting='none', na_rm=True, case_weights=None, labels=None)`

```python
truth = [0, 0, 1, 1]
estimate = [0, 0, 0, 1]
rustscore.yardstick_kap(truth=truth, estimate=estimate)
```

```r
truth <- c(0, 0, 1, 1)
estimate <- c(0, 0, 0, 1)
rustscore::yardstick_kap(truth = truth, estimate = estimate)
```

Expected result is `0.5`.

### yardstick_conf_mat

Return the ordered class labels and a matrix with predictions as rows and truth as columns. Missing pairs are omitted. Inputs pair class labels and optional nonnegative case weights. Preserve unused classes and event order with labels. R factors supply truth levels when labels is omitted. Otherwise levels are sorted. At least two classes are required.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>C</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>k</mi></munder><msub><mi>w</mi><mi>k</mi></msub><mspace width="0.167em" /><mo stretchy="false">[</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>k</mi></msub><mo>&#x0003D;</mo><mi>i</mi><mo>&#x02227;</mo><msub><mi>y</mi><mi>k</mi></msub><mo>&#x0003D;</mo><mi>j</mi><mo stretchy="false">]</mo></mrow></math></div>

`yardstick_conf_mat(truth, estimate, *, case_weights=None, labels=None)`

```python
truth = [0, 0, 1, 1]
estimate = [0, 0, 0, 1]
rustscore.yardstick_conf_mat(truth=truth, estimate=estimate)
```

```r
truth <- c(0, 0, 1, 1)
estimate <- c(0, 0, 0, 1)
rustscore::yardstick_conf_mat(truth = truth, estimate = estimate)
```

Expected result is `[[0, 1], [[2, 1], [0, 1]]]`.

### sklearn_accuracy_score

Calculate the weighted fraction of correct predictions. Set normalize to false for a weighted count. Dense inputs accept class label vectors or Boolean and zero-one indicator matrices. In multilabel classification, every label in a row must match. With normalize=false and Boolean weights, return one if any positively weighted prediction is correct, or zero otherwise.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>Accuracy</mo><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mspace width="0.167em" /><mrow><mn mathvariant="double-struck">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mover accent="true"><mrow><mi>y</mi></mrow><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x0007D;</mo></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`sklearn_accuracy_score(y_true, y_pred, *, normalize=True, sample_weight=None)`

```python
y_true = [[0, 1], [1, 1], [1, 0]]
y_pred = [[0, 1], [1, 0], [1, 0]]
sample_weight = [1, 3, 2]
rustscore.sklearn_accuracy_score(y_true=y_true, y_pred=y_pred, sample_weight=sample_weight)
```

```r
y_true <- matrix(c(0, 1, 1, 1, 1, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0, 1, 1, 0, 1, 0), nrow = 3, byrow = TRUE)
sample_weight <- c(1, 3, 2)
rustscore::sklearn_accuracy_score(y_true = y_true, y_pred = y_pred, sample_weight = sample_weight)
```

Expected result is `0.5`.

### sklearn_zero_one_loss

Calculate the weighted fraction of incorrect predictions. Set normalize to false for a weighted count. Dense inputs accept class label vectors or Boolean and zero-one indicator matrices. In multilabel classification, every label in a row must match. With normalize=false and Boolean weights, subtract whether any positively weighted row matches from the number of true weights.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>L</mi><mrow><mn>0</mn><mo>&#x0002F;</mo><mn>1</mn></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mspace width="0.167em" /><mrow><mn mathvariant="double-struck">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02260;</mo><msub><mover accent="true"><mrow><mi>y</mi></mrow><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x0007D;</mo></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`sklearn_zero_one_loss(y_true, y_pred, *, normalize=True, sample_weight=None)`

```python
y_true = ['dog', 'fox', 'cat']
y_pred = ['dog', 'dog', 'cat']
sample_weight = [1, 3, 2]
rustscore.sklearn_zero_one_loss(y_true=y_true, y_pred=y_pred, normalize=False, sample_weight=sample_weight)
```

```r
y_true <- c("dog", "fox", "cat")
y_pred <- c("dog", "dog", "cat")
sample_weight <- c(1, 3, 2)
rustscore::sklearn_zero_one_loss(y_true = y_true, y_pred = y_pred, normalize = FALSE, sample_weight = sample_weight)
```

Expected result is `3`.

### sklearn_top_k_accuracy_score

Calculate the weighted fraction or count of true labels in the top k scores. Larger class indices win ties. Multiclass score columns follow sorted class labels. Supply labels in sorted order if some classes are absent. For binary k equal to one, accept one score per row and predict the higher class above 0.5 if all scores are probabilities in [0, 1], or above zero otherwise. With normalize=false and Boolean weights, return one if any positively weighted prediction is correct, or zero otherwise.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo /><mrow><mi>A</mi><mi>c</mi><mi>c</mi><mi>u</mi><mi>r</mi><mi>a</mi><mi>c</mi><mi>y</mi><mi>@</mi></mrow><mi>k</mi><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub><mspace width="0.167em" /><mrow><mn mathvariant="double-struck">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02208;</mo><msub><mo>Top</mo><mi>k</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>s</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007D;</mo></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`sklearn_top_k_accuracy_score(y_true, y_score, *, k=2, normalize=True, sample_weight=None, labels=None)`

```python
y_true = ['a', 'c', 'b', 'b']
y_score = [[0.5, 0.5, 0.5], [0, 0.7, 0.7], [0.2, 0.2, 0.1], [0.1, 0.6, 0.6]]
sample_weight = [1, 3, 4, 2]
rustscore.sklearn_top_k_accuracy_score(y_true=y_true, y_score=y_score, k=1, sample_weight=sample_weight)
```

```r
y_true <- c("a", "c", "b", "b")
y_score <- matrix(c(0.5, 0.5, 0.5, 0, 0.7, 0.7, 0.2, 0.2, 0.1, 0.1, 0.6, 0.6), nrow = 4, byrow = TRUE)
sample_weight <- c(1, 3, 4, 2)
rustscore::sklearn_top_k_accuracy_score(y_true = y_true, y_score = y_score, k = 1, sample_weight = sample_weight)
```

Expected result is `0.7`.

### evaluate_confusion_matrix

Add each sample's weight to its reference row and prediction column. Infer labels in sorted order or use the supplied labels in order and exclude samples outside them. Use normalize='true', 'pred', or 'all' to divide by row, column, or total mass. The Evaluate multilabel configuration accepts a single column per sample; use multilabel_confusion_matrix for independent label columns.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>C</mi><mrow><mi>a</mi><mi>b</mi></mrow></msub><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><msub><mi>w</mi><mi>i</mi></msub><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mi>a</mi><mo>&#x0002C;</mo><mspace width="0.167em" /><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x0003D;</mo><mi>b</mi><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`evaluate_confusion_matrix(references, predictions, *, labels=None, sample_weight=None, normalize=None)`

```python
references = [0, 1, 1, 0]
predictions = [0, 0, 1, 1]
labels = [1, 0]
sample_weight = [2, 1, 3, 1]
rustscore.evaluate_confusion_matrix(references=references, predictions=predictions, labels=labels, sample_weight=sample_weight, normalize='true')
```

```r
references <- c(0, 1, 1, 0)
predictions <- c(0, 0, 1, 1)
labels <- c(1, 0)
sample_weight <- c(2, 1, 3, 1)
rustscore::evaluate_confusion_matrix(references = references, predictions = predictions, labels = labels, sample_weight = sample_weight, normalize = "true")
```

Expected result is `[[0.75, 0.25], [0.33333333, 0.66666667]]`.

### evaluate_roc_auc

Convert scores through Evaluate's float32 storage, group equal scores, and integrate the ROC curve by trapezoids. In binary mode the larger reference label is positive. Set max_fpr for a standardized partial area in binary or multilabel mode. Multiclass requires probability rows and multi_class='ovr' or 'ovo'. One-vs-rest supports macro, weighted, micro, or per-class averaging. One-vs-one uses macro or weighted averaging and has no sample weights. Multilabel also supports samples averaging.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>A</mi><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>m</mi></mrow></munderover><mfrac><mrow><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mi>x</mi><mrow><mi>j</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msub><mi>z</mi><mi>j</mi></msub><mo>&#x0002B;</mo><msub><mi>z</mi><mrow><mi>j</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><mn>2</mn></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>A</mi><mi>p</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>2</mn></mrow></mfrac><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><mfrac><mrow><msubsup><mo>&#x0222B;</mo><mn>0</mn><mi>p</mi></msubsup><mi>z</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mi>d</mi><mi>x</mi><mo>&#x02212;</mo><msup><mi>p</mi><mn>2</mn></msup><mo>&#x0002F;</mo><mn>2</mn></mrow><mrow><mi>p</mi><mo>&#x02212;</mo><msup><mi>p</mi><mn>2</mn></msup><mo>&#x0002F;</mo><mn>2</mn></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`evaluate_roc_auc(references, prediction_scores, *, average='macro', sample_weight=None, max_fpr=None, multi_class='raise', labels=None)`

```python
references = [0, 0, 1, 1]
prediction_scores = [0.1, 0.4, 0.35, 0.8]
rustscore.evaluate_roc_auc(references=references, prediction_scores=prediction_scores, max_fpr=0.5)
```

```r
references <- c(0, 0, 1, 1)
prediction_scores <- c(0.1, 0.4, 0.35, 0.8)
rustscore::evaluate_roc_auc(references = references, prediction_scores = prediction_scores, max_fpr = 0.5)
```

Expected result is `0.66666667`.

### torch_accuracy

Compute the fraction of correct classifications. Select binary, multiclass, or multilabel task. Provide num_classes or num_labels as required. The count-based reductions default to micro. Input shapes and numeric domains are always checked.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">y</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">N</mi></mrow></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">N</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></mfrac></mrow></math></div>

`torch_accuracy(y_true, y_pred, *, task, threshold=0.5, num_classes=None, num_labels=None, average='micro', multidim_average='global', top_k=1, ignore_index=None, validate_args=True)`

```python
y_true = [0, 0, 0, 1]
y_pred = [0, 0, 0, 0]
rustscore.torch_accuracy(y_true=y_true, y_pred=y_pred, task='multiclass', num_classes=2)
```

```r
y_true <- c(0, 0, 0, 1)
y_pred <- c(0, 0, 0, 0)
rustscore::torch_accuracy(y_true = y_true, y_pred = y_pred, task = "multiclass", num_classes = 2)
```

Expected result is `0.75`.

### torch_f1_score

Compute the harmonic mean of precision and recall. Select binary, multiclass, or multilabel task. Provide num_classes or num_labels as required. The count-based reductions default to micro. Input shapes and numeric domains are always checked.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>F</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mspace width="0.167em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow></mrow><mrow><mn>2</mn><mspace width="0.167em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></mfrac></mrow></math></div>

`torch_f1_score(y_true, y_pred, *, task, threshold=0.5, num_classes=None, num_labels=None, average='micro', multidim_average='global', top_k=1, ignore_index=None, validate_args=True, zero_division=0)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.3, 0.8, 0.4, 0.9]
rustscore.torch_f1_score(y_true=y_true, y_pred=y_pred, task='binary')
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.3, 0.8, 0.4, 0.9)
rustscore::torch_f1_score(y_true = y_true, y_pred = y_pred, task = "binary")
```

Expected result is `0.5`.

### torch_fbeta_score

Combine precision and recall using beta, default one. Select binary, multiclass, or multilabel task. Provide num_classes or num_labels as required. The count-based reductions default to micro. Input shapes and numeric domains are always checked.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>F</mi><mrow><mi>&#x003B2;</mi></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow></mrow><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></mfrac></mrow></math></div>

`torch_fbeta_score(y_true, y_pred, *, task, beta=1, threshold=0.5, num_classes=None, num_labels=None, average='micro', multidim_average='global', top_k=1, ignore_index=None, validate_args=True, zero_division=0)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.3, 0.8, 0.4, 0.9]
rustscore.torch_fbeta_score(y_true=y_true, y_pred=y_pred, task='binary')
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.3, 0.8, 0.4, 0.9)
rustscore::torch_fbeta_score(y_true = y_true, y_pred = y_pred, task = "binary")
```

Expected result is `0.5`.

### torch_precision

Divide true positives by predicted positives. Select binary, multiclass, or multilabel task. Provide num_classes or num_labels as required. The count-based reductions default to micro. Input shapes and numeric domains are always checked.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow></mrow></mfrac></mrow></math></div>

`torch_precision(y_true, y_pred, *, task, threshold=0.5, num_classes=None, num_labels=None, average='micro', multidim_average='global', top_k=1, ignore_index=None, validate_args=True, zero_division=0)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.3, 0.8, 0.4, 0.9]
rustscore.torch_precision(y_true=y_true, y_pred=y_pred, task='binary')
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.3, 0.8, 0.4, 0.9)
rustscore::torch_precision(y_true = y_true, y_pred = y_pred, task = "binary")
```

Expected result is `0.5`.

### torch_recall

Divide true positives by actual positives. Select binary, multiclass, or multilabel task. Provide num_classes or num_labels as required. The count-based reductions default to micro. Input shapes and numeric domains are always checked.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">l</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></mfrac></mrow></math></div>

`torch_recall(y_true, y_pred, *, task, threshold=0.5, num_classes=None, num_labels=None, average='micro', multidim_average='global', top_k=1, ignore_index=None, validate_args=True, zero_division=0)`

```python
y_true = [0, 0, 0, 1]
y_pred = [0, 0, 0, 0]
rustscore.torch_recall(y_true=y_true, y_pred=y_pred, task='multiclass', num_classes=2)
```

```r
y_true <- c(0, 0, 0, 1)
y_pred <- c(0, 0, 0, 0)
rustscore::torch_recall(y_true = y_true, y_pred = y_pred, task = "multiclass", num_classes = 2)
```

Expected result is `0.75`.

### torch_specificity

Divide true negatives by actual negatives. Select binary, multiclass, or multilabel task. Provide num_classes or num_labels as required. The count-based reductions default to micro. Input shapes and numeric domains are always checked.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">N</mi></mrow></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">N</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow></mrow></mfrac></mrow></math></div>

`torch_specificity(y_true, y_pred, *, task, threshold=0.5, num_classes=None, num_labels=None, average='micro', multidim_average='global', top_k=1, ignore_index=None, validate_args=True)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0.3, 0.8, 0.4, 0.9]
rustscore.torch_specificity(y_true=y_true, y_pred=y_pred, task='binary')
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0.3, 0.8, 0.4, 0.9)
rustscore::torch_specificity(y_true = y_true, y_pred = y_pred, task = "binary")
```

Expected result is `0.5`.

### torch_hamming_distance

Return the fraction of incorrect positions. Select binary, multiclass, or multilabel task. Provide num_classes or num_labels as required. The count-based reductions default to micro. Input shapes and numeric domains are always checked.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>H</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><mrow><mn mathvariant="double-struck">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02260;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`torch_hamming_distance(y_true, y_pred, *, task, threshold=0.5, num_classes=None, num_labels=None, average='micro', multidim_average='global', top_k=1, ignore_index=None, validate_args=True)`

```python
y_true = [0, 0, 0, 1]
y_pred = [0, 0, 0, 0]
rustscore.torch_hamming_distance(y_true=y_true, y_pred=y_pred, task='multiclass', num_classes=2)
```

```r
y_true <- c(0, 0, 0, 1)
y_pred <- c(0, 0, 0, 0)
rustscore::torch_hamming_distance(y_true = y_true, y_pred = y_pred, task = "multiclass", num_classes = 2)
```

Expected result is `0.25`.

### torch_jaccard_index

Divide true positives by the union of true and predicted positives. Select binary, multiclass, or multilabel task. The default averaging is macro. Provide num_classes for multiclass or num_labels for multilabel. Input shapes and numeric domains are always checked.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>J</mi><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow></mrow></mfrac></mrow></math></div>

`torch_jaccard_index(y_true, y_pred, *, task, threshold=0.5, num_classes=None, num_labels=None, average='macro', ignore_index=None, validate_args=True, zero_division=0)`

```python
y_true = [0, 0, 0, 1]
y_pred = [0, 0, 0, 0]
rustscore.torch_jaccard_index(y_true=y_true, y_pred=y_pred, task='multiclass', num_classes=2)
```

```r
y_true <- c(0, 0, 0, 1)
y_pred <- c(0, 0, 0, 0)
rustscore::torch_jaccard_index(y_true = y_true, y_pred = y_pred, task = "multiclass", num_classes = 2)
```

Expected result is `0.375`.

### torch_exact_match

A sample matches when every nonignored position agrees. Select multiclass or multilabel task and provide num_classes or num_labels. Input shapes and numeric domains are always checked.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">M</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><mrow><mn mathvariant="double-struck">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`torch_exact_match(y_true, y_pred, *, task, num_classes=None, num_labels=None, threshold=0.5, multidim_average='global', ignore_index=None, validate_args=True)`

```python
y_true = [[1, 0], [0, 1], [1, 1]]
y_pred = [[1, 0], [1, 1], [1, 1]]
rustscore.torch_exact_match(y_true=y_true, y_pred=y_pred, task='multilabel', num_labels=2)
```

```r
y_true <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(1, 0, 1, 1, 1, 1), nrow = 3, byrow = TRUE)
rustscore::torch_exact_match(y_true = y_true, y_pred = y_pred, task = "multilabel", num_labels = 2)
```

Expected result is `0.66666667`.

### binary_hinge_loss

Average the positive part of one minus the signed margin. Use dense targets and floating scores of equal shape. If any retained score lies outside [0, 1], apply sigmoid. Set squared for squared hinge. Matching ignore_index targets are removed before logits are detected.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>L</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><mo>max</mo><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo>&#x0002C;</mo><mn>1</mn><mo>&#x02212;</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo><msub><mi>p</mi><mi>i</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mi>q</mi></msup><mo>&#x0002C;</mo><mspace width="1em" /><mi>q</mi><mo>&#x02208;</mo><mo stretchy="false">&#x0007B;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>2</mn><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`binary_hinge_loss(y_true, y_pred, *, squared=False, ignore_index=None, validate_args=False)`

```python
y_true = [0, 0, 1, 1, 1]
y_pred = [0.25, 0.25, 0.55, 0.75, 0.75]
rustscore.binary_hinge_loss(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1, 1)
y_pred <- c(0.25, 0.25, 0.55, 0.75, 0.75)
rustscore::binary_hinge_loss(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.69`.

### multiclass_hinge_loss

Use scores of shape (N, C, ...) and targets (N, ...). If any retained score lies outside [0, 1], apply softmax across classes. Crammer–Singer returns a scalar; one-vs-all returns one loss per class. Set squared for squared hinge. Matching ignore_index targets are removed before logits are detected.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">S</mi></mrow></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><mo>max</mo><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo>&#x0002C;</mo><mn>1</mn><mo>&#x02212;</mo><msub><mi>p</mi><mrow><mi>i</mi><mo>&#x0002C;</mo><msub><mi>y</mi><mi>i</mi></msub></mrow></msub><mo>&#x0002B;</mo><msub><mo>max</mo><mrow><mi>c</mi><mo>&#x02260;</mo><msub><mi>y</mi><mi>i</mi></msub></mrow></msub><msub><mi>p</mi><mrow><mi>i</mi><mo>&#x0002C;</mo><mi>c</mi></mrow></msub><msup><mo stretchy="false">&#x00029;</mo><mi>q</mi></msup></mrow></math></div>

`multiclass_hinge_loss(y_true, y_pred, *, num_classes, squared=False, multiclass_mode='crammer-singer', ignore_index=None, validate_args=False)`

```python
y_true = [0, 1, 2, 0]
y_pred = [[0.25, 0.2, 0.55], [0.55, 0.05, 0.4], [0.1, 0.3, 0.6], [0.9, 0.05, 0.05]]
rustscore.multiclass_hinge_loss(y_true=y_true, y_pred=y_pred, num_classes=3, multiclass_mode='one-vs-all')
```

```r
y_true <- c(0, 1, 2, 0)
y_pred <- matrix(c(0.25, 0.2, 0.55, 0.55, 0.05, 0.4, 0.1, 0.3, 0.6, 0.9, 0.05, 0.05), nrow = 4, byrow = TRUE)
rustscore::multiclass_hinge_loss(y_true = y_true, y_pred = y_pred, num_classes = 3, multiclass_mode = "one-vs-all")
```

Expected result is `[0.875, 1.125, 1.1]`.

### torch_hinge_loss

Select binary or multiclass task and supply num_classes for multiclass. Scores outside [0, 1] are normalized with sigmoid or softmax. The multiclass mode controls scalar or per-class output. Set squared for squared hinge. Matching ignore_index targets are removed before logits are detected.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>L</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><mo>max</mo><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo>&#x0002C;</mo><mn>1</mn><mo>&#x02212;</mo><msub><mi>m</mi><mi>i</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mi>q</mi></msup><mo>&#x0002C;</mo><mspace width="1em" /><mi>q</mi><mo>&#x02208;</mo><mo stretchy="false">&#x0007B;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>2</mn><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`torch_hinge_loss(y_true, y_pred, *, task, num_classes=None, squared=False, multiclass_mode='crammer-singer', ignore_index=None, validate_args=True)`

```python
y_true = [0, 1, 2, 0]
y_pred = [[0.25, 0.2, 0.55], [0.55, 0.05, 0.4], [0.1, 0.3, 0.6], [0.9, 0.05, 0.05]]
rustscore.torch_hinge_loss(y_true=y_true, y_pred=y_pred, task='multiclass', num_classes=3)
```

```r
y_true <- c(0, 1, 2, 0)
y_pred <- matrix(c(0.25, 0.2, 0.55, 0.55, 0.05, 0.4, 0.1, 0.3, 0.6, 0.9, 0.05, 0.05), nrow = 4, byrow = TRUE)
rustscore::torch_hinge_loss(y_true = y_true, y_pred = y_pred, task = "multiclass", num_classes = 3)
```

Expected result is `0.9125`.

## Clustering

### adjusted_rand_index

Pairwise agreement adjusted for chance.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">R</mi><mi mathvariant="normal">I</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">I</mi></mrow><mo>&#x02212;</mo><mi>&#x1D53C;</mi><mo stretchy="false">[</mo><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">I</mi></mrow><mo stretchy="false">]</mo></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>&#x1D53C;</mi><mo stretchy="false">[</mo><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">I</mi></mrow><mo stretchy="false">]</mo></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">N</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">I</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>I</mi><mo stretchy="false">&#x00028;</mo><mi>C</mi><mi>;</mi><mi>K</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>M</mi><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">(</mo><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>C</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>K</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">)</mo></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>h</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>C</mi><mo>&#x02223;</mo><mi>K</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>C</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>K</mi><mo>&#x02223;</mo><mi>C</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>K</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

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

Sum of p(i,j) × log(p(i,j)/(p(i) × p(j))). Set contingency to supply a dense matrix of nonnegative integral cell counts. The two label arguments are ignored in this mode and can be None or NULL.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>I</mi><mo stretchy="false">&#x00028;</mo><mi>C</mi><mi>;</mi><mi>K</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><munder><mo>&#x02211;</mo><mi>j</mi></munder><msub><mi>p</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mi>ln</mi><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><msub><mi>p</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mrow><mrow><msub><mi>p</mi><mi>i</mi></msub><msub><mi>p</mi><mi>j</mi></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`mutual_information(y_true, y_pred, *, contingency=None)`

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>V</mi><mrow><mi>&#x003B2;</mi></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><mi>&#x003B2;</mi><mo stretchy="false">&#x00029;</mo><mi>h</mi><mi>c</mi></mrow><mrow><mi>&#x003B2;</mi><mi>h</mi><mo>&#x0002B;</mo><mi>c</mi></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">I</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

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

Mutual information adjusted for chance and normalized. The legacy default keeps the 0.4 behavior. Set compatibility to sklearn for its signed epsilon floors. With minimum-entropy normalization and exactly one nontrivial all-singleton partition, the sklearn mode returns one as the exact zero-over-zero limit. Floating-point rounding near that limit can vary in scikit-learn.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">I</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>I</mi><mo stretchy="false">&#x00028;</mo><mi>C</mi><mi>;</mi><mi>K</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>&#x1D53C;</mi><mo stretchy="false">[</mo><mi>I</mi><mo stretchy="false">&#x00028;</mo><mi>C</mi><mi>;</mi><mi>K</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">]</mo></mrow><mrow><mi>M</mi><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">(</mo><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>C</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>K</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">)</mo><mo>&#x02212;</mo><mi>&#x1D53C;</mi><mo stretchy="false">[</mo><mi>I</mi><mo stretchy="false">&#x00028;</mo><mi>C</mi><mi>;</mi><mi>K</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">]</mo></mrow></mfrac></mrow></math></div>

`adjusted_mutual_info_score(y_true, y_pred, *, average_method='arithmetic', compatibility='legacy')`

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">I</mi></mrow><mo>&#x0003D;</mo><msqrt><mrow><mfrac><mrow><mi>T</mi><msup><mi>P</mi><mn>2</mn></msup></mrow><mrow><mo stretchy="false">&#x00028;</mo><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></msqrt></mrow></math></div>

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

Counts of samples in each pair of true and predicted clusters. Set eps to add a nonnegative constant to every cell and return real-valued entries. The default returns integral counts.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>N</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>&#x02113;</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>&#x02113;</mi></msub><mo>&#x0003D;</mo><mi>i</mi><mo>&#x0002C;</mo><mtext>&#x000A0;</mtext><msub><mover><mrow><mi>y</mi></mrow><mo>&#x0005E;</mo></mover><mi>&#x02113;</mi></msub><mo>&#x0003D;</mo><mi>j</mi><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`contingency_matrix(y_true, y_pred, *, eps=None)`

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">h</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">e</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mfrac><mrow><msub><mi>b</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>a</mi><mi>i</mi></msub></mrow><mrow><mo>max</mo><mo stretchy="false">&#x00028;</mo><msub><mi>a</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>b</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">H</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>K</mi></mrow></msubsup><msub><mi>n</mi><mi>k</mi></msub><mo>&#x02016;</mo><msub><mi>&#x003BC;</mi><mi>k</mi></msub><mo>&#x02212;</mo><mi>&#x003BC;</mi><msup><mo>&#x02016;</mo><mn>2</mn></msup><mo>&#x0002F;</mo><mo stretchy="false">&#x00028;</mo><mi>K</mi><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>K</mi></mrow></msubsup><msub><mo>&#x02211;</mo><mrow><mi>x</mi><mo>&#x02208;</mo><msub><mi>C</mi><mi>k</mi></msub></mrow></msub><mo>&#x02016;</mo><mi>x</mi><mo>&#x02212;</mo><msub><mi>&#x003BC;</mi><mi>k</mi></msub><msup><mo>&#x02016;</mo><mn>2</mn></msup><mo>&#x0002F;</mo><mo stretchy="false">&#x00028;</mo><mi>n</mi><mo>&#x02212;</mo><mi>K</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">D</mi><mi mathvariant="normal">B</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>K</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>K</mi></mrow></munderover><msub><mo>max</mo><mrow><mi>j</mi><mo>&#x02260;</mo><mi>i</mi></mrow></msub><mfrac><mrow><msub><mi>s</mi><mi>i</mi></msub><mo>&#x0002B;</mo><msub><mi>s</mi><mi>j</mi></msub></mrow><mrow><mi>d</mi><mo stretchy="false">&#x00028;</mo><msub><mi>&#x003BC;</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>&#x003BC;</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>s</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>b</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>a</mi><mi>i</mi></msub></mrow><mrow><mo>max</mo><mo stretchy="false">&#x00028;</mo><msub><mi>a</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>b</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>&#x00028;</mo><mtable><mtr><mtd><mi>T</mi><mi>N</mi></mtd><mtd><mi>F</mi><mi>P</mi></mtd></mtr><mtr><mtd><mi>F</mi><mi>N</mi></mtd><mtd><mi>T</mi><mi>P</mi></mtd></mtr></mtable><mo>&#x00029;</mo></mrow></math></div>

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

### homogeneity_completeness_v_measure

Calculate the three scores from one contingency table and return them in that order. Beta controls the weight of completeness. Two empty labelings return [1, 1, 1].

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mi>h</mi><mo>&#x0002C;</mo><mi>c</mi><mo>&#x0002C;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><mi>&#x003B2;</mi><mo stretchy="false">&#x00029;</mo><mi>h</mi><mi>c</mi></mrow><mrow><mi>&#x003B2;</mi><mi>h</mi><mo>&#x0002B;</mo><mi>c</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo>&#x0002C;</mo><mspace width="1em" /><mi>h</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>Y</mi><mo>&#x02223;</mo><mover accent="true"><mi>Y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>Y</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><mi>H</mi><mo stretchy="false">&#x00028;</mo><mover accent="true"><mi>Y</mi><mo>&#x0005E;</mo></mover><mo>&#x02223;</mo><mi>Y</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>H</mi><mo stretchy="false">&#x00028;</mo><mover accent="true"><mi>Y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`homogeneity_completeness_v_measure(y_true, y_pred, *, beta=1.0)`

```python
y_true = [0, 0, 1, 1]
y_pred = [0, 0, 1, 2]
rustscore.homogeneity_completeness_v_measure(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 1, 1)
y_pred <- c(0, 0, 1, 2)
rustscore::homogeneity_completeness_v_measure(y_true = y_true, y_pred = y_pred)
```

Expected result is `[1, 0.66666667, 0.8]`.

### entropy

Sum the negative product of each label frequency and its natural logarithm. The scikit-learn 1.9.1 convention returns one for empty input and zero for a constant partition.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>Y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo>&#x02212;</mo><munder><mo>&#x02211;</mo><mi>k</mi></munder><msub><mi>p</mi><mi>k</mi></msub><mi>log</mi><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>p</mi><mi>k</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>n</mi><mi>k</mi></msub></mrow><mrow><mi>n</mi></mrow></mfrac></mrow></math></div>

`entropy(labels)`

```python
labels = [0, 0, 1, 1]
rustscore.entropy(labels=labels)
```

```r
labels <- c(0, 0, 1, 1)
rustscore::entropy(labels = labels)
```

Expected result is `0.69314718`.

### dunn_index

Divide the smallest distance between cluster centroids by the largest distance of any sample to its own centroid. Use the specified norm order p. At least two clusters are required. Zero radius gives positive infinity if centroid separation is positive and NaN if it is also zero.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>D</mi><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>min</mo><mrow><mi>i</mi><mo>&#x0003C;</mo><mi>j</mi></mrow></msub><mo>&#x02016;</mo><msub><mi>&#x003BC;</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>&#x003BC;</mi><mi>j</mi></msub><msub><mo>&#x02016;</mo><mi>p</mi></msub></mrow><mrow><msub><mo>max</mo><mi>i</mi></msub><msub><mo>max</mo><mrow><mi>x</mi><mo>&#x02208;</mo><msub><mi>C</mi><mi>i</mi></msub></mrow></msub><mo>&#x02016;</mo><mi>x</mi><mo>&#x02212;</mo><msub><mi>&#x003BC;</mi><mi>i</mi></msub><msub><mo>&#x02016;</mo><mi>p</mi></msub></mrow></mfrac></mrow></math></div>

`dunn_index(data, labels, *, p=2)`

```python
data = [[0, 0], [0.5, 0], [1, 0], [0.5, 1]]
labels = [0, 0, 0, 1]
rustscore.dunn_index(data=data, labels=labels)
```

```r
data <- matrix(c(0, 0, 0.5, 0, 1, 0, 0.5, 1), nrow = 4, byrow = TRUE)
labels <- c(0, 0, 0, 1)
rustscore::dunn_index(data = data, labels = labels)
```

Expected result is `2`.

### cluster_accuracy

Use the Hungarian algorithm to maximize the sum of matched contingency counts, then divide by the number of samples. Unmatched clusters contribute zero. Pass num_classes for zero-based integer labels bounded by num_classes. The default infers each partition's cluster identifiers.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>A</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><msub><mo>max</mo><mi>M</mi></msub><munder><mo>&#x02211;</mo><mrow><mo stretchy="false">&#x00028;</mo><mi>i</mi><mo>&#x0002C;</mo><mi>j</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02208;</mo><mi>M</mi></mrow></munder><msub><mi>n</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mrow></math></div>

`cluster_accuracy(y_true, y_pred, *, num_classes=None)`

```python
y_true = [0, 0, 0, 0, 0, 1, 1]
y_pred = [0, 0, 0, 1, 1, 0, 0]
rustscore.cluster_accuracy(y_true=y_true, y_pred=y_pred, num_classes=2)
```

```r
y_true <- c(0, 0, 0, 0, 0, 1, 1)
y_pred <- c(0, 0, 0, 1, 1, 0, 0)
rustscore::cluster_accuracy(y_true = y_true, y_pred = y_pred, num_classes = 2)
```

Expected result is `0.57142857`.

### consensus_score

Each bicluster set contains a row-indicator matrix and a column-indicator matrix. Find the assignment that maximizes the total Jaccard similarity of the selected Cartesian products. Divide by the size of the larger set. The supported similarity is jaccard.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>S</mi><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>max</mo><mi>M</mi></msub><msub><mo>&#x02211;</mo><mrow><mo stretchy="false">&#x00028;</mo><mi>i</mi><mo>&#x0002C;</mo><mi>j</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02208;</mo><mi>M</mi></mrow></msub><mfrac><mrow><mo>&#x0007C;</mo><msub><mi>A</mi><mi>i</mi></msub><mo>&#x02229;</mo><msub><mi>B</mi><mi>j</mi></msub><mo>&#x0007C;</mo></mrow><mrow><mo>&#x0007C;</mo><msub><mi>A</mi><mi>i</mi></msub><mo>&#x0222A;</mo><msub><mi>B</mi><mi>j</mi></msub><mo>&#x0007C;</mo></mrow></mfrac></mrow><mrow><mo>max</mo><mo stretchy="false">&#x00028;</mo><mo>&#x0007C;</mo><mi>A</mi><mo>&#x0007C;</mo><mo>&#x0002C;</mo><mo>&#x0007C;</mo><mi>B</mi><mo>&#x0007C;</mo><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`consensus_score(a, b, *, similarity='jaccard')`

```python
a = [[[True, False], [False, True]], [[True, False], [False, True]]]
b = [[[False, True], [True, True]], [[False, True], [True, False]]]
rustscore.consensus_score(a=a, b=b)
```

```r
a <- list(list(list(TRUE, FALSE), list(FALSE, TRUE)), list(list(TRUE, FALSE), list(FALSE, TRUE)))
b <- list(list(list(FALSE, TRUE), list(TRUE, TRUE)), list(list(FALSE, TRUE), list(TRUE, FALSE)))
rustscore::consensus_score(a = a, b = b)
```

Expected result is `0.75`.

### expected_mutual_information

Sum each mutual-information cell term over hypergeometric overlap counts using the contingency table's row and column marginals. The dense count table must sum to n_samples. The result is in nats.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi mathvariant="double-struck">E</mi><mo stretchy="false">[</mo><mi>I</mi><mo stretchy="false">]</mo><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0002C;</mo><mi>j</mi></mrow></munder><munder><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x02265;</mo><mn>1</mn></mrow></munder><mfrac><mrow><mi>k</mi></mrow><mrow><mi>N</mi></mrow></mfrac><mi>log</mi><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mi>N</mi><mi>k</mi></mrow><mrow><msub><mi>a</mi><mi>i</mi></msub><msub><mi>b</mi><mi>j</mi></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mfrac><mrow><mo minsize="2.047em" maxsize="2.047em">&#x00028;</mo><mfrac linethickness="0"><mrow><msub><mi>a</mi><mi>i</mi></msub></mrow><mrow><mi>k</mi></mrow></mfrac><mo minsize="2.047em" maxsize="2.047em">&#x00029;</mo><mo minsize="2.047em" maxsize="2.047em">&#x00028;</mo><mfrac linethickness="0"><mrow><mi>N</mi><mo>&#x02212;</mo><msub><mi>a</mi><mi>i</mi></msub></mrow><mrow><msub><mi>b</mi><mi>j</mi></msub><mo>&#x02212;</mo><mi>k</mi></mrow></mfrac><mo minsize="2.047em" maxsize="2.047em">&#x00029;</mo></mrow><mrow><mo minsize="2.047em" maxsize="2.047em">&#x00028;</mo><mfrac linethickness="0"><mrow><mi>N</mi></mrow><mrow><msub><mi>b</mi><mi>j</mi></msub></mrow></mfrac><mo minsize="2.047em" maxsize="2.047em">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`expected_mutual_information(contingency, n_samples)`

```python
contingency = [[2, 0], [0, 2]]
n_samples = 4
rustscore.expected_mutual_information(contingency=contingency, n_samples=n_samples)
```

```r
contingency <- matrix(c(2, 0, 0, 2), nrow = 2, byrow = TRUE)
n_samples <- 4
rustscore::expected_mutual_information(contingency = contingency, n_samples = n_samples)
```

Expected result is `0.23104906`.

### sklearn_normalized_mutual_info_score

Divide mutual information by a generalized mean of the two label entropies. The default is arithmetic. Choose min, geometric, arithmetic, or max. Two empty partitions score one. Labels can be integers or text.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>NMI</mo><mo stretchy="false">&#x00028;</mo><mi>Y</mi><mo>&#x0002C;</mo><mover><mrow><mi>Y</mi></mrow><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>I</mi><mo stretchy="false">&#x00028;</mo><mi>Y</mi><mi>;</mi><mover><mrow><mi>Y</mi></mrow><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>M</mi><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>Y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mi>H</mi><mo stretchy="false">&#x00028;</mo><mover><mrow><mi>Y</mi></mrow><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>M</mi><mrow><mrow><mi mathvariant="normal">d</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">t</mi></mrow></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>a</mi><mo>&#x0002C;</mo><mi>b</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>a</mi><mo>&#x0002B;</mo><mi>b</mi></mrow><mrow><mn>2</mn></mrow></mfrac></mrow></math></div>

`sklearn_normalized_mutual_info_score(labels_true, labels_pred, *, average_method='arithmetic')`

```python
labels_true = [0, 0, 0, 1, 1, 2]
labels_pred = [0, 0, 0, 0, 1, 1]
rustscore.sklearn_normalized_mutual_info_score(labels_true=labels_true, labels_pred=labels_pred)
```

```r
labels_true <- c(0, 0, 0, 1, 1, 2)
labels_pred <- c(0, 0, 0, 0, 1, 1)
rustscore::sklearn_normalized_mutual_info_score(labels_true = labels_true, labels_pred = labels_pred)
```

Expected result is `0.49209366`.

### sklearn_silhouette_samples

For each row, compare its mean within-cluster distance to the smallest mean distance to another cluster. Singletons score zero. Dense float64 inputs with euclidean/l2, sqeuclidean, manhattan/cityblock/l1, cosine, or precomputed distances. Set squared for euclidean or l2. Precomputed matrices can be asymmetric, with nonnegative values and diagonal entries within 100 machine epsilons of zero.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>s</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>b</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>a</mi><mi>i</mi></msub></mrow><mrow><mo>max</mo><mo stretchy="false">&#x00028;</mo><msub><mi>a</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>b</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>b</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mo>min</mo><mrow><mi>C</mi><mo>&#x02260;</mo><msub><mi>C</mi><mi>i</mi></msub></mrow></msub><mfrac><mrow><mn>1</mn></mrow><mrow><mo stretchy="false">&#x0007C;</mo><mi>C</mi><mo stretchy="false">&#x0007C;</mo></mrow></mfrac><munder><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x02208;</mo><mi>C</mi></mrow></munder><mi>d</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>x</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`sklearn_silhouette_samples(x, labels, *, metric='euclidean', squared=None)`

```python
x = [[0, 2, 4], [1, 1e-15, 4], [3, 1, 0]]
labels = [2, 2, 1]
rustscore.sklearn_silhouette_samples(x=x, labels=labels, metric='precomputed')
```

```r
x <- matrix(c(0, 2, 4, 1, 1e-15, 4, 3, 1, 0), nrow = 3, byrow = TRUE)
labels <- c(2, 2, 1)
rustscore::sklearn_silhouette_samples(x = x, labels = labels, metric = "precomputed")
```

Expected result is `[0.5, 0.75, 0]`.

### sklearn_silhouette_score

Average the silhouette coefficients across all rows. Dense float64 inputs with euclidean/l2, sqeuclidean, manhattan/cityblock/l1, cosine, or precomputed distances. Set squared for euclidean or l2. Precomputed matrices can be asymmetric, with nonnegative values and diagonal entries within 100 machine epsilons of zero.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>Silhouette</mo><mo>&#x0003D;</mo><mfrac><mn>1</mn><mi>n</mi></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><msub><mi>s</mi><mi>i</mi></msub><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>s</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>b</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>a</mi><mi>i</mi></msub></mrow><mrow><mo>max</mo><mo stretchy="false">&#x00028;</mo><msub><mi>a</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>b</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`sklearn_silhouette_score(x, labels, *, metric='euclidean', squared=None)`

```python
x = [[0], [2], [5]]
labels = [0, 0, 1]
rustscore.sklearn_silhouette_score(x=x, labels=labels)
```

```r
x <- matrix(c(0, 2, 5), nrow = 3, byrow = TRUE)
labels <- c(0, 0, 1)
rustscore::sklearn_silhouette_score(x = x, labels = labels)
```

Expected result is `0.31111111`.

### sklearn_davies_bouldin_score

Average each cluster's largest scatter-to-separation ratio using Euclidean distances. Pairs with coincident centroids contribute zero. If all cluster scatters or all centroid distances are within 10⁻⁸ of zero, return zero.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>DB</mo><mo>&#x0003D;</mo><mfrac><mn>1</mn><mi>K</mi></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>K</mi></mrow></munderover><msub><mo>max</mo><mrow><mstyle scriptlevel="1"><mtable><mtr><mtd><mi>j</mi><mo>&#x02260;</mo><mi>i</mi></mtd></mtr><mtr><mtd><msub><mi>&#x003BC;</mi><mi>j</mi></msub><mo>&#x02260;</mo><msub><mi>&#x003BC;</mi><mi>i</mi></msub></mtd></mtr></mtable></mstyle></mrow></msub><mfrac><mrow><msub><mi>S</mi><mi>i</mi></msub><mo>&#x0002B;</mo><msub><mi>S</mi><mi>j</mi></msub></mrow><mrow><mo>&#x02016;</mo><msub><mi>&#x003BC;</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>&#x003BC;</mi><mi>j</mi></msub><msub><mo>&#x02016;</mo><mn>2</mn></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>S</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mfrac><mn>1</mn><mrow><mo stretchy="false">&#x0007C;</mo><msub><mi>C</mi><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo></mrow></mfrac><munder><mo>&#x02211;</mo><mrow><mi>x</mi><mo>&#x02208;</mo><msub><mi>C</mi><mi>i</mi></msub></mrow></munder><mo>&#x02016;</mo><mi>x</mi><mo>&#x02212;</mo><msub><mi>&#x003BC;</mi><mi>i</mi></msub><msub><mo>&#x02016;</mo><mn>2</mn></msub></mrow></math></div>

`sklearn_davies_bouldin_score(x, labels)`

```python
x = [[-1], [1], [-2], [2], [4]]
labels = [0, 0, 1, 1, 2]
rustscore.sklearn_davies_bouldin_score(x=x, labels=labels)
```

```r
x <- matrix(c(-1, 1, -2, 2, 4), nrow = 5, byrow = TRUE)
labels <- c(0, 0, 1, 1, 2)
rustscore::sklearn_davies_bouldin_score(x = x, labels = labels)
```

Expected result is `0.41666667`.

### torchmetrics_adjusted_rand_score

Adjust pair agreements for chance. Empty input or matching partitions returns one.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>ARI</mo><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mo stretchy="false">&#x00028;</mo><mi>T</mi><mi>P</mi><mspace width="0.167em" /><mi>T</mi><mi>N</mi><mo>&#x02212;</mo><mi>F</mi><mi>P</mi><mspace width="0.167em" /><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mo stretchy="false">&#x00028;</mo><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`torchmetrics_adjusted_rand_score(y_true, y_pred)`

```python
y_true = [0, 0, 0, 1, 1, 1]
y_pred = [0, 0, 1, 1, 1, 1]
rustscore.torchmetrics_adjusted_rand_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 0, 1, 1, 1)
y_pred <- c(0, 0, 1, 1, 1, 1)
rustscore::torchmetrics_adjusted_rand_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.32432432`.

### torchmetrics_rand_score

Compute the fraction of pairs assigned consistently. Empty inputs and single observations return one.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>RI</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>T</mi><mi>N</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>T</mi><mi>N</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`torchmetrics_rand_score(y_true, y_pred)`

```python
y_true = [0, 0, 0, 1, 1, 1]
y_pred = [0, 0, 1, 1, 1, 1]
rustscore.torchmetrics_rand_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 0, 1, 1, 1)
y_pred <- c(0, 0, 1, 1, 1, 1)
rustscore::torchmetrics_rand_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.66666667`.

### torchmetrics_fowlkes_mallows_index

Return the geometric mean of recall and precision over same-cluster pairs. Return zero if no pair joins both partitions.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>FM</mo><mo>&#x0003D;</mo><msqrt><mrow><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi></mrow></mfrac><mfrac><mrow><mi>T</mi><mi>P</mi></mrow><mrow><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></msqrt></mrow></math></div>

`torchmetrics_fowlkes_mallows_index(y_true, y_pred)`

```python
y_true = [0, 0, 0, 1, 1, 1]
y_pred = [0, 0, 1, 1, 1, 1]
rustscore.torchmetrics_fowlkes_mallows_index(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 0, 1, 1, 1)
y_pred <- c(0, 0, 1, 1, 1, 1)
rustscore::torchmetrics_fowlkes_mallows_index(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.6172134`.

### torchmetrics_mutual_info_score

Report shared information in nats. Constant or empty partitions have zero mutual information.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>I</mi><mo stretchy="false">&#x00028;</mo><mi>Y</mi><mi>;</mi><mover accent="true"><mi>Y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0002C;</mo><mi>j</mi></mrow></munder><msub><mi>p</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mi>log</mi><mfrac><mrow><msub><mi>p</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mrow><mrow><msub><mi>p</mi><mi>i</mi></msub><msub><mi>p</mi><mi>j</mi></msub></mrow></mfrac></mrow></math></div>

`torchmetrics_mutual_info_score(y_true, y_pred)`

```python
y_true = [0, 0, 0, 1, 1, 1]
y_pred = [0, 0, 1, 1, 1, 1]
rustscore.torchmetrics_mutual_info_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 0, 1, 1, 1)
y_pred <- c(0, 0, 1, 1, 1, 1)
rustscore::torchmetrics_mutual_info_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.31825708`.

### torchmetrics_adjusted_mutual_info_score

Subtract the expectation under fixed marginals. The denominator uses a sign-preserving float64 epsilon floor. TorchMetrics' float32 accumulation can differ for highly degenerate partitions.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>AMI</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>I</mi><mo>&#x02212;</mo><mi>E</mi><mo stretchy="false">[</mo><mi>I</mi><mo stretchy="false">]</mo></mrow><mrow><mi>M</mi><mo stretchy="false">&#x00028;</mo><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>Y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mi>H</mi><mo stretchy="false">&#x00028;</mo><mover accent="true"><mi>Y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>E</mi><mo stretchy="false">[</mo><mi>I</mi><mo stretchy="false">]</mo></mrow></mfrac></mrow></math></div>

`torchmetrics_adjusted_mutual_info_score(y_true, y_pred, *, average_method='arithmetic')`

```python
y_true = [0, 0, 0, 1, 1, 1]
y_pred = [0, 0, 1, 1, 1, 1]
rustscore.torchmetrics_adjusted_mutual_info_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 0, 1, 1, 1)
y_pred <- c(0, 0, 1, 1, 1, 1)
rustscore::torchmetrics_adjusted_mutual_info_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.35524532`.

### torchmetrics_normalized_mutual_info_score

Choose arithmetic, geometric, min, or max for the entropy average. Return zero when both partitions have zero entropy.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>NMI</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>I</mi><mo stretchy="false">&#x00028;</mo><mi>Y</mi><mi>;</mi><mover accent="true"><mi>Y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>M</mi><mo stretchy="false">&#x00028;</mo><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>Y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mi>H</mi><mo stretchy="false">&#x00028;</mo><mover accent="true"><mi>Y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`torchmetrics_normalized_mutual_info_score(y_true, y_pred, *, average_method='arithmetic')`

```python
y_true = [0, 0, 0, 1, 1, 1]
y_pred = [0, 0, 1, 1, 1, 1]
rustscore.torchmetrics_normalized_mutual_info_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 0, 1, 1, 1)
y_pred <- c(0, 0, 1, 1, 1, 1)
rustscore::torchmetrics_normalized_mutual_info_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.47870397`.

### torchmetrics_homogeneity_score

Divide mutual information by reference entropy. An empty reference returns zero. A nonempty constant reference returns one.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>h</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>I</mi><mo stretchy="false">&#x00028;</mo><mi>Y</mi><mi>;</mi><mover accent="true"><mi>Y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>Y</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`torchmetrics_homogeneity_score(y_true, y_pred)`

```python
y_true = [0, 0, 0, 1, 1, 1]
y_pred = [0, 0, 1, 1, 1, 1]
rustscore.torchmetrics_homogeneity_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 0, 1, 1, 1)
y_pred <- c(0, 0, 1, 1, 1, 1)
rustscore::torchmetrics_homogeneity_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.45914792`.

### torchmetrics_completeness_score

Divide mutual information by predicted entropy. Empty inputs and zero predicted entropy return one.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>c</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>I</mi><mo stretchy="false">&#x00028;</mo><mi>Y</mi><mi>;</mi><mover accent="true"><mi>Y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>H</mi><mo stretchy="false">&#x00028;</mo><mover accent="true"><mi>Y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`torchmetrics_completeness_score(y_true, y_pred)`

```python
y_true = [0, 0, 0, 1, 1, 1]
y_pred = [0, 0, 1, 1, 1, 1]
rustscore.torchmetrics_completeness_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 0, 1, 1, 1)
y_pred <- c(0, 0, 1, 1, 1, 1)
rustscore::torchmetrics_completeness_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.5`.

### torchmetrics_v_measure_score

Combine homogeneity and completeness with beta. When both components are exactly zero, return one. Empty inputs return zero.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>V</mi><mi>&#x003B2;</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><mi>&#x003B2;</mi><mo stretchy="false">&#x00029;</mo><mi>h</mi><mi>c</mi></mrow><mrow><mi>&#x003B2;</mi><mi>h</mi><mo>&#x0002B;</mo><mi>c</mi></mrow></mfrac></mrow></math></div>

`torchmetrics_v_measure_score(y_true, y_pred, *, beta=1.0)`

```python
y_true = [0, 0, 0, 1, 1, 1]
y_pred = [0, 0, 1, 1, 1, 1]
rustscore.torchmetrics_v_measure_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 0, 0, 1, 1, 1)
y_pred <- c(0, 0, 1, 1, 1, 1)
rustscore::torchmetrics_v_measure_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.47870397`.

### torchmetrics_calinski_harabasz_score

Compare dispersion between and within clusters. Supply one feature vector per row and a cluster label per row.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>CH</mo><mo>&#x0003D;</mo><mfrac><mrow><mo>tr</mo><mo stretchy="false">&#x00028;</mo><msub><mi>B</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002F;</mo><mo stretchy="false">&#x00028;</mo><mi>k</mi><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow><mrow><mo>tr</mo><mo stretchy="false">&#x00028;</mo><msub><mi>W</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002F;</mo><mo stretchy="false">&#x00028;</mo><mi>n</mi><mo>&#x02212;</mo><mi>k</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`torchmetrics_calinski_harabasz_score(features, labels)`

```python
features = [[0], [1], [8], [9]]
labels = [0, 0, 1, 1]
rustscore.torchmetrics_calinski_harabasz_score(features=features, labels=labels)
```

```r
features <- matrix(c(0, 1, 8, 9), nrow = 4, byrow = TRUE)
labels <- c(0, 0, 1, 1)
rustscore::torchmetrics_calinski_harabasz_score(features = features, labels = labels)
```

Expected result is `128`.

### torchmetrics_davies_bouldin_score

Average each cluster's largest ratio of common scatter to Euclidean centroid distance. Coincident centroids are excluded and values all within 1e-8 of zero return zero.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>DB</mo><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>k</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mo>max</mo><mrow><mi>j</mi><mo>&#x02260;</mo><mi>i</mi></mrow></msub><mfrac><mrow><msub><mi>s</mi><mi>i</mi></msub><mo>&#x0002B;</mo><msub><mi>s</mi><mi>j</mi></msub></mrow><mrow><mi>d</mi><mo stretchy="false">&#x00028;</mo><msub><mi>c</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>c</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`torchmetrics_davies_bouldin_score(features, labels)`

```python
features = [[0], [1], [8], [9]]
labels = [0, 0, 1, 1]
rustscore.torchmetrics_davies_bouldin_score(features=features, labels=labels)
```

```r
features <- matrix(c(0, 1, 8, 9), nrow = 4, byrow = TRUE)
labels <- c(0, 0, 1, 1)
rustscore::torchmetrics_davies_bouldin_score(features = features, labels = labels)
```

Expected result is `0.125`.

## Segmentation

### dice_score

(2TP + smooth) / (2TP + FP + FN + smooth).

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">D</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">e</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mi>&#x003B5;</mi></mrow><mrow><mn>2</mn><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow><mo>&#x0002B;</mo><mi>&#x003B5;</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>&#x003B5;</mi><mo>&#x0003D;</mo><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>6</mn></mrow></msup><mtext>&#x000A0;</mtext><mtext>by&#x000A0;default</mtext></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">I</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mi>&#x003B5;</mi></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow><mo>&#x0002B;</mo><mi>&#x003B5;</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>&#x003B5;</mi><mo>&#x0003D;</mo><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>6</mn></mrow></msup><mtext>&#x000A0;</mtext><mtext>by&#x000A0;default</mtext></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>Sensitivity</mo><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mi>&#x003B5;</mi></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow><mo>&#x0002B;</mo><mi>&#x003B5;</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>&#x003B5;</mi><mo>&#x0003D;</mo><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>6</mn></mrow></msup><mtext>&#x000A0;</mtext><mtext>by&#x000A0;default</mtext></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>Specificity</mo><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">N</mi></mrow><mo>&#x0002B;</mo><mi>&#x003B5;</mi></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">N</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mi>&#x003B5;</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>&#x003B5;</mi><mo>&#x0003D;</mo><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>6</mn></mrow></msup><mtext>&#x000A0;</mtext><mtext>by&#x000A0;default</mtext></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>Precision</mo><mo>&#x0003D;</mo><mfrac><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mi>&#x003B5;</mi></mrow><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0002B;</mo><mi>&#x003B5;</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>&#x003B5;</mi><mo>&#x0003D;</mo><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>6</mn></mrow></msup><mtext>&#x000A0;</mtext><mtext>by&#x000A0;default</mtext></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mtable><mtr><mtd columnalign="right"><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>A</mi><mo>&#x0002C;</mo><mi>B</mi><mo stretchy="false">&#x00029;</mo></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><mo>max</mo><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x0007B;</mo><msub><mo>max</mo><mrow><mi>a</mi><mo>&#x02208;</mo><mi>A</mi></mrow></msub><msub><mi>d</mi><mi>s</mi></msub><mo stretchy="false">&#x00028;</mo><mi>a</mi><mo>&#x0002C;</mo><mi>B</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mtext>&#x000A0;</mtext><msub><mo>max</mo><mrow><mi>b</mi><mo>&#x02208;</mo><mi>B</mi></mrow></msub><msub><mi>d</mi><mi>s</mi></msub><mo stretchy="false">&#x00028;</mo><mi>b</mi><mo>&#x0002C;</mo><mi>A</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">&#x0007D;</mo></mrow><mo>&#x0002C;</mo></mtd></mtr><mtr><mtd columnalign="right"><msub><mi>d</mi><mi>s</mi></msub><mo stretchy="false">&#x00028;</mo><mi>a</mi><mo>&#x0002C;</mo><mi>B</mi><mo stretchy="false">&#x00029;</mo></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><msub><mo>min</mo><mrow><mi>b</mi><mo>&#x02208;</mo><mi>B</mi></mrow></msub><mo>&#x02016;</mo><mi>s</mi><mo>&#x02299;</mo><mo stretchy="false">&#x00028;</mo><mi>a</mi><mo>&#x02212;</mo><mi>b</mi><mo stretchy="false">&#x00029;</mo><msub><mo>&#x02016;</mo><mn>2</mn></msub><mo>&#x0002C;</mo><mspace width="1em" /><mi>s</mi><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002C;</mo><mi>&#x02026;</mi><mo>&#x0002C;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo><mtext>&#x000A0;</mtext><mtext>by&#x000A0;default</mtext><mo>&#x0002E;</mo></mtd></mtr></mtable></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mtable><mtr><mtd columnalign="right"><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">D</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>A</mi><mo>&#x0002C;</mo><mi>B</mi><mo stretchy="false">&#x00029;</mo></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mrow><mi>a</mi><mo>&#x02208;</mo><mo>&#x02202;</mo><mi>A</mi></mrow></msub><msub><mi>d</mi><mi>s</mi></msub><mo stretchy="false">&#x00028;</mo><mi>a</mi><mo>&#x0002C;</mo><mo>&#x02202;</mo><mi>B</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msub><mo>&#x02211;</mo><mrow><mi>b</mi><mo>&#x02208;</mo><mo>&#x02202;</mo><mi>B</mi></mrow></msub><msub><mi>d</mi><mi>s</mi></msub><mo stretchy="false">&#x00028;</mo><mi>b</mi><mo>&#x0002C;</mo><mo>&#x02202;</mo><mi>A</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mo stretchy="false">&#x0007C;</mo><mo>&#x02202;</mo><mi>A</mi><mo stretchy="false">&#x0007C;</mo><mo>&#x0002B;</mo><mo stretchy="false">&#x0007C;</mo><mo>&#x02202;</mo><mi>B</mi><mo stretchy="false">&#x0007C;</mo></mrow></mfrac><mo>&#x0002C;</mo></mtd></mtr><mtr><mtd columnalign="right"><msub><mi>d</mi><mi>s</mi></msub><mo stretchy="false">&#x00028;</mo><mi>a</mi><mo>&#x0002C;</mo><mi>S</mi><mo stretchy="false">&#x00029;</mo></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><msub><mo>min</mo><mrow><mi>b</mi><mo>&#x02208;</mo><mi>S</mi></mrow></msub><mo>&#x02016;</mo><mi>s</mi><mo>&#x02299;</mo><mo stretchy="false">&#x00028;</mo><mi>a</mi><mo>&#x02212;</mo><mi>b</mi><mo stretchy="false">&#x00029;</mo><msub><mo>&#x02016;</mo><mn>2</mn></msub><mo>&#x0002C;</mo><mspace width="1em" /><mi>s</mi><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002C;</mo><mi>&#x02026;</mi><mo>&#x0002C;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo><mtext>&#x000A0;</mtext><mtext>by&#x000A0;default</mtext><mo>&#x0002E;</mo></mtd></mtr></mtable></mrow></math></div>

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

### mean_iou

Averages the overlap-to-union ratios of classes present in a 2D or 3D index-mask pair. Per-class output is in class order with -1 for absent classes. The scalar is -1 when every class is absent. Background has label zero. The optional ignore index drops pixels by reference label. Batched one-hot inputs and dataset aggregation are tracked separately upstream.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mo stretchy="false">&#x0007C;</mo><mi>S</mi><mo stretchy="false">&#x0007C;</mo></mrow></mfrac><munder><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x02208;</mo><mi>S</mi></mrow></munder><mfrac><mrow><msub><mi>I</mi><mi>c</mi></msub></mrow><mrow><msub><mi>T</mi><mi>c</mi></msub><mo>&#x0002B;</mo><msub><mi>P</mi><mi>c</mi></msub><mo>&#x02212;</mo><msub><mi>I</mi><mi>c</mi></msub></mrow></mfrac></mrow></math></div>

`mean_iou(y_true, y_pred, *, n_classes, include_background=True, per_class=False, ignore_index=None)`

```python
y_true = [[0, 1], [1, 1]]
y_pred = [[0, 1], [0, 1]]
rustscore.mean_iou(y_true=y_true, y_pred=y_pred, n_classes=2)
```

```r
y_true <- matrix(c(0, 1, 1, 1), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(0, 1, 0, 1), nrow = 2, byrow = TRUE)
rustscore::mean_iou(y_true = y_true, y_pred = y_pred, n_classes = 2)
```

Expected result is `0.58333333`.

### generalized_dice_score

Weights the intersection and total support of each class in a 2D or 3D index-mask pair. Linear weighting uses one, simple uses inverse reference support, and square uses inverse squared reference support. For inverse weighting, classes with no reference support receive zero weight. The score is zero when the weighted denominator is zero.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">G</mi><mi mathvariant="normal">D</mi><mi mathvariant="normal">S</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>c</mi></msub><mn>2</mn><msub><mi>w</mi><mi>c</mi></msub><msub><mi>I</mi><mi>c</mi></msub></mrow><mrow><msub><mo>&#x02211;</mo><mi>c</mi></msub><msub><mi>w</mi><mi>c</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>T</mi><mi>c</mi></msub><mo>&#x0002B;</mo><msub><mi>P</mi><mi>c</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>w</mi><mi>c</mi></msub><mo>&#x0003D;</mo><msubsup><mi>T</mi><mi>c</mi><mrow><mo>&#x02212;</mo><mi>p</mi></mrow></msubsup></mrow></math></div>

`generalized_dice_score(y_true, y_pred, *, n_classes, include_background=True, weight_type='square', ignore_index=None)`

```python
y_true = [[0, 1], [1, 1]]
y_pred = [[0, 1], [0, 1]]
rustscore.generalized_dice_score(y_true=y_true, y_pred=y_pred, n_classes=2)
```

```r
y_true <- matrix(c(0, 1, 1, 1), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(0, 1, 0, 1), nrow = 2, byrow = TRUE)
rustscore::generalized_dice_score(y_true = y_true, y_pred = y_pred, n_classes = 2)
```

Expected result is `0.6875`.

### torchmetrics_dice_score

Use a batch axis followed by spatial axes for index masks. Channel masks place a binary class axis immediately after the batch. Input format mixed accepts one of each. Background is class zero and can be excluded. Micro pools counts; macro averages defined classes; weighted uses their reference supports. Select global to pool samples before reduction. Undefined Dice is NaN. Output keeps the sample axis, including a single result for global aggregation.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>D</mi><mi>c</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><msub><mi>I</mi><mi>c</mi></msub></mrow><mrow><msub><mi>T</mi><mi>c</mi></msub><mo>&#x0002B;</mo><msub><mi>P</mi><mi>c</mi></msub></mrow></mfrac></mrow></math></div>

`torchmetrics_dice_score(reference_masks, predicted_masks, *, num_classes, include_background=True, average='macro', input_format='one-hot', aggregation_level='samplewise')`

```python
reference_masks = [[[0, 1, 1]]]
predicted_masks = [[[0, 0, 1]]]
rustscore.torchmetrics_dice_score(reference_masks=reference_masks, predicted_masks=predicted_masks, num_classes=2, input_format='index')
```

```r
reference_masks <- list(list(list(0, 1, 1)))
predicted_masks <- list(list(list(0, 0, 1)))
rustscore::torchmetrics_dice_score(reference_masks = reference_masks, predicted_masks = predicted_masks, num_classes = 2, input_format = "index")
```

Expected result is `[0.66666667]`.

### torchmetrics_generalized_dice_score

Give index masks or tensors with a binary class axis immediately after the batch. Linear weights are one, simple weights are the inverse reference volume, and square weights are the inverse square. For missing reference classes the pinned TorchMetrics replacement is based on the batch's maximum finite weights. Undefined weighted quotients return zero. Set per_class to keep the class axis.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>G</mi><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>c</mi></msub><mn>2</mn><msub><mi>w</mi><mi>c</mi></msub><msub><mi>I</mi><mi>c</mi></msub></mrow><mrow><msub><mo>&#x02211;</mo><mi>c</mi></msub><msub><mi>w</mi><mi>c</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>T</mi><mi>c</mi></msub><mo>&#x0002B;</mo><msub><mi>P</mi><mi>c</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`torchmetrics_generalized_dice_score(reference_masks, predicted_masks, *, num_classes, include_background=True, per_class=False, weight_type='square', input_format='one-hot')`

```python
reference_masks = [[[0, 1, 1]]]
predicted_masks = [[[0, 0, 1]]]
rustscore.torchmetrics_generalized_dice_score(reference_masks=reference_masks, predicted_masks=predicted_masks, num_classes=2, input_format='index')
```

```r
reference_masks <- list(list(list(0, 1, 1)))
predicted_masks <- list(list(list(0, 0, 1)))
rustscore::torchmetrics_generalized_dice_score(reference_masks = reference_masks, predicted_masks = predicted_masks, num_classes = 2, input_format = "index")
```

Expected result is `[0.66666667]`.

### torchmetrics_mean_iou

Divide each class intersection by its union and average present classes per sample. With per_class enabled, absent classes return −1. A sample with no selected class union has a NaN mean. Index masks require num_classes. For index mode a vector or matrix is treated as a single mask. Supply a batch and a class channel axis for one-hot mode.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mo stretchy="false">&#x0007C;</mo><mi>S</mi><mo stretchy="false">&#x0007C;</mo></mrow></mfrac><munder><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x02208;</mo><mi>S</mi></mrow></munder><mfrac><mrow><msub><mi>I</mi><mi>c</mi></msub></mrow><mrow><msub><mi>T</mi><mi>c</mi></msub><mo>&#x0002B;</mo><msub><mi>P</mi><mi>c</mi></msub><mo>&#x02212;</mo><msub><mi>I</mi><mi>c</mi></msub></mrow></mfrac></mrow></math></div>

`torchmetrics_mean_iou(reference_masks, predicted_masks, *, num_classes=None, include_background=True, per_class=False, input_format='one-hot')`

```python
reference_masks = [[0, 1, 1]]
predicted_masks = [[0, 0, 1]]
rustscore.torchmetrics_mean_iou(reference_masks=reference_masks, predicted_masks=predicted_masks, num_classes=2, input_format='index')
```

```r
reference_masks <- matrix(c(0, 1, 1), nrow = 1, byrow = TRUE)
predicted_masks <- matrix(c(0, 0, 1), nrow = 1, byrow = TRUE)
rustscore::torchmetrics_mean_iou(reference_masks = reference_masks, predicted_masks = predicted_masks, num_classes = 2, input_format = "index")
```

Expected result is `[0.5]`.

### torchmetrics_hausdorff_distance

For each sample and class, compare foreground pixels or voxels with an exposed face. Use Euclidean, chessboard or taxicab distance with optional positive spacing per spatial axis. Directed scores go from prediction to reference. The symmetric score is the larger of the two directions. One empty surface yields infinity and two empty surfaces yield NaN. Index inputs have shape N×H×W or N×D×H×W. Channel inputs place the class axis immediately after N. Integer and Boolean channels are binary masks, while floating-point channels use argmax with ties resolved by the first channel. Mixed format pairs one of each encoding. Output is N by selected classes. Excluding background skips class zero when there is more than one class. Frozen TorchMetrics 1.9.0 parity is verified on square planar masks; RustScore also handles rectangular masks, volumes and entirely absent classes.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>h</mi><mo stretchy="false">&#x00028;</mo><mi>P</mi><mo>&#x0002C;</mo><mi>T</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msub><mo>max</mo><mrow><mi>p</mi><mo>&#x02208;</mo><mo>&#x02202;</mo><mi>P</mi></mrow></msub><msub><mo>min</mo><mrow><mi>t</mi><mo>&#x02208;</mo><mo>&#x02202;</mo><mi>T</mi></mrow></msub><msub><mrow><mo stretchy="true" fence="true" form="prefix">&#x02016;</mo><mi>s</mi><mo>&#x02299;</mo><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo>&#x02212;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">&#x02016;</mo></mrow><mi>q</mi></msub><mo>&#x0002C;</mo><mspace width="2em" /><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>P</mi><mo>&#x0002C;</mo><mi>T</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo>max</mo><mo stretchy="false">&#x0007B;</mo><mi>h</mi><mo stretchy="false">&#x00028;</mo><mi>P</mi><mo>&#x0002C;</mo><mi>T</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mi>h</mi><mo stretchy="false">&#x00028;</mo><mi>T</mi><mo>&#x0002C;</mo><mi>P</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007D;</mo><mo>&#x0002C;</mo><mspace width="2em" /><mi>q</mi><mo>&#x02208;</mo><mo stretchy="false">&#x0007B;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>2</mn><mo>&#x0002C;</mo><mo>&#x0221E;</mo><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`torchmetrics_hausdorff_distance(reference_masks, predicted_masks, *, num_classes, include_background=False, distance_metric='euclidean', spacing=None, directed=False, input_format='one-hot')`

```python
reference_masks = [[[1, 0], [0, 0]], [[0, 1], [0, 0]]]
predicted_masks = [[[0, 0], [0, 1]], [[1, 0], [0, 0]]]
spacing = [2, 1]
rustscore.torchmetrics_hausdorff_distance(reference_masks=reference_masks, predicted_masks=predicted_masks, num_classes=2, input_format='index', distance_metric='taxicab', spacing=spacing)
```

```r
reference_masks <- list(list(list(1, 0), list(0, 0)), list(list(0, 1), list(0, 0)))
predicted_masks <- list(list(list(0, 0), list(0, 1)), list(list(1, 0), list(0, 0)))
spacing <- c(2, 1)
rustscore::torchmetrics_hausdorff_distance(reference_masks = reference_masks, predicted_masks = predicted_masks, num_classes = 2, input_format = "index", distance_metric = "taxicab", spacing = spacing)
```

Expected result is `[[3], [1]]`.

## Image comparison

### psnr

10 × log10(data_range² / MSE).

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mtable><mtr><mtd columnalign="right"><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><mn>10</mn><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><msup><mi>L</mi><mn>2</mn></msup></mrow><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo>&#x0002C;</mo><mspace width="1em" /><mi>L</mi><mo>&#x0003D;</mo><mn>1</mn><mtext>&#x000A0;</mtext><mtext>by&#x000A0;default</mtext><mo>&#x0002C;</mo></mtd></mtr><mtr><mtd columnalign="right"><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>i</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup><mo>&#x0002E;</mo></mtd></mtr></mtable></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mtable><mtr><mtd columnalign="right"><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">M</mi></mrow></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><msub><mo>mean</mo><mrow><mi>p</mi></mrow></msub><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mn>2</mn><msub><mi>&#x003BC;</mi><mi>x</mi></msub><msub><mi>&#x003BC;</mi><mi>y</mi></msub><mo>&#x0002B;</mo><msub><mi>C</mi><mn>1</mn></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><msub><mi>&#x003C3;</mi><mrow><mi>x</mi><mi>y</mi></mrow></msub><mo>&#x0002B;</mo><msub><mi>C</mi><mn>2</mn></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><mo stretchy="false">&#x00028;</mo><msubsup><mi>&#x003BC;</mi><mi>x</mi><mn>2</mn></msubsup><mo>&#x0002B;</mo><msubsup><mi>&#x003BC;</mi><mi>y</mi><mn>2</mn></msubsup><mo>&#x0002B;</mo><msub><mi>C</mi><mn>1</mn></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msubsup><mi>&#x003C3;</mi><mi>x</mi><mn>2</mn></msubsup><mo>&#x0002B;</mo><msubsup><mi>&#x003C3;</mi><mi>y</mi><mn>2</mn></msubsup><mo>&#x0002B;</mo><msub><mi>C</mi><mn>2</mn></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">]</mo></mrow><mo>&#x0002C;</mo></mtd></mtr><mtr><mtd columnalign="right"><msub><mi>C</mi><mn>1</mn></msub></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>0.01</mn><mi>L</mi><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>C</mi><mn>2</mn></msub><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>0.03</mn><mi>L</mi><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup><mo>&#x0002C;</mo><mspace width="1em" /><mo stretchy="false">&#x00028;</mo><mi>L</mi><mo>&#x0002C;</mo><mi>w</mi><mo>&#x0002C;</mo><msub><mi>&#x003C3;</mi><mi>G</mi></msub><msub><mo stretchy="false">&#x00029;</mo><mrow><mrow><mi mathvariant="normal">d</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">t</mi></mrow></mrow></msub><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>255</mn><mo>&#x0002C;</mo><mn>11</mn><mo>&#x0002C;</mo><mn>1.5</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0002E;</mo></mtd></mtr></mtable></mrow></math></div>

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

### error_relative_global_dimensionless_synthesis

Scale each band's RMSE by its reference mean, take the quadratic mean over bands, and multiply by 100 divided by the resolution ratio.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">R</mi><mi mathvariant="normal">G</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">S</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>100</mn></mrow><mrow><mi>r</mi></mrow></mfrac><msqrt><mrow><mfrac><mn>1</mn><mi>C</mi></mfrac><msubsup><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>C</mi></mrow></msubsup><msup><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mi>c</mi></msub></mrow><mrow><msub><mover><mi>y</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>c</mi></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mn>2</mn></msup></mrow></msqrt></mrow></math></div>

`error_relative_global_dimensionless_synthesis(y_true, y_pred, *, ratio=4, reduction='elementwise_mean')`

Aliases include `ergas`.

```python
y_true = [[[2, 2]], [[4, 4]]]
y_pred = [[[3, 3]], [[6, 6]]]
rustscore.error_relative_global_dimensionless_synthesis(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- list(list(list(2, 2)), list(list(4, 4)))
y_pred <- list(list(list(3, 3)), list(list(6, 6)))
rustscore::error_relative_global_dimensionless_synthesis(y_true = y_true, y_pred = y_pred)
```

Expected result is `12.5`.

### spectral_angle_mapper

Compute the angle of the reference and estimated channel vectors at every pixel. A zero vector yields NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">M</mi></mrow><mo>&#x0003D;</mo><msub><mo>mean</mo><mi>p</mi></msub><mi>arccos</mi><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><msub><mo>clip</mo><mrow><mo stretchy="false">[</mo><mo>&#x02212;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>1</mn><mo stretchy="false">]</mo></mrow></msub><mfrac><mrow><mi>&#x027E8;</mi><msub><mi>y</mi><mi>p</mi></msub><mo>&#x0002C;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>p</mi></msub><mi>&#x027E9;</mi></mrow><mrow><mo>&#x02016;</mo><msub><mi>y</mi><mi>p</mi></msub><msub><mo>&#x02016;</mo><mn>2</mn></msub><mo>&#x02016;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>p</mi></msub><msub><mo>&#x02016;</mo><mn>2</mn></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`spectral_angle_mapper(y_true, y_pred, *, reduction='elementwise_mean')`

Aliases include `sam`.

```python
y_true = [[[1, 0]], [[0, 1]]]
y_pred = [[[0, 1]], [[1, 0]]]
rustscore.spectral_angle_mapper(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- list(list(list(1, 0)), list(list(0, 1)))
y_pred <- list(list(list(0, 1)), list(list(1, 0)))
rustscore::spectral_angle_mapper(y_true = y_true, y_pred = y_pred)
```

Expected result is `1.5707963`.

### universal_image_quality_index

Multiply Gaussian local luminance, contrast, and correlation terms and average after cropping the padded border.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">U</mi><mi mathvariant="normal">Q</mi><mi mathvariant="normal">I</mi></mrow><mo>&#x0003D;</mo><msub><mo>mean</mo><mrow><mi>p</mi><mo>&#x0002C;</mo><mi>c</mi></mrow></msub><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mfrac><mrow><mn>4</mn><msub><mi>&#x003BC;</mi><mi>y</mi></msub><msub><mi>&#x003BC;</mi><mrow><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover></mrow></msub><msub><mi>&#x003C3;</mi><mrow><mi>y</mi><mo>&#x0002C;</mo><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover></mrow></msub></mrow><mrow><mo stretchy="false">&#x00028;</mo><msubsup><mi>&#x003BC;</mi><mi>y</mi><mn>2</mn></msubsup><mo>&#x0002B;</mo><msubsup><mi>&#x003BC;</mi><mrow><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover></mrow><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msubsup><mi>&#x003C3;</mi><mi>y</mi><mn>2</mn></msubsup><mo>&#x0002B;</mo><msubsup><mi>&#x003C3;</mi><mrow><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover></mrow><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msub><mi>&#x003B5;</mi><mrow><mn>64</mn></mrow></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">]</mo></mrow></mrow></math></div>

`universal_image_quality_index(y_true, y_pred, *, kernel_size=[11, 11], sigma=[1.5, 1.5], reduction='elementwise_mean')`

Aliases include `uqi`.

```python
y_true = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
y_pred = [[2, 4, 6], [8, 10, 12], [14, 16, 18]]
kernel_size = [3, 3]
rustscore.universal_image_quality_index(y_true=y_true, y_pred=y_pred, kernel_size=kernel_size)
```

```r
y_true <- matrix(c(1, 2, 3, 4, 5, 6, 7, 8, 9), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(2, 4, 6, 8, 10, 12, 14, 16, 18), nrow = 3, byrow = TRUE)
kernel_size <- c(3, 3)
rustscore::universal_image_quality_index(y_true = y_true, y_pred = y_pred, kernel_size = kernel_size)
```

Expected result is `0.64`.

### total_variation

Sum absolute horizontal and vertical differences over pixels and channels. The default sums over the image batch.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">V</mi></mrow><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mrow><mi>n</mi><mo>&#x0002C;</mo><mi>c</mi><mo>&#x0002C;</mo><mi>p</mi></mrow></munder><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">(</mo><mo stretchy="false">&#x0007C;</mo><msub><mi>&#x00394;</mi><mi>x</mi></msub><msub><mi>I</mi><mrow><mi>n</mi><mo>&#x0002C;</mo><mi>c</mi><mo>&#x0002C;</mo><mi>p</mi></mrow></msub><mo stretchy="false">&#x0007C;</mo><mo>&#x0002B;</mo><mo stretchy="false">&#x0007C;</mo><msub><mi>&#x00394;</mi><mi>y</mi></msub><msub><mi>I</mi><mrow><mi>n</mi><mo>&#x0002C;</mo><mi>c</mi><mo>&#x0002C;</mo><mi>p</mi></mrow></msub><mo stretchy="false">&#x0007C;</mo><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">)</mo></mrow></math></div>

`total_variation(image, *, reduction='sum')`

Aliases include `tv`.

```python
image = [[1, 3], [2, 8]]
rustscore.total_variation(image=image)
```

```r
image <- matrix(c(1, 3, 2, 8), nrow = 2, byrow = TRUE)
rustscore::total_variation(image = image)
```

Expected result is `14`.

### image_gradients

Compute differences towards the next row and column, with zeros on the final row and column. The two output arrays preserve the input shape.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>&#x00394;</mi><mi>y</mi></msub><msub><mi>I</mi><mrow><mi>h</mi><mo>&#x0002C;</mo><mi>w</mi></mrow></msub><mo>&#x0003D;</mo><msub><mi>I</mi><mrow><mi>h</mi><mo>&#x0002B;</mo><mn>1</mn><mo>&#x0002C;</mo><mi>w</mi></mrow></msub><mo>&#x02212;</mo><msub><mi>I</mi><mrow><mi>h</mi><mo>&#x0002C;</mo><mi>w</mi></mrow></msub><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>&#x00394;</mi><mi>x</mi></msub><msub><mi>I</mi><mrow><mi>h</mi><mo>&#x0002C;</mo><mi>w</mi></mrow></msub><mo>&#x0003D;</mo><msub><mi>I</mi><mrow><mi>h</mi><mo>&#x0002C;</mo><mi>w</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x02212;</mo><msub><mi>I</mi><mrow><mi>h</mi><mo>&#x0002C;</mo><mi>w</mi></mrow></msub></mrow></math></div>

`image_gradients(image)`

```python
image = [[1, 3], [2, 8]]
rustscore.image_gradients(image=image)
```

```r
image <- matrix(c(1, 3, 2, 8), nrow = 2, byrow = TRUE)
rustscore::image_gradients(image = image)
```

Expected result is `[[[1, 5], [0, 0]], [[2, 0], [6, 0]]]`.

### peak_signal_noise_ratio_with_blocked_effect

Add the excess mean squared block-boundary difference to the ordinary mean squared error after weighting by the relative block size. A two-value data range clamps both inputs.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi><mspace width="negativethinmathspace" /><mo>&#x02212;</mo><mspace width="negativethinmathspace" /><mi mathvariant="normal">B</mi></mrow><mi>&</mi><mo>&#x0003D;</mo><mn>10</mn><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mfrac><mrow><msup><mi>L</mi><mn>2</mn></msup></mrow><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">F</mi></mrow></mrow></mfrac><mo>&#x0002C;</mo><mspace linebreak="newline" /><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">F</mi></mrow><mi>&</mi><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>log</mi><mn>2</mn></msub><mi>b</mi></mrow><mrow><msub><mi>log</mi><mn>2</mn></msub><mo>min</mo><mo stretchy="false">&#x00028;</mo><mi>H</mi><mo>&#x0002C;</mo><mi>W</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>max</mo><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo>&#x0002C;</mo><msub><mi>D</mi><mi>B</mi></msub><mo>&#x02212;</mo><msub><mi>D</mi><mrow><mover><mi>B</mi><mo stretchy="true">&#x000AF;</mo></mover></mrow></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002E;</mo></mrow></mrow></math></div>

`peak_signal_noise_ratio_with_blocked_effect(y_true, y_pred, *, data_range, block_size=8)`

Aliases include `psnrb`.

```python
y_true = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
y_pred = [[0, 0, 1], [0, 0, 1], [0, 0, 1]]
rustscore.peak_signal_noise_ratio_with_blocked_effect(y_true=y_true, y_pred=y_pred, data_range=1, block_size=2)
```

```r
y_true <- matrix(c(0, 0, 0, 0, 0, 0, 0, 0, 0), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(0, 0, 1, 0, 0, 1, 0, 0, 1), nrow = 3, byrow = TRUE)
rustscore::peak_signal_noise_ratio_with_blocked_effect(y_true = y_true, y_pred = y_pred, data_range = 1, block_size = 2)
```

Expected result is `2.1915595`.

### spatial_correlation_coefficient

High-pass filter both images, then average their local Pearson correlations. Zero-variance windows contribute zero. Three-dimensional input uses BHW.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">C</mi></mrow><mo>&#x0003D;</mo><msub><mo>mean</mo><mrow><mi>n</mi><mo>&#x0002C;</mo><mi>c</mi><mo>&#x0002C;</mo><mi>p</mi></mrow></msub><mfrac><mrow><msub><mo>Cov</mo><mrow><mi>W</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>L</mi><mo>&#x0002A;</mo><mi>y</mi><mo>&#x0002C;</mo><mi>L</mi><mo>&#x0002A;</mo><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mi>&#x003C3;</mi><mrow><mi>W</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>L</mi><mo>&#x0002A;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><msub><mi>&#x003C3;</mi><mrow><mi>W</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>L</mi><mo>&#x0002A;</mo><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`spatial_correlation_coefficient(y_true, y_pred, *, hp_filter=None, window_size=8, reduction='mean')`

Aliases include `scc`.

```python
y_true = [[1, 2], [3, 4]]
y_pred = [[-1, -2], [-3, -4]]
rustscore.spatial_correlation_coefficient(y_true=y_true, y_pred=y_pred, window_size=2)
```

```r
y_true <- matrix(c(1, 2, 3, 4), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(-1, -2, -3, -4), nrow = 2, byrow = TRUE)
rustscore::spatial_correlation_coefficient(y_true = y_true, y_pred = y_pred, window_size = 2)
```

Expected result is `-1`.

### root_mean_squared_error_using_sliding_window

Compute local RMSE, average maps over the batch, and average the valid cropped region. Set return_rmse_map to return the scalar and uncropped CHW map.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mrow><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">W</mi></mrow></mrow></msub><mo>&#x0003D;</mo><msub><mo>mean</mo><mrow><mi>n</mi><mo>&#x0002C;</mo><mi>c</mi><mo>&#x0002C;</mo><mi>p</mi><mtext>&#x000A0;</mtext><mrow><mi mathvariant="normal">c</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub><msqrt><mrow><msub><mo>mean</mo><mrow><mi>q</mi><mo>&#x02208;</mo><mi>W</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mrow><mi>n</mi><mo>&#x0002C;</mo><mi>c</mi><mo>&#x0002C;</mo><mi>q</mi></mrow></msub><mo>&#x02212;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mrow><mi>n</mi><mo>&#x0002C;</mo><mi>c</mi><mo>&#x0002C;</mo><mi>q</mi></mrow></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></msqrt></mrow></math></div>

`root_mean_squared_error_using_sliding_window(y_true, y_pred, *, window_size=8, return_rmse_map=False)`

Aliases include `rmse_sw`.

```python
y_true = [[2, 2, 2], [2, 2, 2], [2, 2, 2]]
y_pred = [[3, 3, 3], [3, 3, 3], [3, 3, 3]]
rustscore.root_mean_squared_error_using_sliding_window(y_true=y_true, y_pred=y_pred, window_size=2)
```

```r
y_true <- matrix(c(2, 2, 2, 2, 2, 2, 2, 2, 2), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(3, 3, 3, 3, 3, 3, 3, 3, 3), nrow = 3, byrow = TRUE)
rustscore::root_mean_squared_error_using_sliding_window(y_true = y_true, y_pred = y_pred, window_size = 2)
```

Expected result is `1`.

### relative_average_spectral_error

Compute a quadratic mean across bands of the batch-mean local RMSEs. Divide by the mean local reference scaled by window area, multiply by 100, and average the cropped score map.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><msub><mo>mean</mo><mrow><mi>p</mi><mtext>&#x000A0;</mtext><mrow><mi mathvariant="normal">c</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub><mfrac><mrow><mn>100</mn><msqrt><mrow><msup><mi>C</mi><mrow><mo>&#x02212;</mo><mn>1</mn></mrow></msup><msub><mo>&#x02211;</mo><mi>c</mi></msub><msup><mover><mrow><msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mrow><mi>c</mi><mo>&#x0002C;</mo><mi>p</mi></mrow></msub></mrow><mo accent="true">&#x02015;</mo></mover><mrow><mspace width="0.167em" /><mn>2</mn></mrow></msup></mrow></msqrt></mrow><mrow><msub><mo>mean</mo><mrow><mi>n</mi><mo>&#x0002C;</mo><mi>c</mi><mo>&#x0002C;</mo><mi>q</mi><mo>&#x02208;</mo><mi>W</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo></mrow></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mrow><mi>n</mi><mo>&#x0002C;</mo><mi>c</mi><mo>&#x0002C;</mo><mi>q</mi></mrow></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002F;</mo><mo stretchy="false">&#x0007C;</mo><mi>W</mi><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007C;</mo></mrow></mfrac></mrow></math></div>

`relative_average_spectral_error(y_true, y_pred, *, window_size=8)`

Aliases include `rase`.

```python
y_true = [[2, 2, 2], [2, 2, 2], [2, 2, 2]]
y_pred = [[3, 3, 3], [3, 3, 3], [3, 3, 3]]
rustscore.relative_average_spectral_error(y_true=y_true, y_pred=y_pred, window_size=2)
```

```r
y_true <- matrix(c(2, 2, 2, 2, 2, 2, 2, 2, 2), nrow = 3, byrow = TRUE)
y_pred <- matrix(c(3, 3, 3, 3, 3, 3, 3, 3, 3), nrow = 3, byrow = TRUE)
rustscore::relative_average_spectral_error(y_true = y_true, y_pred = y_pred, window_size = 2)
```

Expected result is `200`.

### multiscale_structural_similarity_index_measure

Raise the cropped contrast-structure factors and the final-scale SSIM to the corresponding betas and multiply. Each scale uses 2-by-2 average pooling for images or 2-by-2-by-2 pooling for NCDHW volumes. Volumetric sigma and kernel_size accept scalars or D, H, W triples. Use normalize='none' to disable the default ReLU or normalize='simple' to shift factors to the unit interval. RustScore uses float64 exponents. Volumetric support is available since 0.14.0.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mspace width="negativethinmathspace" /><mo>&#x02212;</mo><mspace width="negativethinmathspace" /><mi mathvariant="normal">S</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">M</mi></mrow><mo>&#x0003D;</mo><msubsup><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">M</mi></mrow><mi>M</mi><mrow><msub><mi>&#x003B2;</mi><mi>M</mi></msub></mrow></msubsup><munderover><mo>&#x0220F;</mo><mrow><mi>j</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>M</mi><mo>&#x02212;</mo><mn>1</mn></mrow></munderover><msubsup><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">S</mi></mrow><mi>j</mi><mrow><msub><mi>&#x003B2;</mi><mi>j</mi></msub></mrow></msubsup></mrow></math></div>

`multiscale_structural_similarity_index_measure(y_true, y_pred, *, gaussian_kernel=True, sigma=1.5, kernel_size=11, reduction='elementwise_mean', data_range=None, k1=0.01, k2=0.03, betas=[0.0448, 0.2856, 0.3001, 0.2363, 0.1333], normalize='relu')`

Aliases include `ms_ssim`.

```python
y_true = [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]
y_pred = [[2, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2]]
betas = [0.5, 0.5]
rustscore.multiscale_structural_similarity_index_measure(y_true=y_true, y_pred=y_pred, gaussian_kernel=False, kernel_size=3, data_range=2, betas=betas)
```

```r
y_true <- matrix(c(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2), nrow = 4, byrow = TRUE)
betas <- c(0.5, 0.5)
rustscore::multiscale_structural_similarity_index_measure(y_true = y_true, y_pred = y_pred, gaussian_kernel = FALSE, kernel_size = 3, data_range = 2, betas = betas)
```

Expected result is `0.89443613`.

### spectral_distortion_index

Compare the mean Gaussian local UQI of each pair of bands in the reference multispectral and fused images. Take the power mean of the absolute differences. Image resolutions may differ, but batch and channel counts must match.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>D</mi><mi>&#x003BB;</mi></msub><mo>&#x0003D;</mo><msup><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mn>2</mn></mrow><mrow><mi>C</mi><mo stretchy="false">&#x00028;</mo><mi>C</mi><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></mfrac><msub><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x0003C;</mo><mi>k</mi></mrow></msub><mo stretchy="false">&#x0007C;</mo><mi>Q</mi><mo stretchy="false">&#x00028;</mo><msub><mi>M</mi><mi>c</mi></msub><mo>&#x0002C;</mo><msub><mi>M</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>Q</mi><mo stretchy="false">&#x00028;</mo><msub><mi>F</mi><mi>c</mi></msub><mo>&#x0002C;</mo><msub><mi>F</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo><msup><mo stretchy="false">&#x0007C;</mo><mi>p</mi></msup><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mrow><mn>1</mn><mo>&#x0002F;</mo><mi>p</mi></mrow></msup></mrow></math></div>

`spectral_distortion_index(y_true, y_pred, *, p=1, reduction='mean')`

Aliases include `d_lambda`.

```python
y_true = [[[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21], [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22], [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23], [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25], [6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26], [7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27], [8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28], [9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29], [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30], [11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]], [[2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42], [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44], [6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46], [8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48], [10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50], [12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52], [14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54], [16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56], [18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58], [20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60], [22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62]]]
y_pred = [[[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21], [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22], [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23], [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25], [6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26], [7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27], [8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28], [9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29], [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30], [11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]], [[3, 9, 15, 21, 27, 33, 39, 45, 51, 57, 63], [6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66], [9, 15, 21, 27, 33, 39, 45, 51, 57, 63, 69], [12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72], [15, 21, 27, 33, 39, 45, 51, 57, 63, 69, 75], [18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78], [21, 27, 33, 39, 45, 51, 57, 63, 69, 75, 81], [24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84], [27, 33, 39, 45, 51, 57, 63, 69, 75, 81, 87], [30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90], [33, 39, 45, 51, 57, 63, 69, 75, 81, 87, 93]]]
rustscore.spectral_distortion_index(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- list(list(list(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21), list(2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22), list(3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23), list(4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24), list(5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25), list(6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26), list(7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27), list(8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28), list(9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29), list(10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), list(11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)), list(list(2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42), list(4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44), list(6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46), list(8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48), list(10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50), list(12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52), list(14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54), list(16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56), list(18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58), list(20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60), list(22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62)))
y_pred <- list(list(list(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21), list(2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22), list(3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23), list(4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24), list(5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25), list(6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26), list(7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27), list(8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28), list(9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29), list(10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), list(11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)), list(list(3, 9, 15, 21, 27, 33, 39, 45, 51, 57, 63), list(6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66), list(9, 15, 21, 27, 33, 39, 45, 51, 57, 63, 69), list(12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72), list(15, 21, 27, 33, 39, 45, 51, 57, 63, 69, 75), list(18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78), list(21, 27, 33, 39, 45, 51, 57, 63, 69, 75, 81), list(24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84), list(27, 33, 39, 45, 51, 57, 63, 69, 75, 81, 87), list(30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90), list(33, 39, 45, 51, 57, 63, 69, 75, 81, 87, 93)))
rustscore::spectral_distortion_index(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.28`.

### spatial_distortion_index

For each band, compare its mean UQI against the corresponding panchromatic band at low and high resolutions. The default is a power mean across bands. Without pan_lr, the high-resolution panchromatic image is symmetrically box-filtered then bilinearly resized.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>D</mi><mi>s</mi></msub><mo>&#x0003D;</mo><msup><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mn>1</mn><mi>C</mi></mfrac><msubsup><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mi>C</mi></msubsup><mo stretchy="false">&#x0007C;</mo><mi>Q</mi><mo stretchy="false">&#x00028;</mo><msub><mi>M</mi><mi>c</mi></msub><mo>&#x0002C;</mo><msubsup><mi>P</mi><mi>c</mi><mo>&#x02193;</mo></msubsup><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>Q</mi><mo stretchy="false">&#x00028;</mo><msub><mi>F</mi><mi>c</mi></msub><mo>&#x0002C;</mo><msub><mi>P</mi><mi>c</mi></msub><mo stretchy="false">&#x00029;</mo><msup><mo stretchy="false">&#x0007C;</mo><mi>p</mi></msup><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mrow><mn>1</mn><mo>&#x0002F;</mo><mi>p</mi></mrow></msup></mrow></math></div>

`spatial_distortion_index(y_true, y_pred, *, pan, pan_lr=None, norm_order=1, window_size=7, reduction='mean')`

Aliases include `d_s`.

```python
y_true = [[[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21], [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22], [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23], [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25], [6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26], [7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27], [8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28], [9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29], [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30], [11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]], [[2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42], [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44], [6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46], [8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48], [10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50], [12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52], [14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54], [16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56], [18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58], [20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60], [22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62]]]
y_pred = [[[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21], [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22], [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23], [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25], [6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26], [7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27], [8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28], [9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29], [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30], [11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]], [[3, 9, 15, 21, 27, 33, 39, 45, 51, 57, 63], [6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66], [9, 15, 21, 27, 33, 39, 45, 51, 57, 63, 69], [12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72], [15, 21, 27, 33, 39, 45, 51, 57, 63, 69, 75], [18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78], [21, 27, 33, 39, 45, 51, 57, 63, 69, 75, 81], [24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84], [27, 33, 39, 45, 51, 57, 63, 69, 75, 81, 87], [30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90], [33, 39, 45, 51, 57, 63, 69, 75, 81, 87, 93]]]
pan = [[[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21], [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22], [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23], [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25], [6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26], [7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27], [8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28], [9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29], [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30], [11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]], [[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21], [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22], [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23], [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25], [6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26], [7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27], [8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28], [9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29], [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30], [11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]]]
rustscore.spatial_distortion_index(y_true=y_true, y_pred=y_pred, pan=pan, window_size=1)
```

```r
y_true <- list(list(list(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21), list(2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22), list(3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23), list(4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24), list(5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25), list(6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26), list(7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27), list(8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28), list(9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29), list(10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), list(11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)), list(list(2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42), list(4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44), list(6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46), list(8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48), list(10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50), list(12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52), list(14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54), list(16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56), list(18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58), list(20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60), list(22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62)))
y_pred <- list(list(list(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21), list(2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22), list(3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23), list(4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24), list(5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25), list(6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26), list(7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27), list(8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28), list(9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29), list(10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), list(11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)), list(list(3, 9, 15, 21, 27, 33, 39, 45, 51, 57, 63), list(6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66), list(9, 15, 21, 27, 33, 39, 45, 51, 57, 63, 69), list(12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72), list(15, 21, 27, 33, 39, 45, 51, 57, 63, 69, 75), list(18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78), list(21, 27, 33, 39, 45, 51, 57, 63, 69, 75, 81), list(24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84), list(27, 33, 39, 45, 51, 57, 63, 69, 75, 81, 87), list(30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90), list(33, 39, 45, 51, 57, 63, 69, 75, 81, 87, 93)))
pan <- list(list(list(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21), list(2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22), list(3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23), list(4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24), list(5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25), list(6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26), list(7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27), list(8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28), list(9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29), list(10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), list(11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)), list(list(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21), list(2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22), list(3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23), list(4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24), list(5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25), list(6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26), list(7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27), list(8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28), list(9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29), list(10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), list(11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)))
rustscore::spatial_distortion_index(y_true = y_true, y_pred = y_pred, pan = pan, window_size = 1)
```

Expected result is `0.14`.

### quality_with_no_reference

Multiply one minus spectral distortion to the alpha power by one minus spatial distortion to the beta power. The input pair is the low-resolution multispectral image and the fused high-resolution image.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">Q</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><msub><mi>D</mi><mi>&#x003BB;</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mi>&#x003B1;</mi></msup><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><msub><mi>D</mi><mi>s</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mi>&#x003B2;</mi></msup></mrow></math></div>

`quality_with_no_reference(y_true, y_pred, *, pan, pan_lr=None, alpha=1, beta=1, norm_order=1, window_size=7, reduction='mean')`

Aliases include `qnr`.

```python
y_true = [[[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21], [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22], [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23], [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25], [6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26], [7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27], [8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28], [9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29], [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30], [11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]], [[2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42], [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44], [6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46], [8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48], [10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50], [12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52], [14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54], [16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56], [18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58], [20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60], [22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62]]]
y_pred = [[[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21], [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22], [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23], [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25], [6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26], [7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27], [8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28], [9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29], [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30], [11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]], [[3, 9, 15, 21, 27, 33, 39, 45, 51, 57, 63], [6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66], [9, 15, 21, 27, 33, 39, 45, 51, 57, 63, 69], [12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72], [15, 21, 27, 33, 39, 45, 51, 57, 63, 69, 75], [18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78], [21, 27, 33, 39, 45, 51, 57, 63, 69, 75, 81], [24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84], [27, 33, 39, 45, 51, 57, 63, 69, 75, 81, 87], [30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90], [33, 39, 45, 51, 57, 63, 69, 75, 81, 87, 93]]]
pan = [[[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21], [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22], [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23], [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25], [6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26], [7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27], [8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28], [9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29], [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30], [11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]], [[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21], [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22], [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23], [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25], [6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26], [7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27], [8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28], [9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29], [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30], [11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]]]
rustscore.quality_with_no_reference(y_true=y_true, y_pred=y_pred, pan=pan, window_size=1)
```

```r
y_true <- list(list(list(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21), list(2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22), list(3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23), list(4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24), list(5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25), list(6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26), list(7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27), list(8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28), list(9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29), list(10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), list(11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)), list(list(2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42), list(4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44), list(6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46), list(8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48), list(10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50), list(12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52), list(14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54), list(16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56), list(18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58), list(20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60), list(22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62)))
y_pred <- list(list(list(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21), list(2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22), list(3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23), list(4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24), list(5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25), list(6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26), list(7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27), list(8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28), list(9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29), list(10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), list(11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)), list(list(3, 9, 15, 21, 27, 33, 39, 45, 51, 57, 63), list(6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66), list(9, 15, 21, 27, 33, 39, 45, 51, 57, 63, 69), list(12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72), list(15, 21, 27, 33, 39, 45, 51, 57, 63, 69, 75), list(18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78), list(21, 27, 33, 39, 45, 51, 57, 63, 69, 75, 81), list(24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84), list(27, 33, 39, 45, 51, 57, 63, 69, 75, 81, 87), list(30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90), list(33, 39, 45, 51, 57, 63, 69, 75, 81, 87, 93)))
pan <- list(list(list(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21), list(2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22), list(3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23), list(4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24), list(5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25), list(6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26), list(7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27), list(8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28), list(9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29), list(10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), list(11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)), list(list(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21), list(2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22), list(3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23), list(4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24), list(5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25), list(6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26), list(7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27), list(8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28), list(9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29), list(10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), list(11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)))
rustscore::quality_with_no_reference(y_true = y_true, y_pred = y_pred, pan = pan, window_size = 1)
```

Expected result is `0.6192`.

### visual_information_fidelity

Across four Gaussian scales, divide the information retained in the prediction by the information available in the reference, per channel. Average the channel scores for each image. Accepts HW, CHW or NCHW with spatial dimensions of at least 41. A reference without measurable variance produces NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">V</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">F</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>C</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>C</mi></mrow></munderover><mfrac><mrow><msub><mo>&#x02211;</mo><mrow><mi>s</mi><mo>&#x0002C;</mo><mi>p</mi></mrow></msub><mi>log</mi><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><mfrac><mrow><msubsup><mi>g</mi><mrow><mi>s</mi><mi>c</mi><mi>p</mi></mrow><mn>2</mn></msubsup><msubsup><mi>&#x003C3;</mi><mrow><mi>x</mi><mo>&#x0002C;</mo><mi>s</mi><mi>c</mi><mi>p</mi></mrow><mn>2</mn></msubsup></mrow><mrow><msubsup><mi>&#x003C3;</mi><mrow><mi>v</mi><mo>&#x0002C;</mo><mi>s</mi><mi>c</mi><mi>p</mi></mrow><mn>2</mn></msubsup><mo>&#x0002B;</mo><msubsup><mi>&#x003C3;</mi><mi>n</mi><mn>2</mn></msubsup></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow><mrow><msub><mo>&#x02211;</mo><mrow><mi>s</mi><mo>&#x0002C;</mo><mi>p</mi></mrow></msub><mi>log</mi><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><mfrac><mrow><msubsup><mi>&#x003C3;</mi><mrow><mi>x</mi><mo>&#x0002C;</mo><mi>s</mi><mi>c</mi><mi>p</mi></mrow><mn>2</mn></msubsup></mrow><mrow><msubsup><mi>&#x003C3;</mi><mi>n</mi><mn>2</mn></msubsup></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></mfrac></mrow></math></div>

`visual_information_fidelity(y_true, y_pred, *, sigma_n_sq=2.0, reduction='mean')`

Aliases include `vif`.

```python
y_true = [[(3 * r + 5 * c) % 17 for c in range(41)] for r in range(41)]
y_pred = [[0.75 * y_true[r][c] + ((r + c) % 5) / 8
           for c in range(41)] for r in range(41)]
rustscore.visual_information_fidelity(y_true=y_true, y_pred=y_pred)
```

```r
axis <- 0:40
y_true <- outer(axis, axis, function(r, c) (3 * r + 5 * c) %% 17)
y_pred <- 0.75 * y_true + outer(axis, axis, function(r, c) ((r + c) %% 5) / 8)
rustscore::visual_information_fidelity(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.79309527`.

### kernel_inception_distance

Unbiased polynomial MMD squared on real and generated feature rows. Returns [mean, population standard deviation]. The default uses all rows once; subset_size enables independent draws without replacement within each subset, using the supplied seed. Rows have equal weight within each subset. Estimates can be negative. Both sets need features from the same checkpoint, extraction layer and preprocessing. TorchMetrics uses its own random subset protocol and image extractor.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><msub><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x02260;</mo><mi>j</mi></mrow></msub><mi>k</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>x</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>n</mi><mo stretchy="false">&#x00028;</mo><mi>n</mi><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002B;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x02260;</mo><mi>j</mi></mrow></msub><mi>k</mi><mo stretchy="false">&#x00028;</mo><msub><mi>z</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>z</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>m</mi><mo stretchy="false">&#x00028;</mo><mi>m</mi><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x02212;</mo><mfrac><mrow><mn>2</mn><msub><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0002C;</mo><mi>j</mi></mrow></msub><mi>k</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>z</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>n</mi><mi>m</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>k</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>z</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mi>&#x003B3;</mi><msup><mi>x</mi><mi>&#x1D5B3;</mi></msup><mi>z</mi><mo>&#x0002B;</mo><mi>c</mi><msup><mo stretchy="false">&#x00029;</mo><mi>d</mi></msup></mrow></math></div>

`kernel_inception_distance(real_features, generated_features, *, degree=3, gamma=None, coef=1.0, subsets=1, subset_size=None, seed=0)`

Aliases include `kid`.

```python
real_features = [[0], [1]]
generated_features = [[1], [2]]
rustscore.kernel_inception_distance(real_features=real_features, generated_features=generated_features)
```

```r
real_features <- matrix(c(0, 1), nrow = 2, byrow = TRUE)
generated_features <- matrix(c(1, 2), nrow = 2, byrow = TRUE)
rustscore::kernel_inception_distance(real_features = real_features, generated_features = generated_features)
```

Expected result is `[9.5, 0]`.

### inception_score

Exponentiate the mean KL divergence between each class distribution and the split marginal. Returns [mean, sample standard deviation] across balanced splits, with deviation zero for one split. Each split and its rows receive equal weights at their respective aggregation steps. Inputs are logits by default. Splits follow input order unless a seed is supplied. Pin the classifier weights, output layer, preprocessing and split protocol when comparing runs. TorchMetrics uses its own image extractor and randomly permutes samples.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>IS</mo><mo>&#x0003D;</mo><mi>exp</mi><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mi>n</mi></msubsup><msub><mo>&#x02211;</mo><mi>k</mi></msub><msub><mi>P</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mi>log</mi><mfrac><mrow><msub><mi>P</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub></mrow><mrow><msub><mover><mi>P</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>k</mi></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">]</mo></mrow><mo>&#x0002C;</mo><mspace width="1em" /><msub><mover><mi>P</mi><mo stretchy="true">&#x000AF;</mo></mover><mi>k</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mi>n</mi></munderover><msub><mi>P</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub></mrow></math></div>

`inception_score(scores, *, from_logits=True, splits=1, seed=None)`

```python
scores = [[1, 0], [0, 1]]
rustscore.inception_score(scores=scores, from_logits=False)
```

```r
scores <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
rustscore::inception_score(scores = scores, from_logits = FALSE)
```

Expected result is `[2, 0]`.

### frechet_inception_distance

Squared Frechet distance between Gaussian fits using unweighted sample covariance. Each matrix needs at least two rows. Pull both feature sets from the same extractor checkpoint, layer and preprocessing. Changing any of these or the sample count can change the score. Images and model weights are supplied by the caller's feature pipeline.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>&#x02016;</mo><msub><mi>&#x003BC;</mi><mi>r</mi></msub><mo>&#x02212;</mo><msub><mi>&#x003BC;</mi><mi>g</mi></msub><msubsup><mo>&#x02016;</mo><mn>2</mn><mn>2</mn></msubsup><mo>&#x0002B;</mo><mo>tr</mo><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><msub><mi>&#x003A3;</mi><mi>r</mi></msub><mo>&#x0002B;</mo><msub><mi>&#x003A3;</mi><mi>g</mi></msub><mo>&#x02212;</mo><mn>2</mn><msup><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><msubsup><mi>&#x003A3;</mi><mi>r</mi><mrow><mn>1</mn><mo>&#x0002F;</mo><mn>2</mn></mrow></msubsup><msub><mi>&#x003A3;</mi><mi>g</mi></msub><msubsup><mi>&#x003A3;</mi><mi>r</mi><mrow><mn>1</mn><mo>&#x0002F;</mo><mn>2</mn></mrow></msubsup><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mrow><mn>1</mn><mo>&#x0002F;</mo><mn>2</mn></mrow></msup><mo stretchy="true" fence="true" form="postfix">]</mo></mrow></mrow></math></div>

`frechet_inception_distance(real_features, generated_features)`

Aliases include `fid`.

```python
real_features = [[0], [2]]
generated_features = [[1], [5]]
rustscore.frechet_inception_distance(real_features=real_features, generated_features=generated_features)
```

```r
real_features <- matrix(c(0, 2), nrow = 2, byrow = TRUE)
generated_features <- matrix(c(1, 5), nrow = 2, byrow = TRUE)
rustscore::frechet_inception_distance(real_features = real_features, generated_features = generated_features)
```

Expected result is `6`.

### memorization_informed_frechet_inception_distance

Divide FID by the average nearest absolute cosine distance from real to generated features when that distance is below cosine_distance_eps. Otherwise the penalty is one. Add 1e-14 to the denominator. The TorchMetrics 1.9.0 protocol omits zero-sum rows from the cosine step and includes all rows in FID. FID up to 1e-8 gives zero. Each set needs a nonzero-sum row. Pin the feature checkpoint, layer and preprocessing.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>MiFID</mo><mo>&#x0003D;</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x0007B;</mo><mtable><mtr><mtd columnalign="left"><mn>0</mn></mtd><mtd columnalign="left"><mo>FID</mo><mo>&#x02264;</mo><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>8</mn></mrow></msup></mtd></mtr><mtr><mtd columnalign="left"><mo>FID</mo><mo>&#x0002F;</mo><mo stretchy="false">&#x00028;</mo><mi>M</mi><mo>&#x0002B;</mo><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>14</mn></mrow></msup><mo stretchy="false">&#x00029;</mo></mtd><mtd columnalign="left"><mo>FID</mo><mo>&#x0003E;</mo><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>8</mn></mrow></msup></mtd></mtr></mtable></mrow><mo>&#x0002C;</mo><mspace width="1em" /><mi>M</mi><mo>&#x0003D;</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x0007B;</mo><mtable><mtr><mtd columnalign="left"><mi>d</mi></mtd><mtd columnalign="left"><mi>d</mi><mo>&#x0003C;</mo><mi>&#x003F5;</mi></mtd></mtr><mtr><mtd columnalign="left"><mn>1</mn></mtd><mtd columnalign="left"><mi>d</mi><mo>&#x02265;</mo><mi>&#x003F5;</mi></mtd></mtr></mtable></mrow><mo>&#x0002C;</mo><mspace width="1em" /><mi>d</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><msub><mi>n</mi><mi>r</mi></msub></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mo>min</mo><mi>j</mi></msub><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mn>1</mn><mo>&#x02212;</mo><mo>&#x0007C;</mo><mi>cos</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>z</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0007C;</mo><mo stretchy="true" fence="true" form="postfix">]</mo></mrow></mrow></math></div>

`memorization_informed_frechet_inception_distance(real_features, generated_features, *, cosine_distance_eps=0.1)`

Aliases include `mifid`.

```python
real_features = [[1, 0], [2, 0]]
generated_features = [[0, 1], [0, 2]]
rustscore.memorization_informed_frechet_inception_distance(real_features=real_features, generated_features=generated_features)
```

```r
real_features <- matrix(c(1, 0, 2, 0), nrow = 2, byrow = TRUE)
generated_features <- matrix(c(0, 1, 0, 2), nrow = 2, byrow = TRUE)
rustscore::memorization_informed_frechet_inception_distance(real_features = real_features, generated_features = generated_features)
```

Expected result is `5.5`.

### lpips_from_features

Normalize channels at each spatial location, square differences between paired normalized features, apply the learned per-channel weights, and average spatially. Pass a list of channel-height-width encoder maps for one image on each side. Concatenate the v0.1 net-lin weights in the same layer and channel order. Use the same AlexNet, SqueezeNet, or VGG checkpoint, scaling layer, and preprocessing for both images. The feature extractor and its weights are supplied by your model pipeline.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">L</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">S</mi></mrow><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>l</mi></munder><mfrac><mrow><mn>1</mn></mrow><mrow><msub><mi>H</mi><mi>l</mi></msub><msub><mi>W</mi><mi>l</mi></msub></mrow></mfrac><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0002C;</mo><mi>j</mi><mo>&#x0002C;</mo><mi>c</mi></mrow></munder><msub><mi>w</mi><mrow><mi>l</mi><mi>c</mi></mrow></msub><mo stretchy="false">&#x00028;</mo><msub><mover accent="true"><mrow><mi>x</mi></mrow><mo>&#x0005E;</mo></mover><mrow><mi>l</mi><mi>c</mi><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x02212;</mo><msub><mover accent="true"><mrow><mi>y</mi></mrow><mo>&#x0005E;</mo></mover><mrow><mi>l</mi><mi>c</mi><mi>i</mi><mi>j</mi></mrow></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></math></div>

`lpips_from_features(reference_layers, predicted_layers, *, layer_weights)`

```python
reference_layers = [[[[1]], [[0]]]]
predicted_layers = [[[[0]], [[1]]]]
layer_weights = [0.25, 0.75]
rustscore.lpips_from_features(reference_layers=reference_layers, predicted_layers=predicted_layers, layer_weights=layer_weights)
```

```r
reference_layers <- list(list(list(list(1)), list(list(0))))
predicted_layers <- list(list(list(list(0)), list(list(1))))
layer_weights <- c(0.25, 0.75)
rustscore::lpips_from_features(reference_layers = reference_layers, predicted_layers = predicted_layers, layer_weights = layer_weights)
```

Expected result is `0.99999999`.

### dists_from_features

Compare channel means and spatial covariance using the DISTS stabilizers and learned alpha and beta coefficients. Pass one list of channel-height-width arrays per image, with the input image followed by the DISTS VGG-16 layers that use L2 pooling. Flatten the published weights in layer and channel order. The example uses one synthetic layer and illustrates the scoring step. Use the same network revision, input range, and preprocessing for both sets of features.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">D</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">T</mi><mi mathvariant="normal">S</mi></mrow><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><munder><mo>&#x02211;</mo><mi>c</mi></munder><mo stretchy="false">&#x00028;</mo><msub><mi>&#x003B1;</mi><mi>c</mi></msub><mspace width="0.167em" /><msub><mi>S</mi><mrow><mn>1</mn><mi>c</mi></mrow></msub><mo>&#x0002B;</mo><msub><mi>&#x003B2;</mi><mi>c</mi></msub><mspace width="0.167em" /><msub><mi>S</mi><mrow><mn>2</mn><mi>c</mi></mrow></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`dists_from_features(reference_layers, predicted_layers, *, alpha_weights, beta_weights)`

```python
reference_layers = [[[[1]], [[0]]]]
predicted_layers = [[[[0]], [[1]]]]
alpha_weights = [1, 1]
beta_weights = [1, 1]
rustscore.dists_from_features(reference_layers=reference_layers, predicted_layers=predicted_layers, alpha_weights=alpha_weights, beta_weights=beta_weights)
```

```r
reference_layers <- list(list(list(list(1)), list(list(0))))
predicted_layers <- list(list(list(list(0)), list(list(1))))
alpha_weights <- c(1, 1)
beta_weights <- c(1, 1)
rustscore::dists_from_features(reference_layers = reference_layers, predicted_layers = predicted_layers, alpha_weights = alpha_weights, beta_weights = beta_weights)
```

Expected result is `0.4999995`.

### arniqa_from_features

Normalize each encoder scale separately and apply the trained linear regressor. Concatenate the regressor coefficients in full-scale then half-scale order and supply its trained bias. The raw score is rescaled from 1–100 for KonIQ-10k or 1–5 for KADID-10k. Pass one vector per image per scale from the same ARNIQA ResNet-50 encoder, using the official full- and half-resolution preprocessing. The example uses synthetic encoder features and regressor parameters.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>q</mi><mo>&#x0003D;</mo><mfrac><mrow><msubsup><mi>w</mi><mi>F</mi><mo>&#x022A4;</mo></msubsup><mover><mrow><mi>F</mi></mrow><mo>&#x0005E;</mo></mover><mo>&#x0002B;</mo><msubsup><mi>w</mi><mi>H</mi><mo>&#x022A4;</mo></msubsup><mover><mrow><mi>H</mi></mrow><mo>&#x0005E;</mo></mover><mo>&#x0002B;</mo><mi>b</mi><mo>&#x02212;</mo><mn>1</mn></mrow><mrow><msub><mi>q</mi><mrow><mo>max</mo></mrow></msub><mo>&#x02212;</mo><mn>1</mn></mrow></mfrac></mrow></math></div>

`arniqa_from_features(full_features, half_features, *, coefficients, bias=0, regressor_dataset='koniq10k', reduction='mean')`

```python
full_features = [3, 4]
half_features = [0, 2]
coefficients = [5, 0, 0, 2]
rustscore.arniqa_from_features(full_features=full_features, half_features=half_features, coefficients=coefficients, regressor_dataset='kadid10k')
```

```r
full_features <- c(3, 4)
half_features <- c(0, 2)
coefficients <- c(5, 0, 0, 2)
rustscore::arniqa_from_features(full_features = full_features, half_features = half_features, coefficients = coefficients, regressor_dataset = "kadid10k")
```

Expected result is `1`.

### perceptual_path_length_from_distances

Divide each LPIPS distance by the square of the latent interpolation step. Use lower order statistics for quantile trimming and retain values at both endpoints. Return the mean, sample standard deviation, and retained distances in original order. Match the generator, interpolation, LPIPS checkpoint, sampling, and step size across runs. Generate images and calculate their paired LPIPS distances in the model pipeline first.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">L</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mo stretchy="false">&#x0007C;</mo><mi>I</mi><mo stretchy="false">&#x0007C;</mo></mrow></mfrac><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x02208;</mo><mi>I</mi></mrow></munder><mfrac><mrow><msub><mi>d</mi><mi>i</mi></msub></mrow><mrow><msup><mi>&#x003B5;</mi><mn>2</mn></msup></mrow></mfrac></mrow></math></div>

`perceptual_path_length_from_distances(lpips_distances, *, epsilon=0.0001, lower_discard=0.01, upper_discard=0.99)`

```python
lpips_distances = [9, 1, 4, 16]
rustscore.perceptual_path_length_from_distances(lpips_distances=lpips_distances, epsilon=1, lower_discard=0.34, upper_discard=0.67)
```

```r
lpips_distances <- c(9, 1, 4, 16)
rustscore::perceptual_path_length_from_distances(lpips_distances = lpips_distances, epsilon = 1, lower_discard = 0.34, upper_discard = 0.67)
```

Expected result is `[6.5, 3.5355339, [9, 4]]`.

### peak_signal_noise_ratio

Compute mean squared error along dim and compare it with the squared intensity range. Pass a positive data_range or a pair of bounds that also clips the input. Negative axis indices count from the end. Omit dim to pool the complete tensor. Retain the remaining dimensions with reduction='none'. Identical inputs return positive infinity for base ten.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mn>10</mn><msub><mi>log</mi><mi>b</mi></msub><mfrac><mrow><msup><mi>L</mi><mn>2</mn></msup></mrow><mrow><mo>MSE</mo><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`peak_signal_noise_ratio(y_true, y_pred, *, data_range, base=10, reduction='elementwise_mean', dim=None)`

```python
y_true = [[0, 0], [1, 1]]
y_pred = [[0.2, 0.2], [1.1, 1.1]]
data_range = [0, 1]
rustscore.peak_signal_noise_ratio(y_true=y_true, y_pred=y_pred, data_range=data_range, dim=1, reduction='none')
```

```r
y_true <- matrix(c(0, 0, 1, 1), nrow = 2, byrow = TRUE)
y_pred <- matrix(c(0.2, 0.2, 1.1, 1.1), nrow = 2, byrow = TRUE)
data_range <- c(0, 1)
rustscore::peak_signal_noise_ratio(y_true = y_true, y_pred = y_pred, data_range = data_range, dim = 1, reduction = "none")
```

Expected result is `[13.9794, Infinity]`.

### structural_similarity_index_measure

Compute SSIM on aligned HW, CHW, NCHW, or NCDHW tensors with reflected boundaries. Pass scalar window parameters or spatial values in H, W or D, H, W order. Gaussian window sizes follow sigma. In volumetric Gaussian mode, the last-axis reflection follows kernel_size, so the spatial map can change width. Use gaussian_kernel=False for uniform windows. Pass data_range to set the intensity difference or give clipping bounds. Otherwise RustScore uses the largest observed range. Optionally return the full map or mean contrast over its interior. Volumetric support is available since 0.14.0.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">M</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mn>2</mn><msub><mi>&#x003BC;</mi><mi>x</mi></msub><msub><mi>&#x003BC;</mi><mi>y</mi></msub><mo>&#x0002B;</mo><msub><mi>C</mi><mn>1</mn></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><mn>2</mn><msub><mi>&#x003C3;</mi><mrow><mi>x</mi><mi>y</mi></mrow></msub><mo>&#x0002B;</mo><msub><mi>C</mi><mn>2</mn></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><mo stretchy="false">&#x00028;</mo><msubsup><mi>&#x003BC;</mi><mi>x</mi><mn>2</mn></msubsup><mo>&#x0002B;</mo><msubsup><mi>&#x003BC;</mi><mi>y</mi><mn>2</mn></msubsup><mo>&#x0002B;</mo><msub><mi>C</mi><mn>1</mn></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msubsup><mi>&#x003C3;</mi><mi>x</mi><mn>2</mn></msubsup><mo>&#x0002B;</mo><msubsup><mi>&#x003C3;</mi><mi>y</mi><mn>2</mn></msubsup><mo>&#x0002B;</mo><msub><mi>C</mi><mn>2</mn></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`structural_similarity_index_measure(y_true, y_pred, *, gaussian_kernel=True, sigma=1.5, kernel_size=11, data_range=None, k1=0.01, k2=0.03, reduction='elementwise_mean', return_full_image=False, return_contrast_sensitivity=False)`

```python
y_true = [[0.5]]
y_pred = [[0.4]]
rustscore.structural_similarity_index_measure(y_true=y_true, y_pred=y_pred, gaussian_kernel=False, kernel_size=1, data_range=1, return_full_image=True)
```

```r
y_true <- matrix(c(0.5), nrow = 1, byrow = TRUE)
y_pred <- matrix(c(0.4), nrow = 1, byrow = TRUE)
rustscore::structural_similarity_index_measure(y_true = y_true, y_pred = y_pred, gaussian_kernel = FALSE, kernel_size = 1, data_range = 1, return_full_image = TRUE)
```

Expected result is `[0.9756157, [[0.9756157]]]`.

## Object detection

### intersection_over_union

Divides intersection area by union area. Supply one box or a table of xyxy boxes. Aligned comparisons default to the mean. Use pairwise=True for all reference and prediction pairs, or reduction='none' for aligned scores. The TorchMetrics label and threshold filters remain open.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">I</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mo stretchy="false">&#x0007C;</mo><mi>A</mi><mo>&#x02229;</mo><mi>B</mi><mo stretchy="false">&#x0007C;</mo></mrow><mrow><mo stretchy="false">&#x0007C;</mo><mi>A</mi><mo>&#x0222A;</mo><mi>B</mi><mo stretchy="false">&#x0007C;</mo></mrow></mfrac></mrow></math></div>

`intersection_over_union(reference_boxes, predicted_boxes, *, pairwise=False, reduction='mean')`

```python
reference_boxes = [0, 0, 2, 2]
predicted_boxes = [1, 1, 3, 3]
rustscore.intersection_over_union(reference_boxes=reference_boxes, predicted_boxes=predicted_boxes)
```

```r
reference_boxes <- c(0, 0, 2, 2)
predicted_boxes <- c(1, 1, 3, 3)
rustscore::intersection_over_union(reference_boxes = reference_boxes, predicted_boxes = predicted_boxes)
```

Expected result is `0.14285714`.

### generalized_intersection_over_union

Subtracts the fraction of the enclosing rectangle outside the union. Supply one box or a table of xyxy boxes. Aligned comparisons default to the mean. Use pairwise=True for all reference and prediction pairs, or reduction='none' for aligned scores. The TorchMetrics label and threshold filters remain open.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">G</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x0003D;</mo><mrow><mi mathvariant="normal">I</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x02212;</mo><mfrac><mrow><mo stretchy="false">&#x0007C;</mo><mi>C</mi><mi>&#x029F5;</mi><mo stretchy="false">&#x00028;</mo><mi>A</mi><mo>&#x0222A;</mo><mi>B</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007C;</mo></mrow><mrow><mo stretchy="false">&#x0007C;</mo><mi>C</mi><mo stretchy="false">&#x0007C;</mo></mrow></mfrac></mrow></math></div>

`generalized_intersection_over_union(reference_boxes, predicted_boxes, *, pairwise=False, reduction='mean')`

```python
reference_boxes = [0, 0, 2, 2]
predicted_boxes = [1, 1, 3, 3]
rustscore.generalized_intersection_over_union(reference_boxes=reference_boxes, predicted_boxes=predicted_boxes)
```

```r
reference_boxes <- c(0, 0, 2, 2)
predicted_boxes <- c(1, 1, 3, 3)
rustscore::generalized_intersection_over_union(reference_boxes = reference_boxes, predicted_boxes = predicted_boxes)
```

Expected result is `-0.079365079`.

### distance_intersection_over_union

Subtracts the squared center distance divided by the squared diagonal of the enclosing rectangle. Supply one box or a table of xyxy boxes. Aligned comparisons default to the mean. Use pairwise=True for all reference and prediction pairs, or reduction='none' for aligned scores. The TorchMetrics label and threshold filters remain open.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">D</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x0003D;</mo><mrow><mi mathvariant="normal">I</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x02212;</mo><mfrac><mrow><mo>&#x02016;</mo><msub><mi>c</mi><mi>A</mi></msub><mo>&#x02212;</mo><msub><mi>c</mi><mi>B</mi></msub><msubsup><mo>&#x02016;</mo><mn>2</mn><mn>2</mn></msubsup></mrow><mrow><msubsup><mi>d</mi><mi>C</mi><mn>2</mn></msubsup></mrow></mfrac></mrow></math></div>

`distance_intersection_over_union(reference_boxes, predicted_boxes, *, pairwise=False, reduction='mean')`

```python
reference_boxes = [0, 0, 2, 2]
predicted_boxes = [1, 1, 3, 3]
rustscore.distance_intersection_over_union(reference_boxes=reference_boxes, predicted_boxes=predicted_boxes)
```

```r
reference_boxes <- c(0, 0, 2, 2)
predicted_boxes <- c(1, 1, 3, 3)
rustscore::distance_intersection_over_union(reference_boxes = reference_boxes, predicted_boxes = predicted_boxes)
```

Expected result is `0.031746032`.

### complete_intersection_over_union

Adjusts distance IoU by the difference in width-to-height angles. Equal boxes return one. Supply one box or a table of xyxy boxes. Aligned comparisons default to the mean. Use pairwise=True for all reference and prediction pairs, or reduction='none' for aligned scores. The TorchMetrics label and threshold filters remain open.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x0003D;</mo><mrow><mi mathvariant="normal">D</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x02212;</mo><mfrac><mrow><msup><mi>v</mi><mn>2</mn></msup></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mrow><mi mathvariant="normal">I</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x0002B;</mo><mi>v</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>v</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>4</mn></mrow><mrow><msup><mi>&#x003C0;</mi><mn>2</mn></msup></mrow></mfrac><msup><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mi>arctan</mi><mfrac><mrow><msub><mi>w</mi><mi>A</mi></msub></mrow><mrow><msub><mi>h</mi><mi>A</mi></msub></mrow></mfrac><mo>&#x02212;</mo><mi>arctan</mi><mfrac><mrow><msub><mi>w</mi><mi>B</mi></msub></mrow><mrow><msub><mi>h</mi><mi>B</mi></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mn>2</mn></msup></mrow></math></div>

`complete_intersection_over_union(reference_boxes, predicted_boxes, *, pairwise=False, reduction='mean')`

```python
reference_boxes = [0, 0, 2, 2]
predicted_boxes = [1, 1, 3, 3]
rustscore.complete_intersection_over_union(reference_boxes=reference_boxes, predicted_boxes=predicted_boxes)
```

```r
reference_boxes <- c(0, 0, 2, 2)
predicted_boxes <- c(1, 1, 3, 3)
rustscore::complete_intersection_over_union(reference_boxes = reference_boxes, predicted_boxes = predicted_boxes)
```

Expected result is `0.031746032`.

### mean_average_precision

Order boxes by confidence and match at most one detection to each reference in its image and class. Average the interpolated precision envelope over 101 recall points, ten IoU thresholds from 0.50 to 0.95, and classes with references. Input rows are [image_id, class_id, x_min, y_min, x_max, y_max] for references and [image_id, class_id, score, x_min, y_min, x_max, y_max] for predictions. Micro averaging pools labels as a single class. The score is -1 when no references exist. This release supports the overall bbox mAP scalar. Masks, crowd or ignore annotations, area summaries and mAR remain pending.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mo stretchy="false">&#x0007C;</mo><mi>C</mi><mo stretchy="false">&#x0007C;</mo><mo stretchy="false">&#x0007C;</mo><mi>I</mi><mo stretchy="false">&#x0007C;</mo><mo stretchy="false">&#x0007C;</mo><mi>R</mi><mo stretchy="false">&#x0007C;</mo></mrow></mfrac><munder><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x02208;</mo><mi>C</mi></mrow></munder><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x02208;</mo><mi>I</mi></mrow></munder><munder><mo>&#x02211;</mo><mrow><mi>r</mi><mo>&#x02208;</mo><mi>R</mi></mrow></munder><msub><mo>max</mo><mrow><mi>s</mi><mo>&#x02265;</mo><mi>r</mi></mrow></msub><msub><mi>p</mi><mrow><mi>c</mi><mo>&#x0002C;</mo><mi>i</mi></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>s</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`mean_average_precision(reference_detections, predicted_detections, *, iou_thresholds=None, rec_thresholds=None, max_detections=100, average='macro')`

```python
reference_detections = [[0, 0, 0, 0, 2, 2], [1, 0, 0, 0, 2, 2]]
predicted_detections = [[0, 0, 0.96, 3, 0, 5, 2], [1, 0, 0.95, 0, 0, 2, 2], [0, 0, 0.94, 0, 0, 2, 2]]
rustscore.mean_average_precision(reference_detections=reference_detections, predicted_detections=predicted_detections)
```

```r
reference_detections <- matrix(c(0, 0, 0, 0, 2, 2, 1, 0, 0, 0, 2, 2), nrow = 2, byrow = TRUE)
predicted_detections <- matrix(c(0, 0, 0.96, 3, 0, 5, 2, 1, 0, 0.95, 0, 0, 2, 2, 0, 0, 0.94, 0, 0, 2, 2), nrow = 3, byrow = TRUE)
rustscore::mean_average_precision(reference_detections = reference_detections, predicted_detections = predicted_detections)
```

Expected result is `0.66666667`.

### panoptic_quality

Each batch element contains [class_id, instance_id] pairs on one or more spatial axes. Merge stuff instances within each image. Match same-class segments at void-adjusted IoU above 0.5. Per-class PQ is the sum of matched IoU values divided by true positives plus half the false positives and false negatives. Average over classes with nonzero denominators, or return NaN if there are none. With return_sq_and_rq, return the three values PQ, SQ and RQ. Per-class output orders sorted thing classes before sorted stuff classes.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">Q</mi></mrow><mi>c</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mrow><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo>&#x0002C;</mo><mi>g</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02208;</mo><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mi>c</mi></msub></mrow></msub><mrow><mi mathvariant="normal">I</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">U</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>p</mi><mo>&#x0002C;</mo><mi>g</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mo stretchy="false">&#x0007C;</mo><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mi>c</mi></msub><mo stretchy="false">&#x0007C;</mo><mo>&#x0002B;</mo><mstyle displaystyle="false" scriptlevel="0"><mfrac><mn>1</mn><mn>2</mn></mfrac></mstyle><mo stretchy="false">&#x0007C;</mo><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mi>c</mi></msub><mo stretchy="false">&#x0007C;</mo><mo>&#x0002B;</mo><mstyle displaystyle="false" scriptlevel="0"><mfrac><mn>1</mn><mn>2</mn></mfrac></mstyle><mo stretchy="false">&#x0007C;</mo><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow><mi>c</mi></msub><mo stretchy="false">&#x0007C;</mo></mrow></mfrac></mrow></math></div>

`panoptic_quality(reference_segments, predicted_segments, *, things=None, stuffs=None, allow_unknown_preds_category=False, return_sq_and_rq=False, return_per_class=False)`

```python
reference_segments = [[[0, 1], [0, 0], [6, 2], [7, 8], [6, 7], [255, 0]]]
predicted_segments = [[[0, 0], [0, 1], [6, 8], [7, 3], [0, 2], [1, 0]]]
things = [0, 1]
stuffs = [6, 7]
rustscore.panoptic_quality(reference_segments=reference_segments, predicted_segments=predicted_segments, things=things, stuffs=stuffs)
```

```r
reference_segments <- list(list(list(0, 1), list(0, 0), list(6, 2), list(7, 8), list(6, 7), list(255, 0)))
predicted_segments <- list(list(list(0, 0), list(0, 1), list(6, 8), list(7, 3), list(0, 2), list(1, 0)))
things <- c(0, 1)
stuffs <- c(6, 7)
rustscore::panoptic_quality(reference_segments = reference_segments, predicted_segments = predicted_segments, things = things, stuffs = stuffs)
```

Expected result is `0.6`.

### modified_panoptic_quality

Use standard panoptic quality for thing classes. For each stuff class, sum void-adjusted IoUs across the batch and divide by the number of reference images containing that class. The per-class mean uses the same eligibility rules as PQ. Inputs are matching batches of [class_id, instance_id] pairs.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msubsup><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">Q</mi></mrow><mi>c</mi><mrow><mi>&#x02020;</mi></mrow></msubsup><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mrow><mi>i</mi><mspace width="0.167em" /><mi>:</mi><mtext>&#x000A0;</mtext><mi>c</mi><mo>&#x02208;</mo><msub><mi>G</mi><mi>i</mi></msub></mrow></msub><mrow><mi mathvariant="normal">I</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">U</mi></mrow><mo stretchy="false">&#x00028;</mo><msub><mi>P</mi><mrow><mi>i</mi><mi>c</mi></mrow></msub><mo>&#x0002C;</mo><msub><mi>G</mi><mrow><mi>i</mi><mi>c</mi></mrow></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><mo stretchy="false">&#x0007C;</mo><mo stretchy="false">&#x0007B;</mo><mi>i</mi><mi>:</mi><mi>c</mi><mo>&#x02208;</mo><msub><mi>G</mi><mi>i</mi></msub><mo stretchy="false">&#x0007D;</mo><mo stretchy="false">&#x0007C;</mo></mrow></mfrac><mspace width="1em" /><mtext>for&#x000A0;stuff&#x000A0;classes</mtext></mrow></math></div>

`modified_panoptic_quality(reference_segments, predicted_segments, *, things=None, stuffs=None, allow_unknown_preds_category=False)`

```python
reference_segments = [[[0, 1], [0, 0], [6, 2], [7, 8], [6, 7], [255, 0]]]
predicted_segments = [[[0, 0], [0, 1], [6, 8], [7, 3], [0, 2], [1, 0]]]
things = [0, 1]
stuffs = [6, 7]
rustscore.modified_panoptic_quality(reference_segments=reference_segments, predicted_segments=predicted_segments, things=things, stuffs=stuffs)
```

```r
reference_segments <- list(list(list(0, 1), list(0, 0), list(6, 2), list(7, 8), list(6, 7), list(255, 0)))
predicted_segments <- list(list(list(0, 0), list(0, 1), list(6, 8), list(7, 3), list(0, 2), list(1, 0)))
things <- c(0, 1)
stuffs <- c(6, 7)
rustscore::modified_panoptic_quality(reference_segments = reference_segments, predicted_segments = predicted_segments, things = things, stuffs = stuffs)
```

Expected result is `0.76666667`.

### torchmetrics_intersection_over_union

Each image is a list of rows holding four box coordinates and an integer class label. Supply aligned image lists. Positive-area boxes accept xyxy, xywh, or cxcywh. Use respect_labels to keep only matches between equal labels. An optional iou_threshold filters pair scores. The result is the mean over eligible pairs, or zero when none qualify. With class_metrics=True, receive parallel lists of score names and values, including per-class means grouped by the reference label. Empty prediction images contribute zero entries. Per-class reports require reference labels when an image has predictions.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>IoU</mo><mo>&#x0003D;</mo><mfrac><mrow><mo stretchy="false">&#x0007C;</mo><mi>A</mi><mo>&#x02229;</mo><mi>B</mi><mo stretchy="false">&#x0007C;</mo></mrow><mrow><mo stretchy="false">&#x0007C;</mo><mi>A</mi><mo>&#x0222A;</mo><mi>B</mi><mo stretchy="false">&#x0007C;</mo></mrow></mfrac></mrow></math></div>

`torchmetrics_intersection_over_union(reference_detections, predicted_detections, *, box_format='xyxy', iou_threshold=None, class_metrics=False, respect_labels=True)`

```python
reference_detections = [[[0, 0, 2, 2, 7]]]
predicted_detections = [[[1, 1, 3, 3, 7], [0, 0, 2, 2, 8]]]
rustscore.torchmetrics_intersection_over_union(reference_detections=reference_detections, predicted_detections=predicted_detections, class_metrics=True)
```

```r
reference_detections <- list(list(list(0, 0, 2, 2, 7)))
predicted_detections <- list(list(list(1, 1, 3, 3, 7), list(0, 0, 2, 2, 8)))
rustscore::torchmetrics_intersection_over_union(reference_detections = reference_detections, predicted_detections = predicted_detections, class_metrics = TRUE)
```

Expected result is `[[iou, iou/cl_7, iou/cl_8], [0.14285714, 0.14285714, 0]]`.

### torchmetrics_generalized_intersection_over_union

Each image is a list of rows holding four box coordinates and an integer class label. Supply aligned image lists. Positive-area boxes accept xyxy, xywh, or cxcywh. Use respect_labels to keep only matches between equal labels. An optional iou_threshold filters pair scores. The result is the mean over eligible pairs, or zero when none qualify. With class_metrics=True, receive parallel lists of score names and values, including per-class means grouped by the reference label. Empty prediction images contribute zero entries. Per-class reports require reference labels when an image has predictions.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>GIoU</mo><mo>&#x0003D;</mo><mo>IoU</mo><mo>&#x02212;</mo><mfrac><mrow><mo stretchy="false">&#x0007C;</mo><mi>C</mi><mi>&#x029F5;</mi><mo stretchy="false">&#x00028;</mo><mi>A</mi><mo>&#x0222A;</mo><mi>B</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007C;</mo></mrow><mrow><mo stretchy="false">&#x0007C;</mo><mi>C</mi><mo stretchy="false">&#x0007C;</mo></mrow></mfrac></mrow></math></div>

`torchmetrics_generalized_intersection_over_union(reference_detections, predicted_detections, *, box_format='xyxy', iou_threshold=None, class_metrics=False, respect_labels=True)`

```python
reference_detections = [[[0, 0, 2, 2, 7]]]
predicted_detections = [[[1, 1, 3, 3, 7], [0, 0, 2, 2, 8]]]
rustscore.torchmetrics_generalized_intersection_over_union(reference_detections=reference_detections, predicted_detections=predicted_detections, class_metrics=True)
```

```r
reference_detections <- list(list(list(0, 0, 2, 2, 7)))
predicted_detections <- list(list(list(1, 1, 3, 3, 7), list(0, 0, 2, 2, 8)))
rustscore::torchmetrics_generalized_intersection_over_union(reference_detections = reference_detections, predicted_detections = predicted_detections, class_metrics = TRUE)
```

Expected result is `[[giou, giou/cl_7, giou/cl_8], [-0.079365079, -0.079365079, 0]]`.

### torchmetrics_distance_intersection_over_union

Each image is a list of rows holding four box coordinates and an integer class label. Supply aligned image lists. Positive-area boxes accept xyxy, xywh, or cxcywh. Use respect_labels to keep only matches between equal labels. An optional iou_threshold filters pair scores. The result is the mean over eligible pairs, or zero when none qualify. With class_metrics=True, receive parallel lists of score names and values, including per-class means grouped by the reference label. Empty prediction images contribute zero entries. Per-class reports require reference labels when an image has predictions.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>DIoU</mo><mo>&#x0003D;</mo><mo>IoU</mo><mo>&#x02212;</mo><mfrac><mrow><mo fence="false" stretchy="false">&#x02016;</mo><msub><mi>c</mi><mi>A</mi></msub><mo>&#x02212;</mo><msub><mi>c</mi><mi>B</mi></msub><msubsup><mo fence="false" stretchy="false">&#x02016;</mo><mn>2</mn><mn>2</mn></msubsup></mrow><mrow><msubsup><mi>d</mi><mi>C</mi><mn>2</mn></msubsup></mrow></mfrac></mrow></math></div>

`torchmetrics_distance_intersection_over_union(reference_detections, predicted_detections, *, box_format='xyxy', iou_threshold=None, class_metrics=False, respect_labels=True)`

```python
reference_detections = [[[0, 0, 2, 2, 7]]]
predicted_detections = [[[1, 1, 3, 3, 7], [0, 0, 2, 2, 8]]]
rustscore.torchmetrics_distance_intersection_over_union(reference_detections=reference_detections, predicted_detections=predicted_detections, class_metrics=True)
```

```r
reference_detections <- list(list(list(0, 0, 2, 2, 7)))
predicted_detections <- list(list(list(1, 1, 3, 3, 7), list(0, 0, 2, 2, 8)))
rustscore::torchmetrics_distance_intersection_over_union(reference_detections = reference_detections, predicted_detections = predicted_detections, class_metrics = TRUE)
```

Expected result is `[[diou, diou/cl_7, diou/cl_8], [0.031746032, 0.031746032, 0]]`.

### torchmetrics_complete_intersection_over_union

Each image is a list of rows holding four box coordinates and an integer class label. Supply aligned image lists. Positive-area boxes accept xyxy, xywh, or cxcywh. Use respect_labels to keep only matches between equal labels. An optional iou_threshold filters pair scores. The result is the mean over eligible pairs, or zero when none qualify. With class_metrics=True, receive parallel lists of score names and values, including per-class means grouped by the reference label. Empty prediction images contribute zero entries. Per-class reports require reference labels when an image has predictions.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>CIoU</mo><mo>&#x0003D;</mo><mo>DIoU</mo><mo>&#x02212;</mo><mfrac><mrow><msup><mi>v</mi><mn>2</mn></msup></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mo>IoU</mo><mo>&#x0002B;</mo><mi>v</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>v</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>4</mn></mrow><mrow><msup><mi>&#x003C0;</mi><mn>2</mn></msup></mrow></mfrac><msup><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mi>arctan</mi><mfrac><mrow><msub><mi>w</mi><mi>A</mi></msub></mrow><mrow><msub><mi>h</mi><mi>A</mi></msub></mrow></mfrac><mo>&#x02212;</mo><mi>arctan</mi><mfrac><mrow><msub><mi>w</mi><mi>B</mi></msub></mrow><mrow><msub><mi>h</mi><mi>B</mi></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mn>2</mn></msup></mrow></math></div>

`torchmetrics_complete_intersection_over_union(reference_detections, predicted_detections, *, box_format='xyxy', iou_threshold=None, class_metrics=False, respect_labels=True)`

```python
reference_detections = [[[0, 0, 2, 2, 7]]]
predicted_detections = [[[1, 1, 3, 3, 7], [0, 0, 2, 2, 8]]]
rustscore.torchmetrics_complete_intersection_over_union(reference_detections=reference_detections, predicted_detections=predicted_detections, class_metrics=True)
```

```r
reference_detections <- list(list(list(0, 0, 2, 2, 7)))
predicted_detections <- list(list(list(1, 1, 3, 3, 7), list(0, 0, 2, 2, 8)))
rustscore::torchmetrics_complete_intersection_over_union(reference_detections = reference_detections, predicted_detections = predicted_detections, class_metrics = TRUE)
```

Expected result is `[[ciou, ciou/cl_7, ciou/cl_8], [0.031746032, 0.031746032, 0]]`.

### coco_detection_report

Use aligned image lists. A reference record contains the box or binary mask, class ID, an optional crowd flag, and an optional reference area. A prediction record contains the box or mask, class ID, and confidence score. COCO matches predictions in confidence order. Crowd regions may absorb multiple detections and use intersection divided by prediction area. Average interpolated precision and recall over IoU thresholds. Results include all-size, small, medium, and large ranges and optionally one result per class. Detections on images without references still count as false positives when evaluated in a class with reference objects. Output contains parallel lists of names and values. Each call evaluates either bbox or segm summaries. The overall map uses the COCO maxDets=100 convention.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>mAP</mo><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mo stretchy="false">&#x0007C;</mo><mi mathvariant="script">T</mi><mo stretchy="false">&#x0007C;</mo><mspace width="0.167em" /><mo stretchy="false">&#x0007C;</mo><mi mathvariant="script">C</mi><mo stretchy="false">&#x0007C;</mo><mspace width="0.167em" /><mo stretchy="false">&#x0007C;</mo><mi mathvariant="script">R</mi><mo stretchy="false">&#x0007C;</mo></mrow></mfrac><munder><mo>&#x02211;</mo><mrow><mi>t</mi><mo>&#x02208;</mo><mi mathvariant="script">T</mi></mrow></munder><munder><mo>&#x02211;</mo><mrow><mi>c</mi><mo>&#x02208;</mo><mi mathvariant="script">C</mi></mrow></munder><munder><mo>&#x02211;</mo><mrow><mi>r</mi><mo>&#x02208;</mo><mi mathvariant="script">R</mi></mrow></munder><msub><mo>max</mo><mrow><msup><mi>r</mi><mi>&#x02032;</mi></msup><mo>&#x02265;</mo><mi>r</mi></mrow></msub><msub><mo>Precision</mo><mrow><mi>t</mi><mo>&#x0002C;</mo><mi>c</mi></mrow></msub><mo stretchy="false">&#x00028;</mo><msup><mi>r</mi><mi>&#x02032;</mi></msup><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`coco_detection_report(reference_instances, predicted_instances, *, iou_type='bbox', box_format='xyxy', iou_thresholds=None, rec_thresholds=None, max_detection_thresholds=None, average='macro', class_metrics=False)`

```python
reference_instances = [[[[0, 0, 20, 20], 1, False, 400]]]
predicted_instances = [[[[0, 0, 20, 20], 1, 0.9]]]
rustscore.coco_detection_report(reference_instances=reference_instances, predicted_instances=predicted_instances, class_metrics=True)
```

```r
reference_instances <- list(list(list(list(0, 0, 20, 20), 1, FALSE, 400)))
predicted_instances <- list(list(list(list(0, 0, 20, 20), 1, 0.9)))
rustscore::coco_detection_report(reference_instances = reference_instances, predicted_instances = predicted_instances, class_metrics = TRUE)
```

Expected result is `[[map, map_50, map_75, map_small, map_medium, map_large, mar_1, mar_10, mar_100, mar_small, mar_medium, mar_large, map_per_class, mar_100_per_class, classes], [1, 1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1, [1], [1], [1]]]`.

## Shape comparison

### procrustes_disparity

Center and normalize equally shaped point clouds, then fit an orthogonal transformation and a scale. Pass a points-by-coordinates matrix or a batch of matrices. Each point cloud must contain two distinct points. This interface returns only the disparity.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>D</mi><mo stretchy="false">&#x00028;</mo><mi>A</mi><mo>&#x0002C;</mo><mi>B</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msub><mo>min</mo><mrow><mi>s</mi><mo>&#x0002C;</mo><mi>Q</mi><mi>:</mi><msup><mi>Q</mi><mo>&#x022A4;</mo></msup><mi>Q</mi><mo>&#x0003D;</mo><mi>I</mi></mrow></msub><mo>&#x02016;</mo><mover><mi>A</mi><mo>&#x0005E;</mo></mover><mo>&#x02212;</mo><mi>s</mi><mover><mi>B</mi><mo>&#x0005E;</mo></mover><mi>Q</mi><msubsup><mo>&#x02016;</mo><mi>F</mi><mn>2</mn></msubsup></mrow></math></div>

`procrustes_disparity(reference_points, predicted_points)`

```python
reference_points = [[0, 0], [2, 0], [1, 1]]
predicted_points = [[0, 0], [2, 0], [1, 2]]
rustscore.procrustes_disparity(reference_points=reference_points, predicted_points=predicted_points)
```

```r
reference_points <- matrix(c(0, 0, 2, 0, 1, 1), nrow = 3, byrow = TRUE)
predicted_points <- matrix(c(0, 0, 2, 0, 1, 2), nrow = 3, byrow = TRUE)
rustscore::procrustes_disparity(reference_points = reference_points, predicted_points = predicted_points)
```

Expected result is `0.10714286`.

### torchmetrics_procrustes_disparity

Accepts equally shaped batch × points × coordinates arrays. Center each cloud and divide by its Frobenius norm. Form the cross-product of the standardized reference and prediction and take its singular value decomposition. Sum the singular values to obtain the scale, and multiply the left and transposed right singular vectors to obtain the rotation. Transform the standardized prediction by multiplying it by the transposed rotation and by the scale. Return the squared residual for each sample. Set return_all=True to obtain disparities, a batch-by-one scale matrix and a batch of rotation matrices. Reflections are allowed. Rank-deficient inputs can have multiple valid rotations. Following TorchMetrics 1.9.0, even with return_all=False a zero-spread cloud or failed decomposition returns a triple with scalar zero disparity, a vector of ones and a single identity matrix.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msup><mi>X</mi><mrow><mi mathvariant="sans-serif">T</mi></mrow></msup><mi>Y</mi><mo>&#x0003D;</mo><mi>U</mi><mi>&#x003A3;</mi><msup><mi>V</mi><mrow><mi mathvariant="sans-serif">T</mi></mrow></msup><mo>&#x0002C;</mo><mspace width="2em" /><mi>R</mi><mo>&#x0003D;</mo><mi>U</mi><msup><mi>V</mi><mrow><mi mathvariant="sans-serif">T</mi></mrow></msup><mo>&#x0002C;</mo><mspace width="2em" /><mi>s</mi><mo>&#x0003D;</mo><mo>tr</mo><mo stretchy="false">&#x00028;</mo><mi>&#x003A3;</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="2em" /><mi>D</mi><mo>&#x0003D;</mo><mo>&#x02016;</mo><mi>X</mi><mo>&#x02212;</mo><mi>s</mi><mi>Y</mi><msup><mi>R</mi><mrow><mi mathvariant="sans-serif">T</mi></mrow></msup><msubsup><mo>&#x02016;</mo><mi>F</mi><mn>2</mn></msubsup></mrow></math></div>

`torchmetrics_procrustes_disparity(reference_points, predicted_points, *, return_all=False)`

```python
reference_points = [[[0, 0], [2, 0], [1, 1], [-1, 2]]]
predicted_points = [[[-1, 3], [0, 5], [-0.2, 4], [-5, 3]]]
rustscore.torchmetrics_procrustes_disparity(reference_points=reference_points, predicted_points=predicted_points, return_all=True)
```

```r
reference_points <- list(list(list(0, 0), list(2, 0), list(1, 1), list(-1, 2)))
predicted_points <- list(list(list(-1, 3), list(0, 5), list(-0.2, 4), list(-5, 3)))
rustscore::torchmetrics_procrustes_disparity(reference_points = reference_points, predicted_points = predicted_points, return_all = TRUE)
```

Expected result is `[[0.1515019], [[0.92113957]], [[[0.59213544, 0.80583846], [-0.80583846, 0.59213544]]]]`.

## Pairwise distances and kernels

### euclidean_distances

Square root of the sum of squared coordinate differences. Set squared to return the sum.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>D</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><msqrt><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>d</mi></mrow></msubsup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x02212;</mo><msub><mi>y</mi><mrow><mi>j</mi><mi>k</mi></mrow></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></msqrt><mo>&#x0003D;</mo><mo>&#x02016;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>j</mi></msub><msub><mo>&#x02016;</mo><mn>2</mn></msub></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mtable><mtr><mtd columnalign="right"><msub><mi>D</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><msqrt><mrow><mfrac><mrow><mi>d</mi></mrow><mrow><mo stretchy="false">&#x0007C;</mo><msub><mi>S</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo stretchy="false">&#x0007C;</mo></mrow></mfrac><msub><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x02208;</mo><msub><mi>S</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mrow></msub><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x02212;</mo><msub><mi>y</mi><mrow><mi>j</mi><mi>k</mi></mrow></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></msqrt><mo>&#x0002C;</mo></mtd></mtr><mtr><mtd columnalign="right"><msub><mi>S</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><mo stretchy="false">&#x0007B;</mo><mi>k</mi><mi>:</mi><msub><mi>x</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x0002C;</mo><msub><mi>y</mi><mrow><mi>j</mi><mi>k</mi></mrow></msub><mtext>&#x000A0;</mtext><mtext>both&#x000A0;observed</mtext><mo stretchy="false">&#x0007D;</mo><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>D</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mrow><mi mathvariant="normal">N</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">N</mi></mrow><mtext>&#x000A0;</mtext><mtext>if&#x000A0;</mtext><msub><mi>S</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mo>&#x02205;</mo><mo>&#x0002E;</mo></mtd></mtr></mtable></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mtable><mtr><mtd columnalign="right"><mi>D</mi></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><mn>2</mn><mo /><mrow><mi>a</mi><mi>t</mi><mi>a</mi><mi>n</mi><mn>2</mn></mrow><mo stretchy="false">&#x00028;</mo><msqrt><mrow><mi>a</mi></mrow></msqrt><mo>&#x0002C;</mo><msqrt><mrow><mn>1</mn><mo>&#x02212;</mo><mi>a</mi></mrow></msqrt><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo></mtd></mtr><mtr><mtd columnalign="right"><mi>a</mi></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><msub><mo>clip</mo><mrow><mo stretchy="false">[</mo><mn>0</mn><mo>&#x0002C;</mo><mn>1</mn><mo stretchy="false">]</mo></mrow></msub><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><msup><mi>sin</mi><mn>2</mn></msup><mfrac><mrow><msub><mi>&#x003D5;</mi><mn>2</mn></msub><mo>&#x02212;</mo><msub><mi>&#x003D5;</mi><mn>1</mn></msub></mrow><mrow><mn>2</mn></mrow></mfrac><mo>&#x0002B;</mo><mi>cos</mi><msub><mi>&#x003D5;</mi><mn>1</mn></msub><mi>cos</mi><msub><mi>&#x003D5;</mi><mn>2</mn></msub><msup><mi>sin</mi><mn>2</mn></msup><mfrac><mrow><msub><mi>&#x003BB;</mi><mn>2</mn></msub><mo>&#x02212;</mo><msub><mi>&#x003BB;</mi><mn>1</mn></msub></mrow><mrow><mn>2</mn></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo>&#x0002E;</mo></mtd></mtr></mtable></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>D</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>d</mi></mrow></munderover><mo stretchy="false">&#x0007C;</mo><msub><mi>x</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x02212;</mo><msub><mi>y</mi><mrow><mi>j</mi><mi>k</mi></mrow></msub><mo stretchy="false">&#x0007C;</mo><mo>&#x0003D;</mo><mo>&#x02016;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>j</mi></msub><msub><mo>&#x02016;</mo><mn>1</mn></msub></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mtable><mtr><mtd columnalign="right"><msub><mi>S</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><mi>&#x027E8;</mi><msub><mover><mrow><mi>x</mi></mrow><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mover><mrow><mi>y</mi></mrow><mo>&#x0005E;</mo></mover><mi>j</mi></msub><mi>&#x027E9;</mi><mo>&#x0002C;</mo></mtd></mtr><mtr><mtd columnalign="right"><mover><mrow><mi>v</mi></mrow><mo>&#x0005E;</mo></mover></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x0007B;</mo><mtable><mtr><mtd columnalign="left"><mi>v</mi><mo>&#x0002F;</mo><mo>&#x02016;</mo><mi>v</mi><msub><mo>&#x02016;</mo><mn>2</mn></msub><mo>&#x0002C;</mo></mtd><mtd columnalign="left"><mo>&#x02016;</mo><mi>v</mi><msub><mo>&#x02016;</mo><mn>2</mn></msub><mo>&#x02265;</mo><mn>10</mn><msub><mi>&#x003B5;</mi><mrow><mn>64</mn></mrow></msub><mo>&#x0002C;</mo></mtd></mtr><mtr><mtd columnalign="left"><mi>v</mi><mo>&#x0002C;</mo></mtd><mtd columnalign="left"><mtext>otherwise</mtext><mo>&#x0002E;</mo></mtd></mtr></mtable></mrow></mtd></mtr></mtable></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mtable><mtr><mtd columnalign="right"><msub><mi>D</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><msub><mo>clip</mo><mrow><mo stretchy="false">[</mo><mn>0</mn><mo>&#x0002C;</mo><mn>2</mn><mo stretchy="false">]</mo></mrow></msub><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><msub><mi>S</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>S</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mo /><mrow><mi>c</mi><mi>o</mi><mi>s</mi><mi>i</mi><mi>n</mi><mi>e</mi><mi>&#x0005F;</mi><mi>s</mi><mi>i</mi><mi>m</mi><mi>i</mi><mi>l</mi><mi>a</mi><mi>r</mi><mi>i</mi><mi>t</mi><mi>y</mi></mrow><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>y</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo></mtd></mtr><mtr><mtd columnalign="right"><msub><mi>D</mi><mrow><mi>i</mi><mi>i</mi></mrow></msub></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><mn>0</mn><mspace width="1em" /><mtext>when&#x000A0;</mtext><mi>Y</mi><mtext>&#x000A0;is&#x000A0;omitted</mtext><mo>&#x0002E;</mo></mtd></mtr></mtable></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>K</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mi>&#x027E8;</mi><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>y</mi><mi>j</mi></msub><mi>&#x027E9;</mi><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>d</mi></mrow></munderover><msub><mi>x</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><msub><mi>y</mi><mrow><mi>j</mi><mi>k</mi></mrow></msub></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mtable><mtr><mtd columnalign="right"><msub><mi>K</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mi>&#x003B3;</mi><mi>&#x027E8;</mi><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>y</mi><mi>j</mi></msub><mi>&#x027E9;</mi><mo>&#x0002B;</mo><msub><mi>c</mi><mn>0</mn></msub><msup><mo stretchy="false">&#x00029;</mo><mi>p</mi></msup><mo>&#x0002C;</mo></mtd></mtr><mtr><mtd columnalign="right"><mo stretchy="false">&#x00028;</mo><mi>&#x003B3;</mi><mo>&#x0002C;</mo><msub><mi>c</mi><mn>0</mn></msub><mo>&#x0002C;</mo><mi>p</mi><msub><mo stretchy="false">&#x00029;</mo><mrow><mrow><mi mathvariant="normal">d</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">t</mi></mrow></mrow></msub></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002F;</mo><mi>d</mi><mo>&#x0002C;</mo><mn>1</mn><mo>&#x0002C;</mo><mn>3</mn><mo stretchy="false">&#x00029;</mo><mo>&#x0002E;</mo></mtd></mtr></mtable></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>K</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mi>tanh</mi><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mi>&#x003B3;</mi><mi>&#x027E8;</mi><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>y</mi><mi>j</mi></msub><mi>&#x027E9;</mi><mo>&#x0002B;</mo><msub><mi>c</mi><mn>0</mn></msub><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo>&#x0002C;</mo><mspace width="1em" /><mo stretchy="false">&#x00028;</mo><mi>&#x003B3;</mi><mo>&#x0002C;</mo><msub><mi>c</mi><mn>0</mn></msub><msub><mo stretchy="false">&#x00029;</mo><mrow><mrow><mi mathvariant="normal">d</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">t</mi></mrow></mrow></msub><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002F;</mo><mi>d</mi><mo>&#x0002C;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>K</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mi>exp</mi><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mo>&#x02212;</mo><mi>&#x003B3;</mi><mo>&#x02016;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>j</mi></msub><msubsup><mo>&#x02016;</mo><mn>2</mn><mn>2</mn></msubsup><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo>&#x0002C;</mo><mspace width="1em" /><mi>&#x003B3;</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002F;</mo><mi>d</mi><mtext>&#x000A0;</mtext><mtext>by&#x000A0;default</mtext></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>K</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mi>exp</mi><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mo>&#x02212;</mo><mi>&#x003B3;</mi><mo>&#x02016;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>j</mi></msub><msub><mo>&#x02016;</mo><mn>1</mn></msub><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo>&#x0002C;</mo><mspace width="1em" /><mi>&#x003B3;</mi><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002F;</mo><mi>d</mi><mtext>&#x000A0;</mtext><mtext>by&#x000A0;default</mtext></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>K</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mo>&#x02212;</mo><munder><mo>&#x02211;</mo><mrow><mi>k</mi><mi>:</mi><msub><mi>x</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x0002B;</mo><msub><mi>y</mi><mrow><mi>j</mi><mi>k</mi></mrow></msub><mo>&#x0003E;</mo><mn>0</mn></mrow></munder><mfrac><mrow><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x02212;</mo><msub><mi>y</mi><mrow><mi>j</mi><mi>k</mi></mrow></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow><mrow><msub><mi>x</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x0002B;</mo><msub><mi>y</mi><mrow><mi>j</mi><mi>k</mi></mrow></msub></mrow></mfrac></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>K</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mi>exp</mi><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mo>&#x02212;</mo><mi>&#x003B3;</mi><msub><mo>&#x02211;</mo><mrow><mi>k</mi><mi>:</mi><msub><mi>x</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x0002B;</mo><msub><mi>y</mi><mrow><mi>j</mi><mi>k</mi></mrow></msub><mo>&#x0003E;</mo><mn>0</mn></mrow></msub><mfrac><mrow><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x02212;</mo><msub><mi>y</mi><mrow><mi>j</mi><mi>k</mi></mrow></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow><mrow><msub><mi>x</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x0002B;</mo><msub><mi>y</mi><mrow><mi>j</mi><mi>k</mi></mrow></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo>&#x0002C;</mo><mspace width="1em" /><mi>&#x003B3;</mi><mo>&#x0003D;</mo><mn>1</mn><mtext>&#x000A0;</mtext><mtext>by&#x000A0;default</mtext></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>D</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msqrt><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>d</mi></mrow></msubsup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x02212;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></msqrt><mo>&#x0003D;</mo><mo>&#x02016;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>i</mi></msub><msub><mo>&#x02016;</mo><mn>2</mn></msub></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>D</mi><mi>i</mi></msub><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>d</mi></mrow></munderover><mo stretchy="false">&#x0007C;</mo><msub><mi>x</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo>&#x02212;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo stretchy="false">&#x0007C;</mo><mo>&#x0003D;</mo><mo>&#x02016;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>i</mi></msub><msub><mo>&#x02016;</mo><mn>1</mn></msub></mrow></math></div>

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

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mtable><mtr><mtd columnalign="right"><msub><mi>D</mi><mi>i</mi></msub></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><mstyle displaystyle="false" scriptlevel="0"><mfrac><mn>1</mn><mn>2</mn></mfrac></mstyle><mo>&#x02016;</mo><msub><mover><mrow><mi>x</mi></mrow><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover><mrow><mi>y</mi></mrow><mo>&#x0005E;</mo></mover><mi>i</mi></msub><msubsup><mo>&#x02016;</mo><mn>2</mn><mn>2</mn></msubsup><mo>&#x0002C;</mo></mtd></mtr><mtr><mtd columnalign="right"><mover><mrow><mi>v</mi></mrow><mo>&#x0005E;</mo></mover></mtd><mtd columnalign="left"><mo>&#x0003D;</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x0007B;</mo><mtable><mtr><mtd columnalign="left"><mi>v</mi><mo>&#x0002F;</mo><mo>&#x02016;</mo><mi>v</mi><msub><mo>&#x02016;</mo><mn>2</mn></msub><mo>&#x0002C;</mo></mtd><mtd columnalign="left"><mo>&#x02016;</mo><mi>v</mi><msub><mo>&#x02016;</mo><mn>2</mn></msub><mo>&#x02265;</mo><mn>10</mn><msub><mi>&#x003B5;</mi><mrow><mn>64</mn></mrow></msub><mo>&#x0002C;</mo></mtd></mtr><mtr><mtd columnalign="left"><mi>v</mi><mo>&#x0002C;</mo></mtd><mtd columnalign="left"><mtext>otherwise</mtext><mo>&#x0002E;</mo></mtd></mtr></mtable></mrow></mtd></mtr></mtable></mrow></math></div>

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

### pairwise_cosine_similarity

Take the dot product of L2-normalized rows. Zero-norm rows yield NaN unless the entry is masked by zero_diagonal. Omit y to compare x with itself. By default the diagonal is set to zero only when y is omitted. Set reduction to sum or mean to aggregate along columns.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>s</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>d</mi></msub><msub><mi>x</mi><mi>d</mi></msub><msub><mi>y</mi><mi>d</mi></msub></mrow><mrow><msqrt><mrow><msub><mo>&#x02211;</mo><mi>d</mi></msub><msubsup><mi>x</mi><mi>d</mi><mn>2</mn></msubsup></mrow></msqrt><msqrt><mrow><msub><mo>&#x02211;</mo><mi>d</mi></msub><msubsup><mi>y</mi><mi>d</mi><mn>2</mn></msubsup></mrow></msqrt></mrow></mfrac></mrow></math></div>

`pairwise_cosine_similarity(x, y=None, *, reduction=None, zero_diagonal=None)`

```python
x = [[0, 1], [1, 0]]
y = [[3, 4], [4, 3], [0, 2]]
rustscore.pairwise_cosine_similarity(x=x, y=y, reduction='sum')
```

```r
x <- matrix(c(0, 1, 1, 0), nrow = 2, byrow = TRUE)
y <- matrix(c(3, 4, 4, 3, 0, 2), nrow = 3, byrow = TRUE)
rustscore::pairwise_cosine_similarity(x = x, y = y, reduction = "sum")
```

Expected result is `[2.4, 1.4]`.

### pairwise_euclidean_distance

Calculate the L2 norm of each difference between input rows. Omit y to compare x with itself. By default the diagonal is set to zero only when y is omitted. Set reduction to sum or mean to aggregate along columns.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>d</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msqrt><mrow><msub><mo>&#x02211;</mo><mi>d</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>d</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>d</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></msqrt></mrow></math></div>

`pairwise_euclidean_distance(x, y=None, *, reduction=None, zero_diagonal=None)`

```python
x = [[0, 0], [3, 4]]
y = None
rustscore.pairwise_euclidean_distance(x=x, y=y)
```

```r
x <- matrix(c(0, 0, 3, 4), nrow = 2, byrow = TRUE)
y <- NULL
rustscore::pairwise_euclidean_distance(x = x, y = y)
```

Expected result is `[[0, 5], [5, 0]]`.

### pairwise_linear_similarity

Take the dot product of each pair of rows. Omit y to compare x with itself. By default the diagonal is set to zero only when y is omitted. Set reduction to sum or mean to aggregate along columns.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>s</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>d</mi></munder><msub><mi>x</mi><mi>d</mi></msub><msub><mi>y</mi><mi>d</mi></msub></mrow></math></div>

`pairwise_linear_similarity(x, y=None, *, reduction=None, zero_diagonal=None)`

```python
x = [[1], [2]]
y = [[3], [4], [5]]
rustscore.pairwise_linear_similarity(x=x, y=y, zero_diagonal=True, reduction='sum')
```

```r
x <- matrix(c(1, 2), nrow = 2, byrow = TRUE)
y <- matrix(c(3, 4, 5), nrow = 3, byrow = TRUE)
rustscore::pairwise_linear_similarity(x = x, y = y, zero_diagonal = TRUE, reduction = "sum")
```

Expected result is `[9, 16]`.

### pairwise_manhattan_distance

Sum the absolute coordinate differences for each pair of rows. Omit y to compare x with itself. By default the diagonal is set to zero only when y is omitted. Set reduction to sum or mean to aggregate along columns.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>d</mi><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>d</mi></munder><mo>&#x0007C;</mo><msub><mi>x</mi><mi>d</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>d</mi></msub><mo>&#x0007C;</mo></mrow></math></div>

`pairwise_manhattan_distance(x, y=None, *, reduction=None, zero_diagonal=None)`

```python
x = [[0, 0], [3, 4]]
y = [[0, 1], [1, 0], [1, 1]]
rustscore.pairwise_manhattan_distance(x=x, y=y, reduction='mean')
```

```r
x <- matrix(c(0, 0, 3, 4), nrow = 2, byrow = TRUE)
y <- matrix(c(0, 1, 1, 0, 1, 1), nrow = 3, byrow = TRUE)
rustscore::pairwise_manhattan_distance(x = x, y = y, reduction = "mean")
```

Expected result is `[1.3333333, 5.6666667]`.

### pairwise_minkowski_distance

Take the Lp norm of each pair of row differences. The exponent must be finite and at least 1. Omit y to compare x with itself. By default the diagonal is set to zero only when y is omitted. Set reduction to sum or mean to aggregate along columns.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>d</mi><mi>p</mi></msub><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msup><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><msub><mo>&#x02211;</mo><mi>d</mi></msub><mo>&#x0007C;</mo><msub><mi>x</mi><mi>d</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>d</mi></msub><msup><mo>&#x0007C;</mo><mi>p</mi></msup><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mrow><mn>1</mn><mo>&#x0002F;</mo><mi>p</mi></mrow></msup></mrow></math></div>

`pairwise_minkowski_distance(x, y=None, *, exponent=2, reduction=None, zero_diagonal=None)`

```python
x = [[-1, 2], [0, 0]]
y = [[1, 1], [0, 1]]
rustscore.pairwise_minkowski_distance(x=x, y=y, exponent=3)
```

```r
x <- matrix(c(-1, 2, 0, 0), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 1, 0, 1), nrow = 2, byrow = TRUE)
rustscore::pairwise_minkowski_distance(x = x, y = y, exponent = 3)
```

Expected result is `[[2.0800838, 1.259921], [1.259921, 1]]`.

### pairwise_distances

Compute a distance for each pair of rows. Omit y for self-comparisons. A precomputed input must be a nonnegative matrix with one column per candidate. Dense float64 distances for euclidean/l2, sqeuclidean, manhattan/cityblock/l1, cosine, haversine, nan_euclidean, minkowski, chebyshev, hamming, and canberra. Supply squared, missing_values, or p directly where applicable.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>D</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mi>d</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>y</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`pairwise_distances(x, y=None, *, metric='euclidean', squared=None, missing_values=None, p=None)`

```python
x = [[0, 0], [3, 4]]
y = [[0, 4], [6, 8]]
rustscore.pairwise_distances(x=x, y=y, metric='chebyshev')
```

```r
x <- matrix(c(0, 0, 3, 4), nrow = 2, byrow = TRUE)
y <- matrix(c(0, 4, 6, 8), nrow = 2, byrow = TRUE)
rustscore::pairwise_distances(x = x, y = y, metric = "chebyshev")
```

Expected result is `[[4, 8], [3, 4]]`.

### pairwise_kernels

Compute a kernel value for each pair of rows. Supports linear, polynomial/poly, sigmoid, rbf, laplacian, cosine, additive_chi2, chi2, and precomputed. Omit y for self-comparisons. Set filter_params to ignore parameters the selected kernel does not accept. gamma, degree, and coef0 accept finite numbers.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>K</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mi>k</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>y</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`pairwise_kernels(x, y=None, *, metric='linear', filter_params=False, gamma=None, degree=None, coef0=None, dense_output=None)`

```python
x = [[0], [2]]
y = [[1], [4]]
rustscore.pairwise_kernels(x=x, y=y, metric='rbf', gamma=0.5)
```

```r
x <- matrix(c(0, 2), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 4), nrow = 2, byrow = TRUE)
rustscore::pairwise_kernels(x = x, y = y, metric = "rbf", gamma = 0.5)
```

Expected result is `[[0.60653066, 0.00033546263], [0.60653066, 0.13533528]]`.

### paired_distances

Compute one distance per pair of corresponding rows using euclidean/l2, manhattan/cityblock/l1, or cosine. Paired cosine uses half the squared Euclidean distance between normalized rows.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>d</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mi>d</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`paired_distances(x, y, *, metric='euclidean')`

```python
x = [[0, 0], [1, 1]]
y = [[1, 0], [1, -1]]
rustscore.paired_distances(x=x, y=y, metric='cosine')
```

```r
x <- matrix(c(0, 0, 1, 1), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 0, 1, -1), nrow = 2, byrow = TRUE)
rustscore::paired_distances(x = x, y = y, metric = "cosine")
```

Expected result is `[0.5, 1]`.

### pairwise_distances_argmin

Use axis 1 to search y for each x row, or axis 0 to search x for each y row. Indices are zero-based. Dense float64 distances for euclidean/l2, sqeuclidean, manhattan/cityblock/l1, cosine, haversine, nan_euclidean, minkowski, chebyshev, hamming, and canberra. Supply squared, missing_values, or p directly where applicable.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>j</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mo /><mo>&#x0002A;</mo><msub><mrow><mi>a</mi><mi>r</mi><mi>g</mi><mspace width="0.167em" /><mi>m</mi><mi>i</mi><mi>n</mi></mrow><mrow><mi>j</mi></mrow></msub><mi>d</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>y</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`pairwise_distances_argmin(x, y, *, axis=1, metric='euclidean', squared=None, missing_values=None, p=None)`

```python
x = [[0], [7]]
y = [[1], [3], [6]]
rustscore.pairwise_distances_argmin(x=x, y=y)
```

```r
x <- matrix(c(0, 7), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 3, 6), nrow = 3, byrow = TRUE)
rustscore::pairwise_distances_argmin(x = x, y = y)
```

Expected result is `[0, 2]`.

### pairwise_distances_argmin_min

Use axis 1 to search y for each x row, or axis 0 to search x for each y row. Indices are zero-based. Dense float64 distances for euclidean/l2, sqeuclidean, manhattan/cityblock/l1, cosine, haversine, nan_euclidean, minkowski, chebyshev, hamming, and canberra. Supply squared, missing_values, or p directly where applicable. Return two vectors in a list, indices followed by minimum distances.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo stretchy="false">&#x00028;</mo><msub><mi>j</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>m</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mo /><mo>&#x0002A;</mo><msub><mrow><mi>a</mi><mi>r</mi><mi>g</mi><mspace width="0.167em" /><mi>m</mi><mi>i</mi><mi>n</mi></mrow><mrow><mi>j</mi></mrow></msub><mi>d</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>y</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mtext>&#x000A0;</mtext><msub><mo>min</mo><mi>j</mi></msub><mi>d</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>y</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`pairwise_distances_argmin_min(x, y, *, axis=1, metric='euclidean', squared=None, missing_values=None, p=None)`

```python
x = [[0], [2]]
y = [[1], [3], [6]]
rustscore.pairwise_distances_argmin_min(x=x, y=y, axis=0)
```

```r
x <- matrix(c(0, 2), nrow = 2, byrow = TRUE)
y <- matrix(c(1, 3, 6), nrow = 3, byrow = TRUE)
rustscore::pairwise_distances_argmin_min(x = x, y = y, axis = 0)
```

Expected result is `[[0, 1, 1], [1, 1, 4]]`.

## Forecasting

### mase

Divide forecast mean absolute error by the in-sample seasonal naïve mean absolute error. Training values are z and m is the seasonal period.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>MASE</mo><mo>&#x0003D;</mo><mfrac><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></msubsup><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mover><mrow><mi>y</mi></mrow><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo></mrow><mrow><mo>max</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mi>&#x003B5;</mi><mo>&#x0002C;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>T</mi><mo>&#x02212;</mo><mi>m</mi></mrow></mfrac><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mi>m</mi><mo>&#x0002B;</mo><mn>1</mn></mrow><mrow><mi>T</mi></mrow></msubsup><mo stretchy="false">&#x0007C;</mo><msub><mi>z</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>z</mi><mrow><mi>i</mi><mo>&#x02212;</mo><mi>m</mi></mrow></msub><mo stretchy="false">&#x0007C;</mo><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></mfrac></mrow></math></div>

`mase(y_true, y_pred, *, training, periodicity=1, sample_weights=None, multioutput='uniform_average')`

Aliases include `mean_absolute_scaled_error`.

```python
y_true = [8, 9]
y_pred = [7, 11]
training = [1, 3, 5, 7]
rustscore.mase(y_true=y_true, y_pred=y_pred, training=training)
```

```r
y_true <- c(8, 9)
y_pred <- c(7, 11)
training <- c(1, 3, 5, 7)
rustscore::mase(y_true = y_true, y_pred = y_pred, training = training)
```

Expected result is `0.75`.

### weighted_interval_score

For each observation, take twice the mean pinball loss over its forecast quantiles. Optional case weights aggregate observations.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>WIS</mo><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn></mrow><mrow><mi>n</mi><mi>K</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><munderover><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>K</mi></mrow></munderover><mo>max</mo><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">(</mo><msub><mi>&#x003C4;</mi><mi>k</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>q</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mo stretchy="false">&#x00028;</mo><msub><mi>&#x003C4;</mi><mi>k</mi></msub><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>q</mi><mrow><mi>i</mi><mi>k</mi></mrow></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">)</mo></mrow></math></div>

`weighted_interval_score(y_true, y_pred, *, quantile_levels=None, estimate_quantile_levels=None, quantile_estimate_nas='impute', na_rm=False, case_weights=None)`

```python
y_true = [2, 6]
y_pred = [[1, 2, 3], [2, 4, 6]]
quantile_levels = [0.25, 0.5, 0.75]
rustscore.weighted_interval_score(y_true=y_true, y_pred=y_pred, quantile_levels=quantile_levels)
```

```r
y_true <- c(2, 6)
y_pred <- matrix(c(1, 2, 3, 2, 4, 6), nrow = 2, byrow = TRUE)
quantile_levels <- c(0.25, 0.5, 0.75)
rustscore::weighted_interval_score(y_true = y_true, y_pred = y_pred, quantile_levels = quantile_levels)
```

Expected result is `0.83333333`.

### mean_directional_accuracy

Compare each observation and forecast with the previous observed value. Award reward when their signs agree and penalty otherwise, and average the resulting values. A flat observation matches a flat forecast, following fabletools.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">D</mi><mi mathvariant="normal">A</mi></mrow><mo>&#x0003D;</mo><mi>b</mi><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><mi>a</mi><mo>&#x02212;</mo><mi>b</mi><mo stretchy="false">&#x00029;</mo><mspace width="0.167em" /><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi><mo>&#x02212;</mo><mn>1</mn></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>t</mi><mo>&#x0003D;</mo><mn>2</mn></mrow><mi>n</mi></munderover><mrow><mn mathvariant="double-struck">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><mo>sgn</mo><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>t</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mrow><mi>t</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mo>sgn</mo><mo stretchy="false">&#x00028;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>t</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mrow><mi>t</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`mean_directional_accuracy(y_true, y_pred, *, reward=1, penalty=0)`

Aliases include `mda`.

```python
y_true = [2, 4, 4, 1]
y_pred = [0, 3, 3, 2]
rustscore.mean_directional_accuracy(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(2, 4, 4, 1)
y_pred <- c(0, 3, 3, 2)
rustscore::mean_directional_accuracy(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.66666667`.

### mean_directional_value

Average the absolute observed change, with a positive sign when forecast and observation move in the same direction relative to the previous observation and a negative sign otherwise, following fabletools.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">D</mi><mi mathvariant="normal">V</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi><mo>&#x02212;</mo><mn>1</mn></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>t</mi><mo>&#x0003D;</mo><mn>2</mn></mrow><mi>n</mi></munderover><mo stretchy="false">&#x0007C;</mo><msub><mi>y</mi><mi>t</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mrow><mi>t</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x0007C;</mo><mspace width="0.278em" /><msub><mi>s</mi><mi>t</mi></msub></mrow></math></div>

`mean_directional_value(y_true, y_pred)`

Aliases include `mdv`.

```python
y_true = [2, 4, 4, 1]
y_pred = [0, 3, 3, 2]
rustscore.mean_directional_value(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(2, 4, 4, 1)
y_pred <- c(0, 3, 3, 2)
rustscore::mean_directional_value(y_true = y_true, y_pred = y_pred)
```

Expected result is `1.6666667`.

### mean_directional_percentage_value

Divide each signed directional value by the absolute current observation. Average the defined values and multiply by 100, following fabletools.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">D</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">V</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>100</mn></mrow><mrow><mi>n</mi><mo>&#x02212;</mo><mn>1</mn></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>t</mi><mo>&#x0003D;</mo><mn>2</mn></mrow><mi>n</mi></munderover><mrow><mo stretchy="true" fence="true" form="prefix">&#x0007C;</mo><mfrac><mrow><msub><mi>y</mi><mi>t</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mrow><mi>t</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub></mrow><mrow><msub><mi>y</mi><mi>t</mi></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x0007C;</mo></mrow><mspace width="0.278em" /><msub><mi>s</mi><mi>t</mi></msub></mrow></math></div>

`mean_directional_percentage_value(y_true, y_pred)`

Aliases include `mdpv`.

```python
y_true = [2, 4, 4, 1]
y_pred = [0, 3, 3, 2]
rustscore.mean_directional_percentage_value(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(2, 4, 4, 1)
y_pred <- c(0, 3, 3, 2)
rustscore::mean_directional_percentage_value(y_true = y_true, y_pred = y_pred)
```

Expected result is `116.66667`.

## Fairness metrics

Every observation belongs to one group. These metrics use the first ordered class as positive by default. Set pos_label to select a different class.

### demographic_parity

Difference between the largest and smallest predicted-positive rate across groups. An exemplary score of zero means the group rates match.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mi>g</mi></msub><msub><mi>r</mi><mi>g</mi></msub><mo>&#x02212;</mo><msub><mo>min</mo><mi>g</mi></msub><msub><mi>r</mi><mi>g</mi></msub><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>r</mi><mi>g</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mi>g</mi></msub><mo>&#x0002B;</mo><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mi>g</mi></msub></mrow><mrow><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mi>g</mi></msub><mo>&#x0002B;</mo><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi></mrow><mi>g</mi></msub><mo>&#x0002B;</mo><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">N</mi></mrow><mi>g</mi></msub><mo>&#x0002B;</mo><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow><mi>g</mi></msub></mrow></mfrac></mrow></math></div>

`demographic_parity(y_true, y_pred, *, groups, pos_label=None, sample_weights=None)`

```python
y_true = [1, 1, 0, 0, 1, 1, 0, 0]
y_pred = [1, 0, 1, 1, 1, 1, 0, 0]
groups = ['A', 'A', 'A', 'A', 'B', 'B', 'B', 'B']
rustscore.demographic_parity(y_true=y_true, y_pred=y_pred, groups=groups, pos_label=1)
```

```r
y_true <- c(1, 1, 0, 0, 1, 1, 0, 0)
y_pred <- c(1, 0, 1, 1, 1, 1, 0, 0)
groups <- c("A", "A", "A", "A", "B", "B", "B", "B")
rustscore::demographic_parity(y_true = y_true, y_pred = y_pred, groups = groups, pos_label = 1)
```

Expected result is `0.25`.

### equal_opportunity

Difference between the largest and smallest true-positive rate across groups.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mi>g</mi></msub><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mi>g</mi></msub><mo>&#x02212;</mo><msub><mo>min</mo><mi>g</mi></msub><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mi>g</mi></msub><mo>&#x0002C;</mo><mspace width="2em" /><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mi>g</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mi>g</mi></msub></mrow><mrow><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi></mrow><mi>g</mi></msub><mo>&#x0002B;</mo><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi></mrow><mi>g</mi></msub></mrow></mfrac></mrow></math></div>

`equal_opportunity(y_true, y_pred, *, groups, pos_label=None, sample_weights=None)`

```python
y_true = [1, 1, 0, 0, 1, 1, 0, 0]
y_pred = [1, 0, 1, 1, 1, 1, 0, 0]
groups = ['A', 'A', 'A', 'A', 'B', 'B', 'B', 'B']
rustscore.equal_opportunity(y_true=y_true, y_pred=y_pred, groups=groups, pos_label=1)
```

```r
y_true <- c(1, 1, 0, 0, 1, 1, 0, 0)
y_pred <- c(1, 0, 1, 1, 1, 1, 0, 0)
groups <- c("A", "A", "A", "A", "B", "B", "B", "B")
rustscore::equal_opportunity(y_true = y_true, y_pred = y_pred, groups = groups, pos_label = 1)
```

Expected result is `0.5`.

### equalized_odds

The maximum of the true-positive rate gap and the false-positive rate gap.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>max</mo><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">(</mo><msub><mo>max</mo><mi>g</mi></msub><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mi>g</mi></msub><mo>&#x02212;</mo><msub><mo>min</mo><mi>g</mi></msub><msub><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mi>g</mi></msub><mo>&#x0002C;</mo><mtext>&#x000A0;</mtext><msub><mo>max</mo><mi>g</mi></msub><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mi>g</mi></msub><mo>&#x02212;</mo><msub><mo>min</mo><mi>g</mi></msub><msub><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mi>g</mi></msub><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">)</mo></mrow></math></div>

`equalized_odds(y_true, y_pred, *, groups, pos_label=None, sample_weights=None)`

```python
y_true = [1, 1, 0, 0, 1, 1, 0, 0]
y_pred = [1, 0, 1, 1, 1, 1, 0, 0]
groups = ['A', 'A', 'A', 'A', 'B', 'B', 'B', 'B']
rustscore.equalized_odds(y_true=y_true, y_pred=y_pred, groups=groups, pos_label=1)
```

```r
y_true <- c(1, 1, 0, 0, 1, 1, 0, 0)
y_pred <- c(1, 0, 1, 1, 1, 1, 0, 0)
groups <- c("A", "A", "A", "A", "B", "B", "B", "B")
rustscore::equalized_odds(y_true = y_true, y_pred = y_pred, groups = groups, pos_label = 1)
```

Expected result is `1`.

## Survival analysis

Each y_true row contains the observed time and an event indicator. An indicator of 1 records an event and 0 records right-censoring. For time-dependent metrics, y_pred has one survival probability per subject and time.

### brier_survival

At each evaluation time, compare predicted survival with observed survival using inverse censoring weights. Case weights a are optional.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">S</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></msubsup><msub><mi>a</mi><mi>i</mi></msub><msub><mi>W</mi><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">(</mo><mn mathvariant="bold">1</mn><mo stretchy="false">&#x0007B;</mo><msub><mi>T</mi><mi>i</mi></msub><mo>&#x0003E;</mo><mi>t</mi><mo stretchy="false">&#x0007D;</mo><mo>&#x02212;</mo><msub><mover><mi>S</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><msup><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">)</mo><mn>2</mn></msup></mrow><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></msubsup><msub><mi>a</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`brier_survival(y_true, y_pred, *, times, sample_weights=None, censoring_weights=None, censoring_truth=None)`

Aliases include `brier_survival_vec`.

```python
y_true = [[1, 1], [2, 0], [3, 1], [4, 1]]
y_pred = [[0.2, 0.1], [0.5, 0.4], [0.8, 0.3], [0.9, 0.7]]
times = [2, 3]
rustscore.brier_survival(y_true=y_true, y_pred=y_pred, times=times)
```

```r
y_true <- matrix(c(1, 1, 2, 0, 3, 1, 4, 1), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(0.2, 0.1, 0.5, 0.4, 0.8, 0.3, 0.9, 0.7), nrow = 4, byrow = TRUE)
times <- c(2, 3)
rustscore::brier_survival(y_true = y_true, y_pred = y_pred, times = times)
```

Expected result is `[0.0225, 0.07]`.

### brier_survival_integrated

Trapezoidal area of the Brier scores divided by the largest evaluation time, following yardstick.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">I</mi><mi mathvariant="normal">B</mi><mi mathvariant="normal">S</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><msub><mi>t</mi><mi>m</mi></msub></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x0003D;</mo><mn>2</mn></mrow><mrow><mi>m</mi></mrow></munderover><mo stretchy="false">&#x00028;</mo><msub><mi>t</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mi>t</mi><mrow><mi>j</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00029;</mo><mfrac><mrow><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">S</mi></mrow><mo stretchy="false">&#x00028;</mo><msub><mi>t</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">S</mi></mrow><mo stretchy="false">&#x00028;</mo><msub><mi>t</mi><mrow><mi>j</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><mn>2</mn></mrow></mfrac></mrow></math></div>

`brier_survival_integrated(y_true, y_pred, *, times, sample_weights=None, censoring_weights=None, censoring_truth=None)`

Aliases include `brier_survival_integrated_vec`.

```python
y_true = [[1, 1], [2, 0], [3, 1], [4, 1]]
y_pred = [[0.2, 0.1], [0.5, 0.4], [0.8, 0.3], [0.9, 0.7]]
times = [2, 3]
rustscore.brier_survival_integrated(y_true=y_true, y_pred=y_pred, times=times)
```

```r
y_true <- matrix(c(1, 1, 2, 0, 3, 1, 4, 1), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(0.2, 0.1, 0.5, 0.4, 0.8, 0.3, 0.9, 0.7), nrow = 4, byrow = TRUE)
times <- c(2, 3)
rustscore::brier_survival_integrated(y_true = y_true, y_pred = y_pred, times = times)
```

Expected result is `0.015416667`.

### roc_auc_survival

Trapezoidal ROC area computed separately at each evaluation time. Tied case-control scores receive half credit.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">U</mi><mi mathvariant="normal">C</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>K</mi><mo>&#x02212;</mo><mn>1</mn></mrow></munderover><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x02212;</mo><msub><mi>x</mi><mi>k</mi></msub><mo stretchy="false">&#x00029;</mo><mfrac><mrow><msub><mi>y</mi><mrow><mi>k</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x0002B;</mo><msub><mi>y</mi><mi>k</mi></msub></mrow><mrow><mn>2</mn></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><msub><mi>x</mi><mi>k</mi></msub><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><msub><mrow><mi mathvariant="normal">s</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mi>k</mi></msub><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>y</mi><mi>k</mi></msub><mo>&#x0003D;</mo><msub><mrow><mi mathvariant="normal">s</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">y</mi></mrow><mi>k</mi></msub></mrow></math></div>

`roc_auc_survival(y_true, y_pred, *, times, sample_weights=None, censoring_weights=None, censoring_truth=None)`

Aliases include `roc_auc_survival_vec`.

```python
y_true = [[1, 1], [2, 0], [3, 1], [4, 1]]
y_pred = [[0.9], [0.05], [0.5], [0.5]]
times = [3]
sample_weights = [1, 2, 3, 4]
censoring_weights = [[1], [0], [2], [1]]
rustscore.roc_auc_survival(y_true=y_true, y_pred=y_pred, times=times, sample_weights=sample_weights, censoring_weights=censoring_weights)
```

```r
y_true <- matrix(c(1, 1, 2, 0, 3, 1, 4, 1), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(0.9, 0.05, 0.5, 0.5), nrow = 4, byrow = TRUE)
times <- c(3)
sample_weights <- c(1, 2, 3, 4)
censoring_weights <- matrix(c(1, 0, 2, 1), nrow = 4, byrow = TRUE)
rustscore::roc_auc_survival(y_true = y_true, y_pred = y_pred, times = times, sample_weights = sample_weights, censoring_weights = censoring_weights)
```

Expected result is `[0.42857143]`.

### roc_curve_survival

Rows contain time, survival threshold, sensitivity, and specificity in that order. Thresholds ascend for each evaluation time.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>q</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mrow><mrow><mi mathvariant="normal">c</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">e</mi></mrow></mrow></msub><msub><mi>w</mi><mi>i</mi></msub><mn mathvariant="bold">1</mn><mo stretchy="false">&#x0007B;</mo><msub><mover><mi>S</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x02264;</mo><mi>q</mi><mo stretchy="false">&#x0007D;</mo></mrow><mrow><msub><mo>&#x02211;</mo><mrow><mrow><mi mathvariant="normal">c</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">e</mi></mrow></mrow></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mrow><mi mathvariant="normal">T</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>q</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mrow><mrow><mi mathvariant="normal">c</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">l</mi></mrow></mrow></msub><msub><mi>w</mi><mi>i</mi></msub><mn mathvariant="bold">1</mn><mo stretchy="false">&#x0007B;</mo><msub><mover><mi>S</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo>&#x0003E;</mo><mi>q</mi><mo stretchy="false">&#x0007D;</mo></mrow><mrow><msub><mo>&#x02211;</mo><mrow><mrow><mi mathvariant="normal">c</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">l</mi></mrow></mrow></msub><msub><mi>w</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`roc_curve_survival(y_true, y_pred, *, times, sample_weights=None, censoring_weights=None, censoring_truth=None)`

```python
y_true = [[1, 1], [2, 0], [3, 1], [4, 1]]
y_pred = [[0.9], [0.05], [0.5], [0.5]]
times = [3]
sample_weights = [1, 2, 3, 4]
censoring_weights = [[1], [0], [2], [1]]
rustscore.roc_curve_survival(y_true=y_true, y_pred=y_pred, times=times, sample_weights=sample_weights, censoring_weights=censoring_weights)
```

```r
y_true <- matrix(c(1, 1, 2, 0, 3, 1, 4, 1), nrow = 4, byrow = TRUE)
y_pred <- matrix(c(0.9, 0.05, 0.5, 0.5), nrow = 4, byrow = TRUE)
times <- c(3)
sample_weights <- c(1, 2, 3, 4)
censoring_weights <- matrix(c(1, 0, 2, 1), nrow = 4, byrow = TRUE)
rustscore::roc_curve_survival(y_true = y_true, y_pred = y_pred, times = times, sample_weights = sample_weights, censoring_weights = censoring_weights)
```

Expected result is `[[3, -Infinity, 0, 1], [3, 0.05, 0, 1], [3, 0.5, 0.85714286, 0], [3, 0.9, 1, 0], [3, Infinity, 1, 0]]`.

### concordance_survival

Weighted agreement in comparable pairs. Larger predicted times mean longer survival. Prediction ties get half credit.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>C</mi><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>W</mi><mrow><mrow><mi mathvariant="normal">c</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">d</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">t</mi></mrow></mrow></msub><mo>&#x0002B;</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><msub><mi>W</mi><mrow><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">d</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi><mtext>&#x000A0;</mtext><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">e</mi></mrow></mrow></msub></mrow><mrow><msub><mi>W</mi><mrow><mrow><mi mathvariant="normal">c</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">m</mi><mi mathvariant="normal">p</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">b</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">e</mi></mrow></mrow></msub></mrow></mfrac></mrow></math></div>

`concordance_survival(y_true, y_pred, *, sample_weights=None)`

Aliases include `concordance_survival_vec`.

```python
y_true = [[1, 1], [1, 0], [2, 1], [3, 0]]
y_pred = [2, 4, 2, 1]
sample_weights = [1, 2, 3, 4]
rustscore.concordance_survival(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- matrix(c(1, 1, 1, 0, 2, 1, 3, 0), nrow = 4, byrow = TRUE)
y_pred <- c(2, 4, 2, 1)
sample_weights <- c(1, 2, 3, 4)
rustscore::concordance_survival(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `0.16666667`.

### royston_survival

Fit an Efron Cox model to Blom-normalized prediction ranks. The fitted coefficient determines D. Optional sample weights are integer frequencies.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msubsup><mi>R</mi><mi>D</mi><mn>2</mn></msubsup><mo>&#x0003D;</mo><mfrac><mrow><msup><mi>D</mi><mn>2</mn></msup></mrow><mrow><msup><mi>D</mi><mn>2</mn></msup><mo>&#x0002B;</mo><msup><mi>&#x003C0;</mi><mn>2</mn></msup><mo>&#x0002F;</mo><mn>6</mn></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mi>D</mi><mo>&#x0003D;</mo><msub><mover><mrow><mi>&#x003B2;</mi></mrow><mo>&#x0005E;</mo></mover><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">x</mi></mrow></mrow></msub></mrow></math></div>

`royston_survival(y_true, y_pred, *, sample_weights=None)`

Aliases include `royston_survival_vec`.

```python
y_true = [[1, 1], [2, 1], [2, 1], [3, 0], [4, 1], [5, 0], [6, 1], [7, 0]]
y_pred = [0.4, 0.6, 0.52, 0.6, 0.9, 0.1, 0.3, 0.8]
sample_weights = [2, 1, 3, 1, 2, 1, 1, 0]
rustscore.royston_survival(y_true=y_true, y_pred=y_pred, sample_weights=sample_weights)
```

```r
y_true <- matrix(c(1, 1, 2, 1, 2, 1, 3, 0, 4, 1, 5, 0, 6, 1, 7, 0), nrow = 8, byrow = TRUE)
y_pred <- c(0.4, 0.6, 0.52, 0.6, 0.9, 0.1, 0.3, 0.8)
sample_weights <- c(2, 1, 3, 1, 2, 1, 1, 0)
rustscore::royston_survival(y_true = y_true, y_pred = y_pred, sample_weights = sample_weights)
```

Expected result is `0.018332774`.

The absolute tolerance for this example is `1e-10`.

## Video comparison

### video_psnr

Uses all samples across time for global pooling. With pooling='mean', averages individual frame PSNRs in decibels. An identical frame contributes positive infinity with mean pooling. Supply grayscale or channels-last clips in time order.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mrow><mrow><mi mathvariant="normal">g</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">b</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi></mrow></mrow></msub><mo>&#x0003D;</mo><mn>10</mn><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mfrac><mrow><msup><mi>L</mi><mn>2</mn></msup></mrow><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>N</mi></mrow></msubsup><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>y</mi><mi>i</mi></msub><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></mfrac></mrow></math></div>

`video_psnr(reference_clip, predicted_clip, *, data_range=1.0, pooling='global')`

```python
reference_clip = [[[0.0]], [[0.0]]]
predicted_clip = [[[0.1]], [[0.2]]]
rustscore.video_psnr(reference_clip=reference_clip, predicted_clip=predicted_clip)
```

```r
reference_clip <- list(list(list(0.0)), list(list(0.0)))
predicted_clip <- list(list(list(0.1)), list(list(0.2)))
rustscore::video_psnr(reference_clip = reference_clip, predicted_clip = predicted_clip)
```

Expected result is `16.0206`.

### video_ssim

Computes spatial SSIM for each corresponding frame, then averages across time. Colors use the final axis and share a single intensity range. Frame SSIM uses the RustScore Gaussian window with zero padding.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">V</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">d</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">M</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>T</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>t</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>T</mi></mrow></munderover><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">M</mi></mrow><mo stretchy="false">&#x00028;</mo><msub><mi>X</mi><mi>t</mi></msub><mo>&#x0002C;</mo><msub><mi>Y</mi><mi>t</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`video_ssim(reference_clip, predicted_clip, *, data_range=1.0, window_size=11)`

```python
reference_clip = [[[0.5]]]
predicted_clip = [[[0.4]]]
rustscore.video_ssim(reference_clip=reference_clip, predicted_clip=predicted_clip, window_size=1)
```

```r
reference_clip <- list(list(list(0.5)))
predicted_clip <- list(list(list(0.4)))
rustscore::video_ssim(reference_clip = reference_clip, predicted_clip = predicted_clip, window_size = 1)
```

Expected result is `0.9756157`.

### vmaf_mean

Accepts finite per-frame scores from a single libvmaf run. Use the same VMAF model and version for each comparison. Decoding, feature extraction, model inference, and alternate pooling are upstream steps. For reference use libvmaf v3.0.0 and the default vmaf_v0.6.1 model.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mover><mrow><mrow><mi mathvariant="normal">V</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">F</mi></mrow></mrow><mo accent="true">&#x02015;</mo></mover><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>T</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>t</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>T</mi></mrow></munderover><msub><mi>s</mi><mi>t</mi></msub></mrow></math></div>

`vmaf_mean(frame_scores)`

```python
frame_scores = [90.0, 92.0, 94.0]
rustscore.vmaf_mean(frame_scores=frame_scores)
```

```r
frame_scores <- c(90.0, 92.0, 94.0)
rustscore::vmaf_mean(frame_scores = frame_scores)
```

Expected result is `92`.

### vmaf_from_features

Pass one frame per row, with columns in model_dict.feature_names order. Supply the published libvmaf model as a JSON string. RustScore applies the model's feature scaling, RBF support-vector regression, output rescaling, optional polynomial transform, and clipping. Set reduction='none' to keep the scores by frame. Use features produced with the same libvmaf revision and the extractor options specified by the model. The default vmaf_v0.6.1 model is a single RBF regressor. Model collections, piecewise transform knots, and extraction from raw frames remain open.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>j</mi></msub><msub><mi>c</mi><mi>j</mi></msub><mi>exp</mi><mo stretchy="false">&#x00028;</mo><mo>&#x02212;</mo><mi>&#x003B3;</mi><mo>&#x02016;</mo><mi>z</mi><mo>&#x02212;</mo><msub><mi>v</mi><mi>j</mi></msub><msubsup><mo>&#x02016;</mo><mn>2</mn><mn>2</mn></msubsup><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>&#x003C1;</mi><mo>&#x02212;</mo><msub><mi>b</mi><mn>0</mn></msub></mrow><mrow><msub><mi>a</mi><mn>0</mn></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>z</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mi>a</mi><mi>i</mi></msub><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002B;</mo><msub><mi>b</mi><mi>i</mi></msub></mrow></math></div>

`vmaf_from_features(frame_features, *, model_json, enable_transform=False, enable_clip=True, reduction='mean')`

```python
frame_features = [[0.5], [1]]
model_json = '{"model_dict":{"model":"svm_type nu_svr\\nkernel_type rbf\\ngamma 1\\nrho 0\\ntotal_sv 1\\nSV\\n20 1:0\\n","feature_names":["feature"],"norm_type":"linear_rescale","slopes":[2,2],"intercepts":[0,-1],"score_transform":{"p1":2},"score_clip":[0,15]}}'
rustscore.vmaf_from_features(frame_features=frame_features, model_json=model_json, enable_transform=True, reduction='none')
```

```r
frame_features <- matrix(c(0.5, 1), nrow = 2, byrow = TRUE)
model_json <- "{\"model_dict\":{\"model\":\"svm_type nu_svr\\nkernel_type rbf\\ngamma 1\\nrho 0\\ntotal_sv 1\\nSV\\n20 1:0\\n\",\"feature_names\":[\"feature\"],\"norm_type\":\"linear_rescale\",\"slopes\":[2,2],\"intercepts\":[0,-1],\"score_transform\":{\"p1\":2},\"score_clip\":[0,15]}}"
rustscore::vmaf_from_features(frame_features = frame_features, model_json = model_json, enable_transform = TRUE, reduction = "none")
```

Expected result is `[15, 7.3575888]`.

## Text evaluation

### edit_distance

Count the minimum insertions, deletions, and substitutions to transform each prediction into its reference. Insertions and deletions cost one. Set reduction to mean, sum, or none.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>ED</mo><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x0002C;</mo><mi>y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><msub><mo>min</mo><mrow><mi>&#x003C0;</mi></mrow></msub><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">(</mo><msub><mi>I</mi><mi>&#x003C0;</mi></msub><mo>&#x0002B;</mo><msub><mi>D</mi><mi>&#x003C0;</mi></msub><mo>&#x0002B;</mo><msub><mi>c</mi><mi>s</mi></msub><msub><mi>S</mi><mi>&#x003C0;</mi></msub><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">)</mo></mrow></math></div>

`edit_distance(y_true, y_pred, *, substitution_cost=1, reduction='mean')`

```python
y_true = ['kitten', 'café']
y_pred = ['sitting', 'Café']
rustscore.edit_distance(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c("kitten", "café")
y_pred <- c("sitting", "Café")
rustscore::edit_distance(y_true = y_true, y_pred = y_pred)
```

Expected result is `2`.

### word_error_rate

Divide the total word edits across reference–prediction pairs by the total reference words. Split words on whitespace.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">W</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>d</mi><mi>w</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>R</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>P</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>R</mi><mi>i</mi></msub><msub><mo stretchy="false">&#x0007C;</mo><mi>w</mi></msub></mrow></mfrac></mrow></math></div>

`word_error_rate(y_true, y_pred)`

Aliases include `wer`.

```python
y_true = ['a b c', 'd e f g']
y_pred = ['b a c', 'd e extras x g']
rustscore.word_error_rate(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c("a b c", "d e f g")
y_pred <- c("b a c", "d e extras x g")
rustscore::word_error_rate(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.57142857`.

### char_error_rate

Divide the total Unicode character edits by the total reference characters. Include whitespace in the counts.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>d</mi><mi>c</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>R</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>P</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>R</mi><mi>i</mi></msub><msub><mo stretchy="false">&#x0007C;</mo><mi>c</mi></msub></mrow></mfrac></mrow></math></div>

`char_error_rate(y_true, y_pred)`

Aliases include `cer`.

```python
y_true = ['é a']
y_pred = ['éa!']
rustscore.char_error_rate(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c("é a")
y_pred <- c("éa!")
rustscore::char_error_rate(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.66666667`.

### match_error_rate

Divide total word edits by the sum of the greater word count of each reference–prediction pair.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>d</mi><mi>w</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>R</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>P</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo>max</mo><mo stretchy="false">&#x00028;</mo><mo stretchy="false">&#x0007C;</mo><msub><mi>R</mi><mi>i</mi></msub><msub><mo stretchy="false">&#x0007C;</mo><mi>w</mi></msub><mo>&#x0002C;</mo><mo stretchy="false">&#x0007C;</mo><msub><mi>P</mi><mi>i</mi></msub><msub><mo stretchy="false">&#x0007C;</mo><mi>w</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`match_error_rate(y_true, y_pred)`

Aliases include `mer`.

```python
y_true = ['a b c', 'd e f g']
y_pred = ['b a c', 'd e extras x g']
rustscore.match_error_rate(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c("a b c", "d e f g")
y_pred <- c("b a c", "d e extras x g")
rustscore::match_error_rate(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.5`.

### word_information_preserved

Square the count of matched words and divide by the product of total reference words and total predicted words. Matches equal the sum of each pair’s greater word count minus total edits.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">W</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">P</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mi>M</mi><mo>&#x02212;</mo><mi>D</mi><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow><mrow><mo stretchy="false">&#x00028;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>R</mi><mi>i</mi></msub><msub><mo stretchy="false">&#x0007C;</mo><mi>w</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>P</mi><mi>i</mi></msub><msub><mo stretchy="false">&#x0007C;</mo><mi>w</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>M</mi><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><mo>max</mo><mo stretchy="false">&#x00028;</mo><mo stretchy="false">&#x0007C;</mo><msub><mi>R</mi><mi>i</mi></msub><msub><mo stretchy="false">&#x0007C;</mo><mi>w</mi></msub><mo>&#x0002C;</mo><mo stretchy="false">&#x0007C;</mo><msub><mi>P</mi><mi>i</mi></msub><msub><mo stretchy="false">&#x0007C;</mo><mi>w</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="1em" /><mi>D</mi><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mi>d</mi><mi>w</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>R</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>P</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`word_information_preserved(y_true, y_pred)`

Aliases include `wip`.

```python
y_true = ['a b c', 'd e f g']
y_pred = ['b a c', 'd e extras x g']
rustscore.word_information_preserved(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c("a b c", "d e f g")
y_pred <- c("b a c", "d e extras x g")
rustscore::word_information_preserved(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.28571429`.

### word_information_lost

Subtract word information preserved from one.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">W</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">L</mi></mrow><mo>&#x0003D;</mo><mn>1</mn><mo>&#x02212;</mo><mrow><mi mathvariant="normal">W</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">P</mi></mrow></mrow></math></div>

`word_information_lost(y_true, y_pred)`

Aliases include `wil`.

```python
y_true = ['a b c', 'd e f g']
y_pred = ['b a c', 'd e extras x g']
rustscore.word_information_lost(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c("a b c", "d e f g")
y_pred <- c("b a c", "d e extras x g")
rustscore::word_information_lost(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.71428571`.

### exact_match

Average normalized string equality. Options lowercase Unicode and remove ASCII punctuation or digits. Whitespace stays significant.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">M</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><mi>g</mi><mo stretchy="false">&#x00028;</mo><msub><mi>R</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>g</mi><mo stretchy="false">&#x00028;</mo><msub><mi>P</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`exact_match(y_true, y_pred, *, ignore_case=False, ignore_punctuation=False, ignore_numbers=False)`

```python
y_true = ['Hello, 42!', 'ABC?']
y_pred = ['hello ', 'xyz2']
rustscore.exact_match(y_true=y_true, y_pred=y_pred, ignore_case=True, ignore_punctuation=True, ignore_numbers=True)
```

```r
y_true <- c("Hello, 42!", "ABC?")
y_pred <- c("hello ", "xyz2")
rustscore::exact_match(y_true = y_true, y_pred = y_pred, ignore_case = TRUE, ignore_punctuation = TRUE, ignore_numbers = TRUE)
```

Expected result is `0.5`.

### bleu_score

Combine clipped whitespace-delimited n-gram precision with a weighted geometric mean and the closest-reference brevity penalty. Scores use the TorchMetrics 0–1 scale. Supply one reference string or a list of references per prediction.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">L</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x0003D;</mo><mi>exp</mi><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mo>min</mo><mo stretchy="false">&#x00028;</mo><mn>0</mn><mo>&#x0002C;</mo><mn>1</mn><mo>&#x02212;</mo><mi>r</mi><mo>&#x0002F;</mo><mi>c</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002B;</mo><msubsup><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>K</mi></mrow></msubsup><msub><mi>w</mi><mi>k</mi></msub><mi>log</mi><msub><mi>p</mi><mi>k</mi></msub><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`bleu_score(y_true, y_pred, *, n_gram=4, smooth=False, weights=None)`

```python
y_true = [['the cat is on the mat']]
y_pred = ['the cat is on the rug']
rustscore.bleu_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- matrix(c("the cat is on the mat"), nrow = 1, byrow = TRUE)
y_pred <- c("the cat is on the rug")
rustscore::bleu_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.75983569`.

### chrf_score

Average overlap F-beta across requested n-gram orders after choosing each sentence’s best reference. Scores use the TorchMetrics 0–1 scale. Optional sentence output is a pair of corpus score and per-sentence scores.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">c</mi><mi mathvariant="normal">h</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">F</mi></mrow><mrow><mi>&#x003B2;</mi></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>K</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>K</mi></mrow></munderover><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><msub><mi>p</mi><mi>k</mi></msub><msub><mi>r</mi><mi>k</mi></msub></mrow><mrow><msup><mi>&#x003B2;</mi><mn>2</mn></msup><msub><mi>p</mi><mi>k</mi></msub><mo>&#x0002B;</mo><msub><mi>r</mi><mi>k</mi></msub></mrow></mfrac></mrow></math></div>

`chrf_score(y_true, y_pred, *, n_char_order=6, n_word_order=2, beta=2, lowercase=False, whitespace=False, return_sentence_level_score=False)`

```python
y_true = [['ddd', 'abd']]
y_pred = ['abc']
rustscore.chrf_score(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- matrix(c("ddd", "abd"), nrow = 1, byrow = TRUE)
y_pred <- c("abc")
rustscore::chrf_score(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.14583333`.

### rouge_score

Compute precision, recall, and F1 from clipped n-gram overlap (rouge1 through rouge9), longest common subsequence (rougeL), or union longest common subsequence across newline-delimited sentences (rougeLsum). The default tokenizer lowercases and extracts runs of ASCII letters and digits. Select the best reference by F1 for each key, or set accumulate to avg. The result is a pair of parallel lists of names and values. For each requested key, columns are precision, recall, and fmeasure in that order.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>P</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mi>H</mi><mi>i</mi></msub><mo>&#x0002F;</mo><msub><mi>N</mi><mrow><msub><mi>P</mi><mi>i</mi></msub></mrow></msub><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>R</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mi>H</mi><mi>i</mi></msub><mo>&#x0002F;</mo><msub><mi>N</mi><mrow><msub><mi>R</mi><mi>i</mi></msub></mrow></msub><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>F</mi><mrow><mn>1</mn><mo>&#x0002C;</mo><mi>i</mi></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><msub><mi>H</mi><mi>i</mi></msub></mrow><mrow><msub><mi>N</mi><mrow><msub><mi>P</mi><mi>i</mi></msub></mrow></msub><mo>&#x0002B;</mo><msub><mi>N</mi><mrow><msub><mi>R</mi><mi>i</mi></msub></mrow></msub></mrow></mfrac><mi>;</mi><mspace width="1em" /><mo stretchy="false">&#x00028;</mo><mover><mi>P</mi><mo stretchy="true">&#x000AF;</mo></mover><mo>&#x0002C;</mo><mover><mi>R</mi><mo stretchy="true">&#x000AF;</mo></mover><mo>&#x0002C;</mo><msub><mover><mi>F</mi><mo stretchy="true">&#x000AF;</mo></mover><mn>1</mn></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><mo stretchy="false">&#x00028;</mo><msub><mi>P</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>R</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>F</mi><mrow><mn>1</mn><mo>&#x0002C;</mo><mi>i</mi></mrow></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`rouge_score(y_true, y_pred, *, rouge_keys=['rouge1', 'rouge2', 'rougeL', 'rougeLsum'], accumulate='best')`

```python
y_true = [['alpha beta\ngamma alpha', 'nothing matches']]
y_pred = ['gamma alpha\nalpha beta']
rustscore.rouge_score(y_true=y_true, y_pred=y_pred, accumulate='avg')
```

```r
y_true <- matrix(c("alpha beta\ngamma alpha", "nothing matches"), nrow = 1, byrow = TRUE)
y_pred <- c("gamma alpha\nalpha beta")
rustscore::rouge_score(y_true = y_true, y_pred = y_pred, accumulate = "avg")
```

Expected result is `[[rouge1_precision, rouge1_recall, rouge1_fmeasure, rouge2_precision, rouge2_recall, rouge2_fmeasure, rougeL_precision, rougeL_recall, rougeL_fmeasure, rougeLsum_precision, rougeLsum_recall, rougeLsum_fmeasure], [0.5, 0.5, 0.5, 0.33333333, 0.33333333, 0.33333333, 0.25, 0.25, 0.25, 0.5, 0.5, 0.5]]`.

### squad

Lowercase answers, remove punctuation and English articles, and collapse whitespace. For each question, take the best normalized match and best token-overlap F1 across reference answers. Supply predictions and reference alternatives in the same question order. A null prediction scores zero. The result is a pair of parallel lists with exact_match and f1 in percent.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">M</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>100</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mo>max</mo><mrow><mi>r</mi><mo>&#x02208;</mo><msub><mi>R</mi><mi>i</mi></msub></mrow></msub><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><mi>g</mi><mo stretchy="false">&#x00028;</mo><mi>r</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>g</mi><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007D;</mo><mo>&#x0002C;</mo><mspace width="1em" /><mrow><mi mathvariant="normal">F</mi><mn>1</mn></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>100</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mo>max</mo><mrow><mi>r</mi><mo>&#x02208;</mo><msub><mi>R</mi><mi>i</mi></msub></mrow></msub><mfrac><mrow><mn>2</mn><mspace width="0.167em" /><mo stretchy="false">&#x0007C;</mo><mi>g</mi><mo stretchy="false">&#x00028;</mo><mi>r</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02229;</mo><mi>g</mi><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007C;</mo></mrow><mrow><mo stretchy="false">&#x0007C;</mo><mi>g</mi><mo stretchy="false">&#x00028;</mo><mi>r</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007C;</mo><mo>&#x0002B;</mo><mo stretchy="false">&#x0007C;</mo><mi>g</mi><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007C;</mo></mrow></mfrac></mrow></math></div>

`squad(y_true, y_pred)`

```python
y_true = [['An Arctic fox!', 'silver fox'], ['read this'], ['other']]
y_pred = ['ARCTIC Fox.', 'read', None]
rustscore.squad(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- list(list("An Arctic fox!", "silver fox"), list("read this"), list("other"))
y_pred <- list("ARCTIC Fox.", "read", NULL)
rustscore::squad(y_true = y_true, y_pred = y_pred)
```

Expected result is `[[exact_match, f1], [33.333333, 55.555556]]`.

### squad_v2

An empty reference list identifies an unanswerable question. Predict no answer when its probability exceeds no_answer_threshold. Report overall exact and F1 percentages and count, HasAns and NoAns groups when present, and best exact and F1 percentages and their thresholds. The result is a pair of parallel lists of names and values. Probability ties in the best-threshold sweep follow input order.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>S</mi><mo stretchy="false">&#x00028;</mo><mi>&#x003C4;</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mn>100</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">[</mo><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>q</mi><mi>i</mi></msub><mo>&#x0003E;</mo><mi>&#x003C4;</mi><mo stretchy="false">&#x0007D;</mo><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>R</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mo>&#x02205;</mo><mo stretchy="false">&#x0007D;</mo><mo>&#x0002B;</mo><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>q</mi><mi>i</mi></msub><mo>&#x02264;</mo><mi>&#x003C4;</mi><mo stretchy="false">&#x0007D;</mo><msub><mi>s</mi><mi>i</mi></msub><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">]</mo></mrow></math></div>

`squad_v2(y_true, y_pred, *, no_answer_probabilities, no_answer_threshold=1)`

```python
y_true = [['red apple'], [], ['The Tree', 'Oak'], []]
y_pred = ['apple', 'wrong', 'tree', '']
no_answer_probabilities = [0.1, 0.8, 0.6, 0.2]
rustscore.squad_v2(y_true=y_true, y_pred=y_pred, no_answer_probabilities=no_answer_probabilities, no_answer_threshold=0.6)
```

```r
y_true <- list(list("red apple"), list(), list("The Tree", "Oak"), list())
y_pred <- c("apple", "wrong", "tree", "")
no_answer_probabilities <- c(0.1, 0.8, 0.6, 0.2)
rustscore::squad_v2(y_true = y_true, y_pred = y_pred, no_answer_probabilities = no_answer_probabilities, no_answer_threshold = 0.6)
```

Expected result is `[[exact, f1, total, HasAns_exact, HasAns_f1, HasAns_total, NoAns_exact, NoAns_f1, NoAns_total, best_exact, best_exact_thresh, best_f1, best_f1_thresh], [75, 91.666667, 4, 50, 83.333333, 2, 100, 100, 2, 75, 0.6, 91.666667, 0.6]]`.

### translation_edit_rate

Count unit token insertions, deletions, substitutions, and greedy block shifts. For each prediction, select the fewest edits across references and use their mean token count. Divide the total edits by the sum of these mean reference lengths. The whitespace tokenizer can lowercase and remove selected ASCII punctuation. Optional sentence output is a pair of corpus score and per-sentence scores.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>TER</mo><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mo>min</mo><mrow><mi>r</mi><mo>&#x02208;</mo><msub><mi>R</mi><mi>i</mi></msub></mrow></msub><msub><mi>D</mi><mrow><mrow><mi mathvariant="normal">s</mi><mi mathvariant="normal">h</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">f</mi><mi mathvariant="normal">t</mi></mrow></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>r</mi><mo>&#x0002C;</mo><msub><mi>p</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mfrac><mrow><mn>1</mn></mrow><mrow><mo stretchy="false">&#x0007C;</mo><msub><mi>R</mi><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo></mrow></mfrac><msub><mo>&#x02211;</mo><mrow><mi>r</mi><mo>&#x02208;</mo><msub><mi>R</mi><mi>i</mi></msub></mrow></msub><mo stretchy="false">&#x0007C;</mo><mi>r</mi><mo stretchy="false">&#x0007C;</mo></mrow></mfrac></mrow></math></div>

`translation_edit_rate(y_true, y_pred, *, lowercase=True, no_punctuation=False, return_sentence_level_score=False)`

```python
y_true = [['a b c d'], ['there is a cat on the mat', 'a cat is on the mat']]
y_pred = ['c d a b', 'the cat is on the mat']
rustscore.translation_edit_rate(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- list(list("a b c d"), list("there is a cat on the mat", "a cat is on the mat"))
y_pred <- c("c d a b", "the cat is on the mat")
rustscore::translation_edit_rate(y_true = y_true, y_pred = y_pred)
```

Expected result is `0.19047619`.

### google_bleu

For each segment, choose the reference that maximizes clipped n-gram overlap divided by the larger of reference and prediction n-gram counts. Sum the chosen matches and counts before dividing. The supported tokenizers are 13a, none (whitespace), and char.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">G</mi><mi mathvariant="normal">L</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>m</mi><mrow><mi>i</mi><mo>&#x0002C;</mo><msubsup><mi>r</mi><mi>i</mi><mo>&#x022C6;</mo></msubsup></mrow></msub></mrow><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo>max</mo><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>t</mi><mrow><mi>i</mi><mo>&#x0002C;</mo><msubsup><mi>r</mi><mi>i</mi><mo>&#x022C6;</mo></msubsup></mrow></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msubsup><mi>r</mi><mi>i</mi><mo>&#x022C6;</mo></msubsup><mo>&#x0003D;</mo><mi>\arg</mi><msub><mo>max</mo><mi>r</mi></msub><mfrac><mrow><msub><mi>m</mi><mrow><mi>i</mi><mo>&#x0002C;</mo><mi>r</mi></mrow></msub></mrow><mrow><mo>max</mo><mo stretchy="false">&#x00028;</mo><msub><mi>p</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>t</mi><mrow><mi>i</mi><mo>&#x0002C;</mo><mi>r</mi></mrow></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`google_bleu(references, predictions, *, tokenize='13a', min_len=1, max_len=4)`

```python
references = [['the cat is on the mat', 'spare reference'], ['we read two books']]
predictions = ['the the the the the the the', 'we read two books']
rustscore.google_bleu(references=references, predictions=predictions)
```

```r
references <- list(list("the cat is on the mat", "spare reference"), list("we read two books"))
predictions <- c("the the the the the the the", "we read two books")
rustscore::google_bleu(references = references, predictions = predictions)
```

Expected result is `0.375`.

### sari

Compare additions, deletions and retained n-grams against references. Average addition and retention F1 scores and deletion precision across orders 1–4 and corpus segments. Sources, references and predictions are lowercased and tokenized with 13a. Absent operation denominators score one.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">R</mi><mi mathvariant="normal">I</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>100</mn></mrow><mrow><mn>12</mn><mi>N</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>N</mi></mrow></munderover><munderover><mo>&#x02211;</mo><mrow><mi>n</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mn>4</mn></mrow></munderover><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">(</mo><msubsup><mi>F</mi><mrow><mn>1</mn><mo>&#x0002C;</mo><mrow><mi mathvariant="normal">a</mi><mi mathvariant="normal">d</mi><mi mathvariant="normal">d</mi></mrow></mrow><mrow><mo stretchy="false">&#x00028;</mo><mi>i</mi><mo>&#x0002C;</mo><mi>n</mi><mo stretchy="false">&#x00029;</mo></mrow></msubsup><mo>&#x0002B;</mo><msubsup><mi>F</mi><mrow><mn>1</mn><mo>&#x0002C;</mo><mrow><mi mathvariant="normal">k</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">p</mi></mrow></mrow><mrow><mo stretchy="false">&#x00028;</mo><mi>i</mi><mo>&#x0002C;</mo><mi>n</mi><mo stretchy="false">&#x00029;</mo></mrow></msubsup><mo>&#x0002B;</mo><msubsup><mi>P</mi><mrow><mrow><mi mathvariant="normal">d</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">l</mi></mrow></mrow><mrow><mo stretchy="false">&#x00028;</mo><mi>i</mi><mo>&#x0002C;</mo><mi>n</mi><mo stretchy="false">&#x00029;</mo></mrow></msubsup><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">)</mo></mrow></math></div>

`sari(references, predictions, *, sources)`

```python
references = [['About 95 species are currently known .', 'About 95 species are now accepted .', '95 species are now accepted .']]
predictions = ['About 95 you now get in .']
sources = ['About 95 species are currently accepted .']
rustscore.sari(references=references, predictions=predictions, sources=sources)
```

```r
references <- matrix(c("About 95 species are currently known .", "About 95 species are now accepted .", "95 species are now accepted ."), nrow = 1, byrow = TRUE)
predictions <- c("About 95 you now get in .")
sources <- c("About 95 species are currently accepted .")
rustscore::sari(references = references, predictions = predictions, sources = sources)
```

Expected result is `26.953602`.

### sacre_bleu_score

Tokenize the corpus with 13a, none (whitespace), or char, then calculate BLEU with clipped n-gram precision and the closest-reference brevity penalty. The score uses the TorchMetrics 0–1 scale. Supply one or more reference strings per prediction.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">B</mi><mi mathvariant="normal">L</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x0003D;</mo><mi>exp</mi><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mo>min</mo><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mn>0</mn><mo>&#x0002C;</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">f</mi></mrow></mrow></msub></mrow><mrow><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo>&#x0002B;</mo><msubsup><mo>&#x02211;</mo><mrow><mi>n</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>k</mi></mrow></msubsup><msub><mi>w</mi><mi>n</mi></msub><mi>log</mi><msub><mi>p</mi><mi>n</mi></msub><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`sacre_bleu_score(references, predictions, *, n_gram=4, smooth=False, tokenize='13a', lowercase=False, weights=None)`

```python
references = [['A short sentence ends here.']]
predictions = ['a short sentence ends here .']
rustscore.sacre_bleu_score(references=references, predictions=predictions, lowercase=True)
```

```r
references <- matrix(c("A short sentence ends here."), nrow = 1, byrow = TRUE)
predictions <- c("a short sentence ends here .")
rustscore::sacre_bleu_score(references = references, predictions = predictions, lowercase = TRUE)
```

Expected result is `1`.

### nist_mt

Weight each clipped n-gram hit by the base-2 log of its reference-corpus prefix frequency divided by its frequency. Choose the best reference per segment and order, sum precision across orders and apply the NIST length penalty. Western tokenization enables the lowercase option. At least one hypothesis must contain an n-gram of the highest order.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">N</mi><mi mathvariant="normal">I</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">T</mi></mrow><mo>&#x0003D;</mo><mi>B</mi><munderover><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mfrac><mrow><msub><mo>&#x02211;</mo><mi>g</mi></msub><msub><mi>m</mi><mrow><mi>k</mi><mo>&#x0002C;</mo><mi>g</mi></mrow></msub><msub><mi>log</mi><mn>2</mn></msub><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mi>c</mi><mo stretchy="false">&#x00028;</mo><mo>prefix</mo><mo stretchy="false">&#x00028;</mo><mi>g</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>c</mi><mo stretchy="false">&#x00028;</mo><mi>g</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow><mrow><msub><mi>D</mi><mi>k</mi></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>B</mi><mo>&#x0003D;</mo><mi>exp</mi><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mi>log</mi><mn>0.5</mn></mrow><mrow><mo stretchy="false">&#x00028;</mo><mi>log</mi><mn>1.5</mn><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow></mfrac><msup><mi>log</mi><mn>2</mn></msup><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mo>min</mo><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mn>1</mn><mo>&#x0002C;</mo><mfrac><mrow><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub></mrow><mrow><msub><mi>L</mi><mrow><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">f</mi></mrow></mrow></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`nist_mt(references, predictions, *, n=5, lowercase=False, western_lang=True)`

```python
references = [['cat &amp; dog']]
predictions = ['cat & dog']
rustscore.nist_mt(references=references, predictions=predictions, n=2)
```

```r
references <- matrix(c("cat &amp; dog"), nrow = 1, byrow = TRUE)
predictions <- c("cat & dog")
rustscore::nist_mt(references = references, predictions = predictions, n = 2)
```

Expected result is `1.5849625`.

### seqeval

Match entities by type, sentence and exact token span. Report precision, recall, F1 and support per entity type, micro averages and token accuracy. Mode strict validates IOB1, IOB2, IOE1, IOE2, IOBES or BILOU transitions. With no scheme in strict mode, infer it from reference prefixes. Set suffix=True for type-first labels. Output [names, values], with each entity entry ordered [precision, recall, f1, support]. The sample_weight option does not affect these metrics in seqeval 1.2.2.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo>&#x0003D;</mo><mfrac><mrow><mo>&#x0007C;</mo><msub><mi>E</mi><mrow><mrow><mi mathvariant="normal">g</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub><mo>&#x02229;</mo><msub><mi>E</mi><mrow><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub><mo>&#x0007C;</mo></mrow><mrow><mo>&#x0007C;</mo><msub><mi>E</mi><mrow><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub><mo>&#x0007C;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>R</mi><mo>&#x0003D;</mo><mfrac><mrow><mo>&#x0007C;</mo><msub><mi>E</mi><mrow><mrow><mi mathvariant="normal">g</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub><mo>&#x02229;</mo><msub><mi>E</mi><mrow><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub><mo>&#x0007C;</mo></mrow><mrow><mo>&#x0007C;</mo><msub><mi>E</mi><mrow><mrow><mi mathvariant="normal">g</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub><mo>&#x0007C;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>F</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mi>P</mi><mi>R</mi></mrow><mrow><mi>P</mi><mo>&#x0002B;</mo><mi>R</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>A</mi><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">[</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">]</mo></mrow><mrow><mi>N</mi></mrow></mfrac></mrow></math></div>

`seqeval(references, predictions, *, suffix=False, scheme=None, mode=None, sample_weight=None, zero_division='warn')`

```python
references = [['O', 'O', 'O', 'B-MISC', 'I-MISC', 'I-MISC', 'O'], ['B-PER', 'I-PER', 'O']]
predictions = [['O', 'O', 'B-MISC', 'I-MISC', 'I-MISC', 'I-MISC', 'O'], ['B-PER', 'I-PER', 'O']]
rustscore.seqeval(references=references, predictions=predictions)
```

```r
references <- list(list("O", "O", "O", "B-MISC", "I-MISC", "I-MISC", "O"), list("B-PER", "I-PER", "O"))
predictions <- list(list("O", "O", "B-MISC", "I-MISC", "I-MISC", "I-MISC", "O"), list("B-PER", "I-PER", "O"))
rustscore::seqeval(references = references, predictions = predictions)
```

Expected result is `[[MISC, PER, overall_precision, overall_recall, overall_f1, overall_accuracy], [[0, 0, 0, 1], [1, 1, 1, 1], 0.5, 0.5, 0.5, 0.8]]`.

### meteor

Align lowercased tokens in three passes using exact matches, optional stem pairs and optional directed synonym pairs. Synonym pairs are ordered from prediction to reference after applying any stems. Score the weighted precision-recall mean with the fragmentation penalty. Keep the best reference per segment and average over segments. Pass one token list per prediction and one or more token lists per reference segment. By default the score uses exact token matches.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">T</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">O</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mo>max</mo><mi>r</mi></msub><mfrac><mrow><msub><mi>P</mi><mrow><mi>i</mi><mi>r</mi></mrow></msub><msub><mi>R</mi><mrow><mi>i</mi><mi>r</mi></mrow></msub></mrow><mrow><mi>&#x003B1;</mi><msub><mi>P</mi><mrow><mi>i</mi><mi>r</mi></mrow></msub><mo>&#x0002B;</mo><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>&#x003B1;</mi><mo stretchy="false">&#x00029;</mo><msub><mi>R</mi><mrow><mi>i</mi><mi>r</mi></mrow></msub></mrow></mfrac><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><mi>&#x003B3;</mi><msup><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><msub><mi>c</mi><mrow><mi>i</mi><mi>r</mi></mrow></msub></mrow><mrow><msub><mi>m</mi><mrow><mi>i</mi><mi>r</mi></mrow></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mi>&#x003B2;</mi></msup><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`meteor(references, predictions, *, alpha=0.9, beta=3, gamma=0.5, stem_pairs=None, synonym_pairs=None)`

```python
references = [[['running', 'car']]]
predictions = [['runs', 'automobile']]
stem_pairs = [['running', 'run'], ['runs', 'run']]
synonym_pairs = [['automobile', 'car']]
rustscore.meteor(references=references, predictions=predictions, stem_pairs=stem_pairs, synonym_pairs=synonym_pairs)
```

```r
references <- list(list(list("running", "car")))
predictions <- matrix(c("runs", "automobile"), nrow = 1, byrow = TRUE)
stem_pairs <- matrix(c("running", "run", "runs", "run"), nrow = 2, byrow = TRUE)
synonym_pairs <- matrix(c("automobile", "car"), nrow = 1, byrow = TRUE)
rustscore::meteor(references = references, predictions = predictions, stem_pairs = stem_pairs, synonym_pairs = synonym_pairs)
```

Expected result is `0.9375`.

### competition_math

Apply the benchmark's notation rules to each answer pair. These include short fraction and square-root forms, certain units, and decimal one-half. Count exact equality after normalization. Malformed notation uses the original strings. Fractions are compared by their normalized terms.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>A</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">[</mo><mi>M</mi><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>M</mi><mo stretchy="false">&#x00028;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">]</mo></mrow></math></div>

`competition_math(references, predictions)`

```python
references = ['\\frac{1}{2}', '\\sqrt{2}', '\\frac{1}{2}']
predictions = ['.5', '\\sqrt2', '2/4']
rustscore.competition_math(references=references, predictions=predictions)
```

```r
references <- c("\\frac{1}{2}", "\\sqrt{2}", "\\frac{1}{2}")
predictions <- c(".5", "\\sqrt2", "2/4")
rustscore::competition_math(references = references, predictions = predictions)
```

Expected result is `0.66666667`.

### wiki_split

Combine SARI, SacreBLEU using 13a and exponential smoothing, and normalized exact match. Provide each original sentence as sources and the same number of reference strings for every prediction. Scores are on a 0–100 scale and return as parallel lists of names and values. Article removal uses Rust Unicode word boundaries, which can differ for some combining marks.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">R</mi><mi mathvariant="normal">I</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>100</mn></mrow><mrow><mn>12</mn><mi>N</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0002C;</mo><mi>k</mi></mrow></munder><mo stretchy="false">&#x00028;</mo><msubsup><mi>F</mi><mrow><mn>1</mn><mo>&#x0002C;</mo><mrow><mi mathvariant="normal">a</mi><mi mathvariant="normal">d</mi><mi mathvariant="normal">d</mi></mrow></mrow><mrow><mo stretchy="false">&#x00028;</mo><mi>i</mi><mo>&#x0002C;</mo><mi>k</mi><mo stretchy="false">&#x00029;</mo></mrow></msubsup><mo>&#x0002B;</mo><msubsup><mi>F</mi><mrow><mn>1</mn><mo>&#x0002C;</mo><mrow><mi mathvariant="normal">k</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">p</mi></mrow></mrow><mrow><mo stretchy="false">&#x00028;</mo><mi>i</mi><mo>&#x0002C;</mo><mi>k</mi><mo stretchy="false">&#x00029;</mo></mrow></msubsup><mo>&#x0002B;</mo><msubsup><mi>P</mi><mrow><mrow><mi mathvariant="normal">d</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">l</mi></mrow></mrow><mrow><mo stretchy="false">&#x00028;</mo><mi>i</mi><mo>&#x0002C;</mo><mi>k</mi><mo stretchy="false">&#x00029;</mo></mrow></msubsup><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace linebreak="newline" /><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">L</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x0003D;</mo><mn>100</mn><mspace width="0.167em" /><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">P</mi></mrow><mi>exp</mi><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>4</mn></mrow></mfrac><msubsup><mo>&#x02211;</mo><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mn>4</mn></msubsup><mi>log</mi><msub><mi>p</mi><mi>k</mi></msub><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mo>&#x0002C;</mo><mspace linebreak="newline" /><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">x</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">t</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>100</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">[</mo><mo>&#x02203;</mo><mi>r</mi><mi>:</mi><mspace width="0.167em" /><mi>M</mi><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>r</mi></mrow></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>M</mi><mo stretchy="false">&#x00028;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">]</mo></mrow></mrow></math></div>

`wiki_split(references, predictions, *, sources)`

```python
references = [['About 95 species are currently known .']]
predictions = ['About 95 you now get in .']
sources = ['About 95 species are currently accepted .']
rustscore.wiki_split(references=references, predictions=predictions, sources=sources)
```

```r
references <- matrix(c("About 95 species are currently known ."), nrow = 1, byrow = TRUE)
predictions <- c("About 95 you now get in .")
sources <- c("About 95 species are currently accepted .")
rustscore::wiki_split(references = references, predictions = predictions, sources = sources)
```

Expected result is `[[sari, sacrebleu, exact], [21.805556, 14.535768, 0]]`.

### evaluate_squad

Select the best normalized exact match and token F1 across a question's reference answers. Empty normalized answers give zero token F1. Align by position or provide both reference_ids and prediction_ids. Missing predictions count as zero. If a prediction ID is repeated, its last value is used. Return parallel lists of names and 0–100 scores. Article removal uses Rust Unicode word boundaries, which can differ for some combining marks.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">M</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>100</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mo>max</mo><mi>r</mi></msub><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">[</mo><mi>M</mi><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mrow><mi>i</mi><mi>r</mi></mrow></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>M</mi><mo stretchy="false">&#x00028;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">]</mo><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>F</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>100</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mo>max</mo><mi>r</mi></msub><mfrac><mrow><mn>2</mn><msub><mi>m</mi><mrow><mi>i</mi><mi>r</mi></mrow></msub></mrow><mrow><msub><mi>n</mi><mrow><mi>i</mi><mi>r</mi></mrow></msub><mo>&#x0002B;</mo><msub><mover accent="true"><mi>n</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`evaluate_squad(references, predictions, *, reference_ids=None, prediction_ids=None)`

```python
references = [['the'], ['A red apple'], ['blue']]
predictions = ['red apple', '!']
reference_ids = ['empty', 'fruit', 'missing']
prediction_ids = ['fruit', 'empty']
rustscore.evaluate_squad(references=references, predictions=predictions, reference_ids=reference_ids, prediction_ids=prediction_ids)
```

```r
references <- matrix(c("the", "A red apple", "blue"), nrow = 3, byrow = TRUE)
predictions <- c("red apple", "!")
reference_ids <- c("empty", "fruit", "missing")
prediction_ids <- c("fruit", "empty")
rustscore::evaluate_squad(references = references, predictions = predictions, reference_ids = reference_ids, prediction_ids = prediction_ids)
```

Expected result is `[[exact_match, f1], [66.666667, 33.333333]]`.

### evaluate_wer

Collapse whitespace runs of at least two code points, trim edges, split words on ASCII spaces, and divide total segment edits by total reference words. A single internal tab stays inside a word. concatenate_texts=True follows JiWER corpus mode and retains segment boundaries. In this mode an all-silent reference corpus returns the number of inserted words.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">W</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></msubsup><msub><mi>d</mi><mrow><mrow><mi mathvariant="normal">w</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub><mo stretchy="false">&#x00028;</mo><msub><mi>r</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>h</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></msubsup><mo stretchy="false">&#x0007C;</mo><msub><mi>r</mi><mi>i</mi></msub><msub><mo stretchy="false">&#x0007C;</mo><mrow><mrow><mi mathvariant="normal">w</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">d</mi></mrow></mrow></msub></mrow></mfrac></mrow></math></div>

`evaluate_wer(references, predictions, *, concatenate_texts=False)`

```python
references = ['\t a\tb  c ', '']
predictions = ['a b c', 'extra words']
rustscore.evaluate_wer(references=references, predictions=predictions)
```

```r
references <- c("\t a\tb  c ", "")
predictions <- c("a b c", "extra words")
rustscore::evaluate_wer(references = references, predictions = predictions)
```

Expected result is `2`.

### evaluate_cer

Trim surrounding whitespace, count edits over Unicode code points, and divide by the total number of reference characters. Internal whitespace counts. concatenate_texts=True follows JiWER corpus mode and retains segment boundaries. In this mode an all-silent reference corpus returns the number of inserted characters.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></msubsup><msub><mi>d</mi><mrow><mrow><mi mathvariant="normal">c</mi><mi mathvariant="normal">h</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">r</mi></mrow></mrow></msub><mo stretchy="false">&#x00028;</mo><msub><mi>r</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>h</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></msubsup><mo stretchy="false">&#x0007C;</mo><msub><mi>r</mi><mi>i</mi></msub><msub><mo stretchy="false">&#x0007C;</mo><mrow><mrow><mi mathvariant="normal">c</mi><mi mathvariant="normal">h</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">r</mi></mrow></mrow></msub></mrow></mfrac></mrow></math></div>

`evaluate_cer(references, predictions, *, concatenate_texts=False)`

```python
references = [' café ', '']
predictions = ['cafe', 'é']
rustscore.evaluate_cer(references=references, predictions=predictions)
```

```r
references <- c(" café ", "")
predictions <- c("cafe", "é")
rustscore::evaluate_cer(references = references, predictions = predictions)
```

Expected result is `0.5`.

### evaluate_chrf

Choose the highest-scoring reference per segment, keeping the first on ties. Aggregate per-order matches and counts across the selected pairs. By default average precision and recall over orders present on both sides before applying F-beta. With eps_smoothing=True average per-order F-beta with epsilon smoothing. Set word_order to zero for chrF or a positive number to add punctuation-aware word n-grams. Lowercasing uses Unicode 15.1, matching the Python 3.13 oracle. Returns the score on the 0–100 scale.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">c</mi><mi mathvariant="normal">h</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">F</mi></mrow><mrow><mi>&#x003B2;</mi></mrow></msub><mo>&#x0003D;</mo><mn>100</mn><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x0002B;</mo><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo><mover><mrow><mi>P</mi></mrow><mo stretchy="true">&#x000AF;</mo></mover><mover><mrow><mi>R</mi></mrow><mo stretchy="true">&#x000AF;</mo></mover></mrow><mrow><msup><mi>&#x003B2;</mi><mn>2</mn></msup><mover><mrow><mi>P</mi></mrow><mo stretchy="true">&#x000AF;</mo></mover><mo>&#x0002B;</mo><mover><mrow><mi>R</mi></mrow><mo stretchy="true">&#x000AF;</mo></mover></mrow></mfrac></mrow></math></div>

`evaluate_chrf(references, predictions, *, char_order=6, word_order=0, beta=2, lowercase=False, whitespace=False, eps_smoothing=False)`

```python
references = [['abd']]
predictions = ['abc']
rustscore.evaluate_chrf(references=references, predictions=predictions)
```

```r
references <- matrix(c("abd"), nrow = 1, byrow = TRUE)
predictions <- c("abc")
rustscore::evaluate_chrf(references = references, predictions = predictions)
```

Expected result is `38.888889`.

### evaluate_exact_agreement

Average the indicator of equality for each pair of predictions. Empty paired vectors return NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>A</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>a</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mi>b</mi><mi>i</mi></msub><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`evaluate_exact_agreement(predictions1, predictions2)`

```python
predictions1 = [1, 4, 2]
predictions2 = [1, 2, 2]
rustscore.evaluate_exact_agreement(predictions1=predictions1, predictions2=predictions2)
```

```r
predictions1 <- c(1, 4, 2)
predictions2 <- c(1, 2, 2)
rustscore::evaluate_exact_agreement(predictions1 = predictions1, predictions2 = predictions2)
```

Expected result is `0.66666667`.

## Audio comparison

### signal_noise_ratio

Take ten times the base-ten logarithm of the stabilized reference energy divided by stabilized residual energy. The last axis is time. Optional centering subtracts the mean from each signal. The default stabilization uses float64 machine epsilon. Leading axes are returned unless reduction is mean.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mn>10</mn><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mo>&#x02016;</mo><mi>x</mi><msup><mo>&#x02016;</mo><mn>2</mn></msup><mo>&#x0002B;</mo><mi>&#x003F5;</mi></mrow><mrow><mo>&#x02016;</mo><mi>x</mi><mo>&#x02212;</mo><mover accent="true"><mrow><mi>x</mi></mrow><mo>&#x0005E;</mo></mover><msup><mo>&#x02016;</mo><mn>2</mn></msup><mo>&#x0002B;</mo><mi>&#x003F5;</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`signal_noise_ratio(reference_signal, estimated_signal, *, zero_mean=False, epsilon=2.220446049250313e-16, reduction='none')`

Aliases include `snr`.

```python
reference_signal = [3, -0.5, 2, 7]
estimated_signal = [2.5, 0, 2, 8]
rustscore.signal_noise_ratio(reference_signal=reference_signal, estimated_signal=estimated_signal)
```

```r
reference_signal <- c(3, -0.5, 2, 7)
estimated_signal <- c(2.5, 0, 2, 8)
rustscore::signal_noise_ratio(reference_signal = reference_signal, estimated_signal = estimated_signal)
```

Expected result is `16.180481`.

### scale_invariant_signal_noise_ratio

Center both signals along the last axis, then project the estimate onto the centered reference. Express the stabilized projected energy divided by stabilized residual energy in decibels.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">I</mi><mtext>-</mtext><mi mathvariant="normal">S</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">I</mi><mtext>-</mtext><mi mathvariant="normal">S</mi><mi mathvariant="normal">D</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo>&#x02212;</mo><mover><mrow><mi>x</mi></mrow><mo stretchy="true">&#x000AF;</mo></mover><mo>&#x0002C;</mo><mover accent="true"><mrow><mi>x</mi></mrow><mo>&#x0005E;</mo></mover><mo>&#x02212;</mo><mover><mrow><mover accent="true"><mrow><mi>x</mi></mrow><mo>&#x0005E;</mo></mover></mrow><mo accent="true">&#x02015;</mo></mover><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`scale_invariant_signal_noise_ratio(reference_signal, estimated_signal, *, epsilon=2.220446049250313e-16, reduction='none')`

Aliases include `si_snr`.

```python
reference_signal = [3, -0.5, 2, 7]
estimated_signal = [2.5, 0, 2, 8]
rustscore.scale_invariant_signal_noise_ratio(reference_signal=reference_signal, estimated_signal=estimated_signal)
```

```r
reference_signal <- c(3, -0.5, 2, 7)
estimated_signal <- c(2.5, 0, 2, 8)
rustscore::scale_invariant_signal_noise_ratio(reference_signal = reference_signal, estimated_signal = estimated_signal)
```

Expected result is `15.091756`.

### scale_invariant_signal_distortion_ratio

Fit a single scale to the reference along the last axis using its stabilized inner product with the estimate. Compare stabilized projected energy to stabilized residual energy in decibels. Centering is optional.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>&#x003B1;</mi><mo>&#x0003D;</mo><mfrac><mrow><mi>&#x027E8;</mi><mi>x</mi><mo>&#x0002C;</mo><mover accent="true"><mrow><mi>x</mi></mrow><mo>&#x0005E;</mo></mover><mi>&#x027E9;</mi><mo>&#x0002B;</mo><mi>&#x003F5;</mi></mrow><mrow><mo>&#x02016;</mo><mi>x</mi><msup><mo>&#x02016;</mo><mn>2</mn></msup><mo>&#x0002B;</mo><mi>&#x003F5;</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="2em" /><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">I</mi><mtext>-</mtext><mi mathvariant="normal">S</mi><mi mathvariant="normal">D</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mn>10</mn><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mo>&#x02016;</mo><mi>&#x003B1;</mi><mi>x</mi><msup><mo>&#x02016;</mo><mn>2</mn></msup><mo>&#x0002B;</mo><mi>&#x003F5;</mi></mrow><mrow><mo>&#x02016;</mo><mi>&#x003B1;</mi><mi>x</mi><mo>&#x02212;</mo><mover accent="true"><mrow><mi>x</mi></mrow><mo>&#x0005E;</mo></mover><msup><mo>&#x02016;</mo><mn>2</mn></msup><mo>&#x0002B;</mo><mi>&#x003F5;</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`scale_invariant_signal_distortion_ratio(reference_signal, estimated_signal, *, zero_mean=False, epsilon=2.220446049250313e-16, reduction='none')`

Aliases include `si_sdr`.

```python
reference_signal = [3, -0.5, 2, 7]
estimated_signal = [2.5, 0, 2, 8]
rustscore.scale_invariant_signal_distortion_ratio(reference_signal=reference_signal, estimated_signal=estimated_signal)
```

```r
reference_signal <- c(3, -0.5, 2, 7)
estimated_signal <- c(2.5, 0, 2, 8)
rustscore::scale_invariant_signal_distortion_ratio(reference_signal = reference_signal, estimated_signal = estimated_signal)
```

Expected result is `18.402992`.

### source_aggregated_signal_distortion_ratio

Inputs end in speaker and time axes. Pool reference and residual power across every aligned speaker and time sample. A single shared gain projects the estimate onto the joint reference by default. Optional centering subtracts a separate mean for each speaker.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">A</mi><mtext>-</mtext><mi mathvariant="normal">S</mi><mi mathvariant="normal">D</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mn>10</mn><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>c</mi></msub><mo>&#x02016;</mo><mi>&#x003B1;</mi><msub><mi>x</mi><mi>c</mi></msub><msup><mo>&#x02016;</mo><mn>2</mn></msup><mo>&#x0002B;</mo><mi>&#x003F5;</mi></mrow><mrow><msub><mo>&#x02211;</mo><mi>c</mi></msub><mo>&#x02016;</mo><mi>&#x003B1;</mi><msub><mi>x</mi><mi>c</mi></msub><mo>&#x02212;</mo><msub><mover accent="true"><mrow><mi>x</mi></mrow><mo>&#x0005E;</mo></mover><mi>c</mi></msub><msup><mo>&#x02016;</mo><mn>2</mn></msup><mo>&#x0002B;</mo><mi>&#x003F5;</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`source_aggregated_signal_distortion_ratio(reference_signal, estimated_signal, *, scale_invariant=True, zero_mean=False, epsilon=2.220446049250313e-16, reduction='none')`

Aliases include `sa_sdr`.

```python
reference_signal = [[1, -1, 0], [0, 2, -2]]
estimated_signal = [[2, -1, 0.2], [0.3, 1.2, -1.8]]
rustscore.source_aggregated_signal_distortion_ratio(reference_signal=reference_signal, estimated_signal=estimated_signal)
```

```r
reference_signal <- matrix(c(1, -1, 0, 0, 2, -2), nrow = 2, byrow = TRUE)
estimated_signal <- matrix(c(2, -1, 0.2, 0.3, 1.2, -1.8), nrow = 2, byrow = TRUE)
rustscore::source_aggregated_signal_distortion_ratio(reference_signal = reference_signal, estimated_signal = estimated_signal)
```

Expected result is `6.7548891`.

### complex_scale_invariant_signal_noise_ratio

Inputs end in frequency, time and a two-element real/imaginary axis. Flatten those three axes and apply the real scale-invariant projection used by TorchMetrics. The caller supplies the frequency representation.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">C</mi><mtext>-</mtext><mi mathvariant="normal">S</mi><mi mathvariant="normal">I</mi><mtext>-</mtext><mi mathvariant="normal">S</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">I</mi><mtext>-</mtext><mi mathvariant="normal">S</mi><mi mathvariant="normal">D</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mo>vec</mo><mo stretchy="false">[</mo><mi>&#x0211C;</mi><mi>X</mi><mo>&#x0002C;</mo><mi>&#x02111;</mi><mi>X</mi><mo stretchy="false">]</mo><mo>&#x0002C;</mo><mo>vec</mo><mo stretchy="false">[</mo><mi>&#x0211C;</mi><mover accent="true"><mrow><mi>X</mi></mrow><mo>&#x0005E;</mo></mover><mo>&#x0002C;</mo><mi>&#x02111;</mi><mover accent="true"><mrow><mi>X</mi></mrow><mo>&#x0005E;</mo></mover><mo stretchy="false">]</mo><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`complex_scale_invariant_signal_noise_ratio(reference_signal, estimated_signal, *, zero_mean=False, epsilon=2.220446049250313e-16, reduction='none')`

Aliases include `complex_si_snr`.

```python
reference_signal = [[[1, 0], [0, 1]]]
estimated_signal = [[[0.5, 0.1], [0, 1.2]]]
rustscore.complex_scale_invariant_signal_noise_ratio(reference_signal=reference_signal, estimated_signal=estimated_signal)
```

```r
reference_signal <- list(list(list(1, 0), list(0, 1)))
estimated_signal <- list(list(list(0.5, 0.1), list(0, 1.2)))
rustscore::complex_scale_invariant_signal_noise_ratio(reference_signal = reference_signal, estimated_signal = estimated_signal)
```

Expected result is `7.5332767`.

### signal_distortion_ratio

Normalize each waveform and fit the reference distortion filter using the autocorrelation Toeplitz system. Divide the resulting coherence by one minus coherence and convert to decibels. The direct solver supports optional centering, diagonal loading and batched waveforms. Conjugate-gradient mode remains pending.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>h</mi><mo>&#x0003D;</mo><mo stretchy="false">&#x00028;</mo><mi>R</mi><mo>&#x0002B;</mo><mi>&#x003BB;</mi><mi>I</mi><msup><mo stretchy="false">&#x00029;</mo><mrow><mo>&#x02212;</mo><mn>1</mn></mrow></msup><mi>b</mi><mo>&#x0002C;</mo><mspace width="2em" /><mi>c</mi><mo>&#x0003D;</mo><msup><mi>b</mi><mo>&#x022A4;</mo></msup><mi>h</mi><mo>&#x0002C;</mo><mspace width="2em" /><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">D</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mn>10</mn><msub><mi>log</mi><mrow><mn>10</mn></mrow></msub><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mi>c</mi></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><mi>c</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`signal_distortion_ratio(reference_signal, estimated_signal, *, filter_length=512, zero_mean=False, load_diag=None, reduction='none')`

Aliases include `sdr`.

```python
reference_signal = [1, 2, 3, 0]
estimated_signal = [2.1, 0.9, -1, 1.6]
rustscore.signal_distortion_ratio(reference_signal=reference_signal, estimated_signal=estimated_signal, filter_length=2)
```

```r
reference_signal <- c(1, 2, 3, 0)
estimated_signal <- c(2.1, 0.9, -1, 1.6)
rustscore::signal_distortion_ratio(reference_signal = reference_signal, estimated_signal = estimated_signal, filter_length = 2)
```

Expected result is `-8.2871464`.

### short_time_objective_intelligibility

Resample the aligned waveforms to 10 kHz, remove silent reference frames, and compare 30-frame third-octave envelopes after normalization and clipping. Waveform time is the final axis. Signals with fewer than 30 analysis frames return 1e-5. The extended normalization is available as extended_short_time_objective_intelligibility.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">T</mi><mi mathvariant="normal">O</mi><mi mathvariant="normal">I</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>J</mi><mi>M</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mi>J</mi></munderover><munderover><mo>&#x02211;</mo><mrow><mi>m</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mi>M</mi></munderover><mo>corr</mo><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mrow><mi>j</mi><mo>&#x0002C;</mo><mi>m</mi></mrow></msub><mo>&#x0002C;</mo><msub><mover><mi>y</mi><mo>&#x0007E;</mo></mover><mrow><mi>j</mi><mo>&#x0002C;</mo><mi>m</mi></mrow></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`short_time_objective_intelligibility(reference_signal, estimated_signal, *, fs, reduction='none')`

Aliases include `stoi`.

```python
reference_signal = [0, 1, 0, -1]
estimated_signal = [0, 0.8, 0.1, -0.9]
rustscore.short_time_objective_intelligibility(reference_signal=reference_signal, estimated_signal=estimated_signal, fs=10000)
```

```r
reference_signal <- c(0, 1, 0, -1)
estimated_signal <- c(0, 0.8, 0.1, -0.9)
rustscore::short_time_objective_intelligibility(reference_signal = reference_signal, estimated_signal = estimated_signal, fs = 10000)
```

Expected result is `1e-05`.

### extended_short_time_objective_intelligibility

Resample aligned waveforms to 10 kHz and remove silent reference frames. In each 30-frame third-octave segment, center and normalize each frequency band across time, then each frame across bands. Average the inner products of normalized frames. A zero-norm row or column contributes zero under the deterministic policy. Pystoi adds random jitter at machine-epsilon scale, which can change scores on degenerate windows. Fewer than 30 analysis frames return 1e-5. Waveform time is the final axis.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">T</mi><mi mathvariant="normal">O</mi><mi mathvariant="normal">I</mi></mrow><mo>&#x0003D;</mo><mfrac><mn>1</mn><mrow><mi>J</mi><mi>T</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>J</mi></mrow></munderover><munderover><mo>&#x02211;</mo><mrow><mi>t</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>T</mi></mrow></munderover><mi>&#x027E8;</mi><msub><mover><mrow><mi>X</mi></mrow><mo stretchy="false">&#x0007E;</mo></mover><mrow><mi>j</mi><mi>t</mi></mrow></msub><mo>&#x0002C;</mo><msub><mover><mrow><mi>Y</mi></mrow><mo stretchy="false">&#x0007E;</mo></mover><mrow><mi>j</mi><mi>t</mi></mrow></msub><mi>&#x027E9;</mi><mo>&#x0002C;</mo><mspace width="1em" /><mi>T</mi><mo>&#x0003D;</mo><mn>30</mn></mrow></math></div>

`extended_short_time_objective_intelligibility(reference_signal, estimated_signal, *, fs, reduction='none')`

Aliases include `estoi`.

```python
reference_signal = [0, 0.5, -0.4, 0.3, 0]
estimated_signal = [0, 0.4, -0.3, 0.2, 0]
rustscore.extended_short_time_objective_intelligibility(reference_signal=reference_signal, estimated_signal=estimated_signal, fs=10000)
```

```r
reference_signal <- c(0, 0.5, -0.4, 0.3, 0)
estimated_signal <- c(0, 0.4, -0.3, 0.2, 0)
rustscore::extended_short_time_objective_intelligibility(reference_signal = reference_signal, estimated_signal = estimated_signal, fs = 10000)
```

Expected result is `1e-05`.

### dnsmos_p835_postprocess

Apply the standard or personalized TorchMetrics calibration polynomial to each raw P.835 signal, background, and overall score. Average the calibrated scores across windows and include the mean of the P.808 scores unchanged. Return [P.808, signal, background, overall]. P.835 must have the P.808 shape followed by a final axis of length three. The last P.808 axis indexes windows and preceding axes index independent utterances. This entry point takes model outputs. Waveform preprocessing and model inference belong to the full DNSMOS metric.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>s</mi><mi>c</mi></msub><mo>&#x0003D;</mo><mfrac><mn>1</mn><mi>W</mi></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>W</mi></mrow></munderover><msub><mi>f</mi><mi>c</mi></msub><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mrow><mi>i</mi><mi>c</mi></mrow></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>f</mi><mrow><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">.808</mi></mrow></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>x</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>x</mi></mrow></math></div>

`dnsmos_p835_postprocess(p808_scores, p835_scores, *, personalized=False)`

```python
p808_scores = [2, 3.5, 4]
p835_scores = [[2.2, 1.1, 2.6], [3.8, 4.2, 3.1], [4.6, 2.3, 4.4]]
rustscore.dnsmos_p835_postprocess(p808_scores=p808_scores, p835_scores=p835_scores)
```

```r
p808_scores <- c(2, 3.5, 4)
p835_scores <- matrix(c(2.2, 1.1, 2.6, 3.8, 4.2, 3.1, 4.6, 2.3, 4.4), nrow = 3, byrow = TRUE)
rustscore::dnsmos_p835_postprocess(p808_scores = p808_scores, p835_scores = p835_scores)
```

Expected result is `[3.1666667, 3.1869238, 2.6209853, 2.9955588]`.

### speech_reverberation_modulation_energy_ratio

Estimate acoustic envelopes with four second-order gammatone sections and a Hilbert transform when fast=False. With fast=True, use a 10 ms Hann-windowed magnitude FFT, a 2.5 ms hop, and gammatone response weights, following Gammatone 1.0.3. Filter either set of envelopes into eight modulation bands. Average squared windowed modulation amplitudes over 256 ms frames with a 64 ms hop. Divide energy in the first four bands by the selected higher-band energy. Select the higher bands using the acoustic bandwidth that first exceeds 90% of energy. Set norm=True for 30 dB energy normalization. The default max_cf is 128 Hz with norm=False and 30 Hz with norm=True. Waveform time is the final axis. A single waveform returns a one-element score vector. The FFT mode is available since 0.13.0.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">S</mi><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>c</mi></msub><msubsup><mo>&#x02211;</mo><mrow><mi>m</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mn>4</mn></mrow></msubsup><msub><mover><mi>E</mi><mo stretchy="true">&#x000AF;</mo></mover><mrow><mi>c</mi><mo>&#x0002C;</mo><mi>m</mi></mrow></msub></mrow><mrow><msub><mo>&#x02211;</mo><mi>c</mi></msub><msubsup><mo>&#x02211;</mo><mrow><mi>m</mi><mo>&#x0003D;</mo><mn>5</mn></mrow><mrow><msup><mi>m</mi><mo>&#x0002A;</mo></msup></mrow></msubsup><msub><mover><mi>E</mi><mo stretchy="true">&#x000AF;</mo></mover><mrow><mi>c</mi><mo>&#x0002C;</mo><mi>m</mi></mrow></msub></mrow></mfrac></mrow></math></div>

`speech_reverberation_modulation_energy_ratio(waveform, fs, *, n_cochlear_filters=23, low_freq=125, min_cf=4, max_cf=None, norm=False, fast=False)`

Aliases include `srmr`.

```python
waveform = [-0.24454365079365079, -0.2261904761904762, -0.2078373015873016, -0.18948412698412698, -0.17113095238095238, -0.1527777777777778, -0.13442460317460317, -0.11607142857142858, -0.09771825396825397, -0.07936507936507936, -0.06101190476190476, -0.04265873015873016, -0.024305555555555556, -0.005952380952380952, 0.01240079365079365, 0.030753968253968252, 0.049107142857142856, 0.06746031746031746, 0.08581349206349206, 0.10416666666666667, 0.12251984126984126, 0.14087301587301587, 0.15922619047619047, 0.1775793650793651, 0.19593253968253968, 0.21428571428571427, 0.2326388888888889, -0.24950396825396826, -0.23115079365079366, -0.21279761904761904, -0.19444444444444445, -0.17609126984126985, -0.15773809523809523, -0.13938492063492064, -0.12103174603174603, -0.10267857142857142, -0.08432539682539683, -0.06597222222222222, -0.047619047619047616, -0.029265873015873016, -0.010912698412698412, 0.00744047619047619, 0.025793650793650792, 0.0441468253968254, 0.0625, 0.08085317460317461, 0.0992063492063492, 0.11755952380952381]
fs = 125
rustscore.speech_reverberation_modulation_energy_ratio(waveform=waveform, fs=fs, n_cochlear_filters=4, low_freq=15, min_cf=2, max_cf=16)
```

```r
waveform <- c(-0.24454365079365079, -0.2261904761904762, -0.2078373015873016, -0.18948412698412698, -0.17113095238095238, -0.1527777777777778, -0.13442460317460317, -0.11607142857142858, -0.09771825396825397, -0.07936507936507936, -0.06101190476190476, -0.04265873015873016, -0.024305555555555556, -0.005952380952380952, 0.01240079365079365, 0.030753968253968252, 0.049107142857142856, 0.06746031746031746, 0.08581349206349206, 0.10416666666666667, 0.12251984126984126, 0.14087301587301587, 0.15922619047619047, 0.1775793650793651, 0.19593253968253968, 0.21428571428571427, 0.2326388888888889, -0.24950396825396826, -0.23115079365079366, -0.21279761904761904, -0.19444444444444445, -0.17609126984126985, -0.15773809523809523, -0.13938492063492064, -0.12103174603174603, -0.10267857142857142, -0.08432539682539683, -0.06597222222222222, -0.047619047619047616, -0.029265873015873016, -0.010912698412698412, 0.00744047619047619, 0.025793650793650792, 0.0441468253968254, 0.0625, 0.08085317460317461, 0.0992063492063492, 0.11755952380952381)
fs <- 125
rustscore::speech_reverberation_modulation_energy_ratio(waveform = waveform, fs = fs, n_cochlear_filters = 4, low_freq = 15, min_cf = 2, max_cf = 16)
```

Expected result is `[0.58910536]`.

The absolute tolerance for this example is `1e-08`.

## Generation evaluation

### pass_at_k

Average the unbiased pass@k estimator over tasks. Supply independent test outcomes aggregated into one passed count and one attempt count per task. Every task needs at least k attempts. The calculation matches the estimator used by HumanEval and Evaluate code_eval. Run candidate tests in your evaluation system and pass only their counts to RustScore.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">@</mi></mrow><mi>k</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>M</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mi>M</mi></munderover><mrow><mo stretchy="true" fence="true" form="prefix">[</mo><mn>1</mn><mo>&#x02212;</mo><mfrac><mrow><mo minsize="2.047em" maxsize="2.047em">&#x00028;</mo><mfrac linethickness="0"><mrow><msub><mi>n</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>c</mi><mi>i</mi></msub></mrow><mrow><mi>k</mi></mrow></mfrac><mo minsize="2.047em" maxsize="2.047em">&#x00029;</mo></mrow><mrow><mo minsize="2.047em" maxsize="2.047em">&#x00028;</mo><mfrac linethickness="0"><mrow><msub><mi>n</mi><mi>i</mi></msub></mrow><mrow><mi>k</mi></mrow></mfrac><mo minsize="2.047em" maxsize="2.047em">&#x00029;</mo></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">]</mo></mrow></mrow></math></div>

`pass_at_k(passed, attempts, *, k)`

```python
passed = [1, 3, 0]
attempts = [5, 6, 8]
rustscore.pass_at_k(passed=passed, attempts=attempts, k=2)
```

```r
passed <- c(1, 3, 0)
attempts <- c(5, 6, 8)
rustscore::pass_at_k(passed = passed, attempts = attempts, k = 2)
```

Expected result is `0.4`.

### perplexity

Exponentiate the mean negative log probability of the zero-based target tokens. Use a tokens-by-vocabulary matrix for one sequence or a batch with an initial sequence axis. Each target sequence has a matching logits row per token. Align logits with the next token before calling, and pass ignore_index to mask padding. Token pooling matches the TorchMetrics aggregation. Sequence pooling averages per-sequence perplexities, and none returns one score per sequence. Use the same checkpoint, tokenizer, sequence boundaries, and truncation to compare scores.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">L</mi></mrow><mo>&#x0003D;</mo><mi>exp</mi><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mo>&#x02212;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mo stretchy="false">&#x0007C;</mo><mi>I</mi><mo stretchy="false">&#x0007C;</mo></mrow></mfrac><msub><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x02208;</mo><mi>I</mi></mrow></msub><mi>log</mi><mi>p</mi><mo stretchy="false">&#x00028;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`perplexity(target_tokens, logits, *, ignore_index=None, pooling='token')`

```python
target_tokens = [[0, -100], [0, 1]]
logits = [[[1000, 1000], [-99, 99]], [[0, 0], [0, 0]]]
rustscore.perplexity(target_tokens=target_tokens, logits=logits, ignore_index=-100)
```

```r
target_tokens <- matrix(c(0, -100, 0, 1), nrow = 2, byrow = TRUE)
logits <- list(list(list(1000, 1000), list(-99, 99)), list(list(0, 0), list(0, 0)))
rustscore::perplexity(target_tokens = target_tokens, logits = logits, ignore_index = -100)
```

Expected result is `2`.

### distinct_n

Divide the number of unique n-grams by the number of n-gram occurrences in the corpus. Token boundaries follow Unicode whitespace. Letter case and punctuation are retained. N-grams stay inside a text. The numerical zero indicates there were no n-grams at the requested order.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">D</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">t</mi></mrow><mi>n</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><mo stretchy="false">&#x0007C;</mo><mrow><mi mathvariant="normal">u</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">q</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">e</mi></mrow><mo stretchy="false">&#x00028;</mo><msub><mi>G</mi><mi>n</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007C;</mo></mrow><mrow><mo stretchy="false">&#x0007C;</mo><msub><mi>G</mi><mi>n</mi></msub><mo stretchy="false">&#x0007C;</mo></mrow></mfrac></mrow></math></div>

`distinct_n(generated_texts, *, n=2)`

```python
generated_texts = ['a b a b', 'b a']
rustscore.distinct_n(generated_texts=generated_texts)
```

```r
generated_texts <- c("a b a b", "b a")
rustscore::distinct_n(generated_texts = generated_texts)
```

Expected result is `0.5`.

### bertscore_from_embeddings

For each predicted token take its largest cosine similarity to an eligible reference token, then average for precision. Reverse the roles for recall and calculate the harmonic mean. Supply contextual embeddings from the same checkpoint, tokenizer, and hidden layer for both texts. For the standard English RoBERTa-large protocol use layer 17. Remove padding and special tokens before scoring. Weights replace uniform averaging and may carry corpus IDF. The result is [precision, recall, F1] before optional model-specific rescaling. An empty eligible token set gives three zeros.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>j</mi></munder><msub><mi>w</mi><mi>j</mi></msub><msub><mo>max</mo><mi>i</mi></msub><mi>cos</mi><mo stretchy="false">&#x00028;</mo><msub><mi>a</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>b</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="1em" /><mi>R</mi><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mi>v</mi><mi>i</mi></msub><msub><mo>max</mo><mi>j</mi></msub><mi>cos</mi><mo stretchy="false">&#x00028;</mo><msub><mi>a</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>b</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>F</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mi>P</mi><mi>R</mi></mrow><mrow><mi>P</mi><mo>&#x0002B;</mo><mi>R</mi></mrow></mfrac></mrow></math></div>

`bertscore_from_embeddings(reference_embeddings, predicted_embeddings, *, reference_weights=None, prediction_weights=None)`

```python
reference_embeddings = [[1, 0], [0, 1]]
predicted_embeddings = [[9, 0]]
reference_weights = [1, 3]
rustscore.bertscore_from_embeddings(reference_embeddings=reference_embeddings, predicted_embeddings=predicted_embeddings, reference_weights=reference_weights)
```

```r
reference_embeddings <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
predicted_embeddings <- matrix(c(9, 0), nrow = 1, byrow = TRUE)
reference_weights <- c(1, 3)
rustscore::bertscore_from_embeddings(reference_embeddings = reference_embeddings, predicted_embeddings = predicted_embeddings, reference_weights = reference_weights)
```

Expected result is `[1, 0.25, 0.4]`.

## Multimodal evaluation

### clip_score_from_embeddings

Compute cosine similarity in each aligned pair, average across pairs, multiply by 100, and floor the result at zero. Supply projected text or image embeddings from the same CLIP checkpoint. TorchMetrics defaults to openai/clip-vit-large-patch14; use its matching image processor or tokenizer for both sets.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mo>max</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mn>0</mn><mo>&#x0002C;</mo><mfrac><mrow><mn>100</mn></mrow><mrow><mi>N</mi></mrow></mfrac><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mi>N</mi></msubsup><mi>cos</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`clip_score_from_embeddings(source_embeddings, target_embeddings)`

```python
source_embeddings = [[1, 0], [1, 0]]
target_embeddings = [[1, 0], [0, 1]]
rustscore.clip_score_from_embeddings(source_embeddings=source_embeddings, target_embeddings=target_embeddings)
```

```r
source_embeddings <- matrix(c(1, 0, 1, 0), nrow = 2, byrow = TRUE)
target_embeddings <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
rustscore::clip_score_from_embeddings(source_embeddings = source_embeddings, target_embeddings = target_embeddings)
```

Expected result is `50`.

### clip_iqa_from_embeddings

Apply a two-way softmax to scaled cosine similarities for each prompt pair and return the positive probability. Supply prompt features as alternating positive and negative rows. The result has one row per image and one column per prompt pair. Keep the prompts, checkpoint, and preprocessing fixed. For the CLIP-IQA quality prompt, use Good photo. and Bad photo. as the positive and negative texts.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>q</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mn>1</mn><mo>&#x0002B;</mo><mi>exp</mi><mo stretchy="false">&#x00028;</mo><mn>100</mn><mo stretchy="false">[</mo><mi>cos</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>b</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>cos</mi><mo stretchy="false">&#x00028;</mo><msub><mi>x</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>a</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><mo stretchy="false">]</mo><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`clip_iqa_from_embeddings(image_embeddings, prompt_embeddings)`

```python
image_embeddings = [[1, 0], [0, 1]]
prompt_embeddings = [[1, 0], [1, 0]]
rustscore.clip_iqa_from_embeddings(image_embeddings=image_embeddings, prompt_embeddings=prompt_embeddings)
```

```r
image_embeddings <- matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE)
prompt_embeddings <- matrix(c(1, 0, 1, 0), nrow = 2, byrow = TRUE)
rustscore::clip_iqa_from_embeddings(image_embeddings = image_embeddings, prompt_embeddings = prompt_embeddings)
```

Expected result is `[[0.5], [0.5]]`.

### lip_vertex_error

For each common frame, find the largest squared XYZ error over the zero-based vertex indices in mouth_map. Average those errors over the shared prefix if the clips have different lengths. Supply both meshes in frames-by-vertices-by-XYZ order and use the same coordinate scale.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">L</mi><mi mathvariant="normal">V</mi><mi mathvariant="normal">E</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>T</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>t</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mi>T</mi></munderover><msub><mo>max</mo><mrow><mi>v</mi><mo>&#x02208;</mo><mi>M</mi></mrow></msub><mo>&#x02016;</mo><msub><mi>x</mi><mrow><mi>t</mi><mo>&#x0002C;</mo><mi>v</mi></mrow></msub><mo>&#x02212;</mo><msub><mi>y</mi><mrow><mi>t</mi><mo>&#x0002C;</mo><mi>v</mi></mrow></msub><msubsup><mo>&#x02016;</mo><mn>2</mn><mn>2</mn></msubsup></mrow></math></div>

`lip_vertex_error(reference_vertices, predicted_vertices, *, mouth_map)`

```python
reference_vertices = [[[0, 0, 0]], [[0, 0, 0]]]
predicted_vertices = [[[1, 0, 0]], [[0, 2, 0]]]
mouth_map = [0]
rustscore.lip_vertex_error(reference_vertices=reference_vertices, predicted_vertices=predicted_vertices, mouth_map=mouth_map)
```

```r
reference_vertices <- list(list(list(0, 0, 0)), list(list(0, 0, 0)))
predicted_vertices <- list(list(list(1, 0, 0)), list(list(0, 2, 0)))
mouth_map <- c(0)
rustscore::lip_vertex_error(reference_vertices = reference_vertices, predicted_vertices = predicted_vertices, mouth_map = mouth_map)
```

Expected result is `2.5`.

## Information retrieval

### retrieval_precision

Divide relevant documents with positive scores in the retrieved prefix by the requested cutoff. Adaptive k caps the denominator at query size. Inputs are rectangular, aligned arrays. Indexes optionally group documents by query. Position-based metrics keep input order for tied scores, while TorchMetrics may rank ties differently.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>k</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>k</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>k</mi></mrow></munderover><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>r</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002C;</mo><mtext>&#x000A0;</mtext><msub><mi>s</mi><mi>i</mi></msub><mo>&#x0003E;</mo><mn>0</mn><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`retrieval_precision(relevance, scores, *, top_k=None, adaptive_k=False, indexes=None, ignore_index=None, empty_target_action='neg', aggregation='mean')`

```python
relevance = [1, 0, 1]
scores = [0.2, 0.3, 0.5]
rustscore.retrieval_precision(relevance=relevance, scores=scores, top_k=2)
```

```r
relevance <- c(1, 0, 1)
scores <- c(0.2, 0.3, 0.5)
rustscore::retrieval_precision(relevance = relevance, scores = scores, top_k = 2)
```

Expected result is `0.5`.

### retrieval_recall

Divide relevant documents with positive scores in the retrieved prefix by all relevant documents in the query. Inputs are rectangular, aligned arrays. Indexes optionally group documents by query. Position-based metrics keep input order for tied scores, while TorchMetrics may rank ties differently.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>R</mi><mo stretchy="false">&#x00028;</mo><mi>k</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>k</mi></mrow></msubsup><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>r</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002C;</mo><mtext>&#x000A0;</mtext><msub><mi>s</mi><mi>i</mi></msub><mo>&#x0003E;</mo><mn>0</mn><mo stretchy="false">&#x0007D;</mo></mrow><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></msubsup><msub><mi>r</mi><mi>i</mi></msub></mrow></mfrac></mrow></math></div>

`retrieval_recall(relevance, scores, *, top_k=None, indexes=None, ignore_index=None, empty_target_action='neg', aggregation='mean')`

```python
relevance = [1, 0, 1]
scores = [0.2, 0.3, 0.5]
rustscore.retrieval_recall(relevance=relevance, scores=scores, top_k=2)
```

```r
relevance <- c(1, 0, 1)
scores <- c(0.2, 0.3, 0.5)
rustscore::retrieval_recall(relevance = relevance, scores = scores, top_k = 2)
```

Expected result is `0.5`.

### retrieval_fall_out

Divide nonrelevant documents in the retrieved prefix by all nonrelevant documents in the query. Inputs are rectangular, aligned arrays. Indexes optionally group documents by query. Position-based metrics keep input order for tied scores, while TorchMetrics may rank ties differently.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>k</mi></mrow></msubsup><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><msub><mi>r</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></msubsup><mo stretchy="false">&#x00028;</mo><mn>1</mn><mo>&#x02212;</mo><msub><mi>r</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`retrieval_fall_out(relevance, scores, *, top_k=None, indexes=None, ignore_index=None, empty_target_action='neg', aggregation='mean')`

```python
relevance = [1, 0, 1]
scores = [0.2, 0.3, 0.5]
rustscore.retrieval_fall_out(relevance=relevance, scores=scores, top_k=2)
```

```r
relevance <- c(1, 0, 1)
scores <- c(0.2, 0.3, 0.5)
rustscore::retrieval_fall_out(relevance = relevance, scores = scores, top_k = 2)
```

Expected result is `1`.

### retrieval_hit_rate

Return one for a query if the retrieved prefix contains at least one relevant document and zero otherwise. Inputs are rectangular, aligned arrays. Indexes optionally group documents by query. Position-based metrics keep input order for tied scores, while TorchMetrics may rank ties differently.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mn mathvariant="bold">1</mn></mrow><mrow><mo stretchy="true" fence="true" form="prefix">&#x0007B;</mo><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>k</mi></mrow></msubsup><msub><mi>r</mi><mi>i</mi></msub><mo>&#x0003E;</mo><mn>0</mn><mo stretchy="true" fence="true" form="postfix">&#x0007D;</mo></mrow></mrow></math></div>

`retrieval_hit_rate(relevance, scores, *, top_k=None, indexes=None, ignore_index=None, empty_target_action='neg', aggregation='mean')`

```python
relevance = [1, 0, 1]
scores = [0.2, 0.3, 0.5]
rustscore.retrieval_hit_rate(relevance=relevance, scores=scores, top_k=2)
```

```r
relevance <- c(1, 0, 1)
scores <- c(0.2, 0.3, 0.5)
rustscore::retrieval_hit_rate(relevance = relevance, scores = scores, top_k = 2)
```

Expected result is `1`.

### retrieval_reciprocal_rank

Take the inverse rank of the first relevant document with a positive score at the cutoff. Return zero without a match. Inputs are rectangular, aligned arrays. Indexes optionally group documents by query. Position-based metrics keep input order for tied scores, while TorchMetrics may rank ties differently.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mo>min</mo><mo stretchy="false">&#x0007B;</mo><mi>i</mi><mi>:</mi><mi>i</mi><mo>&#x02264;</mo><mi>k</mi><mo>&#x0002C;</mo><mtext>&#x000A0;</mtext><msub><mi>r</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002C;</mo><mtext>&#x000A0;</mtext><msub><mi>s</mi><mi>i</mi></msub><mo>&#x0003E;</mo><mn>0</mn><mo stretchy="false">&#x0007D;</mo></mrow></mfrac></mrow></math></div>

`retrieval_reciprocal_rank(relevance, scores, *, top_k=None, indexes=None, ignore_index=None, empty_target_action='neg', aggregation='mean')`

```python
relevance = [0, 1, 0]
scores = [0.2, 0.3, 0.5]
rustscore.retrieval_reciprocal_rank(relevance=relevance, scores=scores)
```

```r
relevance <- c(0, 1, 0)
scores <- c(0.2, 0.3, 0.5)
rustscore::retrieval_reciprocal_rank(relevance = relevance, scores = scores)
```

Expected result is `0.5`.

### retrieval_r_precision

Count relevant documents in the first R ranks, where R is the total number of relevant documents for a query. Inputs are rectangular, aligned arrays. Indexes optionally group documents by query. Position-based metrics keep input order for tied scores, while TorchMetrics may rank ties differently.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>R</mi></mrow></msubsup><msub><mi>r</mi><mi>i</mi></msub></mrow><mrow><mi>R</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>R</mi><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><msub><mi>r</mi><mi>i</mi></msub></mrow></math></div>

`retrieval_r_precision(relevance, scores, *, indexes=None, ignore_index=None, empty_target_action='neg', aggregation='mean')`

```python
relevance = [1, 0, 1]
scores = [0.2, 0.3, 0.5]
rustscore.retrieval_r_precision(relevance=relevance, scores=scores)
```

```r
relevance <- c(1, 0, 1)
scores <- c(0.2, 0.3, 0.5)
rustscore::retrieval_r_precision(relevance = relevance, scores = scores)
```

Expected result is `0.5`.

### retrieval_average_precision

Average precision at the ranks of the relevant documents with positive scores that appear inside the retrieved prefix. Inputs are rectangular, aligned arrays. Indexes optionally group documents by query. Position-based metrics keep input order for tied scores, while TorchMetrics may rank ties differently.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><mn>1</mn></mrow><mrow><mo>&#x0007C;</mo><mi>I</mi><mo>&#x0007C;</mo></mrow></mfrac><munder><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x02208;</mo><mi>I</mi></mrow></munder><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>i</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="1em" /><mi>I</mi><mo>&#x0003D;</mo><mo stretchy="false">&#x0007B;</mo><mi>i</mi><mi>:</mi><mi>i</mi><mo>&#x02264;</mo><mi>k</mi><mo>&#x0002C;</mo><mtext>&#x000A0;</mtext><msub><mi>r</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mn>1</mn><mo>&#x0002C;</mo><mtext>&#x000A0;</mtext><msub><mi>s</mi><mi>i</mi></msub><mo>&#x0003E;</mo><mn>0</mn><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`retrieval_average_precision(relevance, scores, *, top_k=None, indexes=None, ignore_index=None, empty_target_action='neg', aggregation='mean')`

```python
relevance = [1, 0, 1]
scores = [0.2, 0.3, 0.5]
rustscore.retrieval_average_precision(relevance=relevance, scores=scores)
```

```r
relevance <- c(1, 0, 1)
scores <- c(0.2, 0.3, 0.5)
rustscore::retrieval_average_precision(relevance = relevance, scores = scores)
```

Expected result is `0.83333333`.

### retrieval_normalized_dcg

Use linear nonnegative integer gains and logarithmic discounts. Average the gains of documents with tied scores, including across the cutoff boundary. Inputs are rectangular, aligned arrays. Indexes optionally group documents by query. Position-based metrics keep input order for tied scores, while TorchMetrics may rank ties differently.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mfrac><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>k</mi></mrow></msubsup><msub><mi>g</mi><mi>i</mi></msub><mo>&#x0002F;</mo><msub><mi>log</mi><mn>2</mn></msub><mo stretchy="false">&#x00028;</mo><mi>i</mi><mo>&#x0002B;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>k</mi></mrow></msubsup><msubsup><mi>g</mi><mi>i</mi><mrow><mo>&#x022C6;</mo></mrow></msubsup><mo>&#x0002F;</mo><msub><mi>log</mi><mn>2</mn></msub><mo stretchy="false">&#x00028;</mo><mi>i</mi><mo>&#x0002B;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`retrieval_normalized_dcg(relevance, scores, *, top_k=None, indexes=None, ignore_index=None, empty_target_action='neg', aggregation='mean')`

```python
relevance = [10, 0, 0, 1, 5]
scores = [0.1, 0.2, 0.3, 4, 70]
rustscore.retrieval_normalized_dcg(relevance=relevance, scores=scores)
```

```r
relevance <- c(10, 0, 0, 1, 5)
scores <- c(0.1, 0.2, 0.3, 4, 70)
rustscore::retrieval_normalized_dcg(relevance = relevance, scores = scores)
```

Expected result is `0.69569404`.

### retrieval_auroc

Compute binary ROC AUC after selecting top-ranked documents. Return zero when the selected documents contain only one relevance class. Set max_fpr for standardized partial AUC. Inputs are rectangular, aligned arrays. Indexes optionally group documents by query. Position-based metrics keep input order for tied scores, while TorchMetrics may rank ties differently.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><munderover><mo>&#x02211;</mo><mrow><mi>j</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>m</mi></mrow></munderover><mfrac><mrow><msub><mo>TPR</mo><mi>j</mi></msub><mo>&#x0002B;</mo><msub><mo>TPR</mo><mrow><mi>j</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub></mrow><mrow><mn>2</mn></mrow></mfrac><mo stretchy="false">&#x00028;</mo><msub><mo>FPR</mo><mi>j</mi></msub><mo>&#x02212;</mo><msub><mo>FPR</mo><mrow><mi>j</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`retrieval_auroc(relevance, scores, *, top_k=None, max_fpr=None, indexes=None, ignore_index=None, empty_target_action='neg', aggregation='mean')`

```python
relevance = [1, 0, 1]
scores = [0.2, 0.3, 0.5]
rustscore.retrieval_auroc(relevance=relevance, scores=scores)
```

```r
relevance <- c(1, 0, 1)
scores <- c(0.2, 0.3, 0.5)
rustscore::retrieval_auroc(relevance = relevance, scores = scores)
```

Expected result is `0.5`.

### retrieval_precision_recall_curve

Return three series in order: precision, recall, and ranks. The curve counts retrieved relevance at each rank. Adaptive k uses the query length as the precision denominator after exhaustion. Inputs are rectangular, aligned arrays. Indexes optionally group documents by query. Position-based metrics keep input order for tied scores, while TorchMetrics may rank ties differently.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msubsup><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>k</mi></mrow></mfrac><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>k</mi></mrow></msubsup><msub><mi>r</mi><mi>i</mi></msub><mo>&#x0002C;</mo><mtext>&#x000A0;</mtext><mfrac><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>k</mi></mrow></msubsup><msub><mi>r</mi><mi>i</mi></msub></mrow><mrow><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></msubsup><msub><mi>r</mi><mi>i</mi></msub></mrow></mfrac><mo>&#x0002C;</mo><mtext>&#x000A0;</mtext><mi>k</mi><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mrow><mi>k</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><msub><mi>k</mi><mrow><mo>max</mo></mrow></msub></mrow></msubsup></mrow></math></div>

`retrieval_precision_recall_curve(relevance, scores, *, max_k=None, adaptive_k=False, indexes=None, ignore_index=None, empty_target_action='neg', aggregation='mean')`

```python
relevance = [1, 0, 1]
scores = [0.2, 0.3, 0.5]
rustscore.retrieval_precision_recall_curve(relevance=relevance, scores=scores, max_k=2)
```

```r
relevance <- c(1, 0, 1)
scores <- c(0.2, 0.3, 0.5)
rustscore::retrieval_precision_recall_curve(relevance = relevance, scores = scores, max_k = 2)
```

Expected result is `[[1, 0.5], [0.5, 0.5], [1, 2]]`.

### retrieval_recall_at_fixed_precision

Return [recall, cutoff] at the largest recall on the aggregate curve meeting min_precision. Prefer the largest cutoff when recall ties. Inputs are rectangular, aligned arrays. Indexes optionally group documents by query. Position-based metrics keep input order for tied scores, while TorchMetrics may rank ties differently.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mo>max</mo><mrow><mi>k</mi><mi>:</mi><mover><mi>P</mi><mo stretchy="true">&#x000AF;</mo></mover><mo stretchy="false">&#x00028;</mo><mi>k</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02265;</mo><msub><mi>p</mi><mrow><mo>min</mo></mrow></msub></mrow></msub><mover><mi>R</mi><mo stretchy="true">&#x000AF;</mo></mover><mo stretchy="false">&#x00028;</mo><mi>k</mi><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`retrieval_recall_at_fixed_precision(relevance, scores, *, min_precision, max_k=None, adaptive_k=False, indexes=None, ignore_index=None, empty_target_action='neg', aggregation='mean')`

```python
relevance = [1, 0, 0, 1, 1, 0, 1]
scores = [0.4, 0.01, 0.5, 0.6, 0.2, 0.3, 0.5]
indexes = [0, 0, 0, 0, 1, 1, 1]
rustscore.retrieval_recall_at_fixed_precision(relevance=relevance, scores=scores, min_precision=0.8, indexes=indexes)
```

```r
relevance <- c(1, 0, 0, 1, 1, 0, 1)
scores <- c(0.4, 0.01, 0.5, 0.6, 0.2, 0.3, 0.5)
indexes <- c(0, 0, 0, 0, 1, 1, 1)
rustscore::retrieval_recall_at_fixed_precision(relevance = relevance, scores = scores, min_precision = 0.8, indexes = indexes)
```

Expected result is `[0.5, 1]`.

## Benchmark suites

### glue_score

Select the GLUE task. CoLA reports Matthews correlation. STS-B reports Pearson and Spearman correlation. MRPC and QQP report accuracy and binary F1 with event label one. The other supported tasks report accuracy. The output contains two parallel lists for metric names and values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">y</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mo stretchy="false">[</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">]</mo></mrow><mrow><mi>n</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>F</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mi>T</mi><mi>P</mi></mrow><mrow><mn>2</mn><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac></mrow></math></div>

`glue_score(y_true, y_pred, *, task)`

```python
y_true = [0, 1, 1, 0]
y_pred = [0, 1, 0, 0]
rustscore.glue_score(y_true=y_true, y_pred=y_pred, task='mrpc')
```

```r
y_true <- c(0, 1, 1, 0)
y_pred <- c(0, 1, 0, 0)
rustscore::glue_score(y_true = y_true, y_pred = y_pred, task = "mrpc")
```

Expected result is `[[accuracy, f1], [0.75, 0.66666667]]`.

### super_glue_score

Select the SuperGLUE task. AX-b reports Matthews correlation and CB adds macro F1 to accuracy. MultiRC accepts a question ID per answer or paragraph-question ID pairs, then reports question exact match, mean question macro F1, and global positive-class F1. ReCoRD takes aligned answer alternatives and predictions and reports exact match and F1 in percent. Other tasks report accuracy. Output is two parallel lists for names and values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">E</mi><mi mathvariant="normal">M</mi></mrow><mrow><mrow><mi mathvariant="normal">q</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi></mrow></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>Q</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>q</mi></munder><munder><mo>&#x0220F;</mo><mrow><mi>i</mi><mo>&#x02208;</mo><mi>q</mi></mrow></munder><mo stretchy="false">[</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">]</mo></mrow></math></div>

`super_glue_score(y_true, y_pred, *, task, question_ids=None)`

```python
y_true = [1, 0, 1, 1]
y_pred = [1, 1, 1, 0]
question_ids = [10, 10, 12, 12]
rustscore.super_glue_score(y_true=y_true, y_pred=y_pred, task='multirc', question_ids=question_ids)
```

```r
y_true <- c(1, 0, 1, 1)
y_pred <- c(1, 1, 1, 0)
question_ids <- c(10, 10, 12, 12)
rustscore::super_glue_score(y_true = y_true, y_pred = y_pred, task = "multirc", question_ids = question_ids)
```

Expected result is `[[exact_match, f1_m, f1_a], [0, 0.33333333, 0.66666667]]`.

### indic_glue_score

Select an IndicGLUE task. WikiNER reports accuracy and binary F1 with positive label one. Other label tasks report accuracy. For cvit-mkb-clsr, supply paired float32 embedding matrices in rows. Each matrix is centered separately and cosine distances rank the reference embeddings for each prediction. Precision@10 is the fraction of queries whose paired reference is among the ten closest. Equal distances are ordered by reference row index and zero-norm distances rank last. Output contains parallel lists of score names and values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">y</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">[</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">]</mo></mrow><mrow><mi>N</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>F</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mi>T</mi><mi>P</mi></mrow><mrow><mn>2</mn><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace linebreak="newline" /><mrow><mi mathvariant="normal">P</mi><mi mathvariant="normal">@</mi><mn>10</mn></mrow><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">[</mo><msub><mo>rank</mo><mrow><mi>cos</mi></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>i</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02264;</mo><mn>10</mn><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">]</mo></mrow></mrow></math></div>

`indic_glue_score(y_true, y_pred, *, task)`

```python
y_true = [0, 1, 1]
y_pred = [0, 1, 0]
rustscore.indic_glue_score(y_true=y_true, y_pred=y_pred, task='wiki-ner')
```

```r
y_true <- c(0, 1, 1)
y_pred <- c(0, 1, 0)
rustscore::indic_glue_score(y_true = y_true, y_pred = y_pred, task = "wiki-ner")
```

Expected result is `[[accuracy, f1], [0.66666667, 0.66666667]]`.

### xtreme_s_score

Select fleurs-lang_id for language classification accuracy or minds14 for macro F1 and accuracy. The fleurs-asr, mls, voxpopuli and babel tasks return WER and CER using JiWER 4 sentence boundaries and whitespace handling. Set concatenate_texts=True to apply the corpus silence convention, which counts insertions when all reference segments are empty. The covost2 task accepts one reference string per prediction and returns 0–100 BLEU with SacreBLEU smoothing. Options are exp, none, floor or add-k for smooth_method and 13a, none or char for tokenize. force is accepted for compatibility with SacreBLEU warning settings. Output contains parallel lists of score names and values.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">c</mi><mi mathvariant="normal">y</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">[</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mover accent="true"><mi>y</mi><mo>&#x0005E;</mo></mover><mi>i</mi></msub><mo stretchy="false">]</mo></mrow><mrow><mi>N</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>F</mi><mn>1</mn></msub><mo>&#x0003D;</mo><mfrac><mrow><mn>2</mn><mi>T</mi><mi>P</mi></mrow><mrow><mn>2</mn><mi>T</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>P</mi><mo>&#x0002B;</mo><mi>F</mi><mi>N</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace linebreak="newline" /><mrow><mi mathvariant="normal">W</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>S</mi><mi>w</mi></msub><mo>&#x0002B;</mo><msub><mi>D</mi><mi>w</mi></msub><mo>&#x0002B;</mo><msub><mi>I</mi><mi>w</mi></msub></mrow><mrow><msub><mi>N</mi><mi>w</mi></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>S</mi><mi>c</mi></msub><mo>&#x0002B;</mo><msub><mi>D</mi><mi>c</mi></msub><mo>&#x0002B;</mo><msub><mi>I</mi><mi>c</mi></msub></mrow><mrow><msub><mi>N</mi><mi>c</mi></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace linebreak="newline" /><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">L</mi><mi mathvariant="normal">E</mi><mi mathvariant="normal">U</mi></mrow><mo>&#x0003D;</mo><mn>100</mn><mspace width="0.167em" /><mrow><mi mathvariant="normal">B</mi><mi mathvariant="normal">P</mi></mrow><mi>exp</mi><mspace width="negativethinmathspace" /><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>k</mi></mrow></mfrac><msubsup><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>k</mi></mrow></msubsup><mi>log</mi><msub><mi>p</mi><mi>i</mi></msub><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></mrow></math></div>

`xtreme_s_score(y_true, y_pred, *, task, concatenate_texts=False, smooth_method='exp', smooth_value=None, force=False, lowercase=False, tokenize=None, use_effective_order=False)`

```python
y_true = [0, 1, 2]
y_pred = [0, 0, 2]
rustscore.xtreme_s_score(y_true=y_true, y_pred=y_pred, task='minds14')
```

```r
y_true <- c(0, 1, 2)
y_pred <- c(0, 0, 2)
rustscore::xtreme_s_score(y_true = y_true, y_pred = y_pred, task = "minds14")
```

Expected result is `[[f1, accuracy], [0.55555556, 0.66666667]]`.

## Nominal association

### cramers_v

Normalize Pearson's chi-square statistic by the sample count and the smaller dimension minus one, then take the square root. Bias correction applies Yates' correction to a 2 by 2 table and adjusts the statistic and its effective dimensions for finite samples. A constant variable yields NaN. One-dimensional labels may be integer codes, Booleans or text. Two-dimensional scores choose the first maximum along each row, and rows containing missing scores are treated as missing. Missing categories are replaced by default or removed pairwise. For text labels, use a text replacement.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msup><mi>&#x003D5;</mi><mn>2</mn></msup><mo>&#x0003D;</mo><mfrac><mrow><msup><mi>&#x003C7;</mi><mn>2</mn></msup></mrow><mrow><mi>n</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>V</mi><mo>&#x0003D;</mo><msqrt><mrow><mfrac><mrow><msup><mi>&#x003D5;</mi><mn>2</mn></msup></mrow><mrow><mo>min</mo><mo stretchy="false">&#x00028;</mo><mi>r</mi><mo>&#x02212;</mo><mn>1</mn><mo>&#x0002C;</mo><mi>c</mi><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></msqrt></mrow></math></div>

`cramers_v(x, y, *, bias_correction=True, nan_strategy='replace', nan_replace_value=0)`

```python
x = [0, 0, 0, 0, 1, 1, 1, 1]
y = [0, 0, 0, 0, 1, 1, 1, 1]
rustscore.cramers_v(x=x, y=y)
```

```r
x <- c(0, 0, 0, 0, 1, 1, 1, 1)
y <- c(0, 0, 0, 0, 1, 1, 1, 1)
rustscore::cramers_v(x = x, y = y)
```

Expected result is `0.69970232`.

### cramers_v_matrix

Rows are observations and columns are variables, with one on the diagonal. Missing categories are replaced by default or removed pairwise. For text labels, use a text replacement. Bias correction applies Yates' correction to a 2 by 2 table and adjusts the statistic and its effective dimensions for finite samples.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>A</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mi>V</mi><mo stretchy="false">&#x00028;</mo><msub><mi>X</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>X</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>A</mi><mrow><mi>i</mi><mi>i</mi></mrow></msub><mo>&#x0003D;</mo><mn>1</mn></mrow></math></div>

`cramers_v_matrix(matrix, *, bias_correction=True, nan_strategy='replace', nan_replace_value=0)`

```python
matrix = [[0, 0], [0, 0], [0, 0], [0, 1], [1, 0], [1, 1], [1, 1], [1, 1]]
rustscore.cramers_v_matrix(matrix=matrix, bias_correction=False)
```

```r
matrix <- matrix(c(0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1), nrow = 8, byrow = TRUE)
rustscore::cramers_v_matrix(matrix = matrix, bias_correction = FALSE)
```

Expected result is `[[1, 0.5], [0.5, 1]]`.

### pearsons_contingency_coefficient

Divide chi-square by chi-square plus the sample count and take the square root. A constant observed variable yields zero. One-dimensional labels may be integer codes, Booleans or text. Two-dimensional scores choose the first maximum along each row, and rows containing missing scores are treated as missing. Missing categories are replaced by default or removed pairwise. For text labels, use a text replacement.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>C</mi><mo>&#x0003D;</mo><msqrt><mrow><mfrac><mrow><msup><mi>&#x003C7;</mi><mn>2</mn></msup></mrow><mrow><msup><mi>&#x003C7;</mi><mn>2</mn></msup><mo>&#x0002B;</mo><mi>n</mi></mrow></mfrac></mrow></msqrt></mrow></math></div>

`pearsons_contingency_coefficient(x, y, *, nan_strategy='replace', nan_replace_value=0)`

```python
x = [0, 0, 0, 0, 1, 1, 1, 1]
y = [0, 0, 0, 1, 0, 1, 1, 1]
rustscore.pearsons_contingency_coefficient(x=x, y=y)
```

```r
x <- c(0, 0, 0, 0, 1, 1, 1, 1)
y <- c(0, 0, 0, 1, 0, 1, 1, 1)
rustscore::pearsons_contingency_coefficient(x = x, y = y)
```

Expected result is `0.4472136`.

### pearsons_contingency_coefficient_matrix

Rows are observations and columns are variables, with one on the diagonal. Missing categories are replaced by default or removed pairwise. For text labels, use a text replacement.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>A</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mi>C</mi><mo stretchy="false">&#x00028;</mo><msub><mi>X</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>X</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>A</mi><mrow><mi>i</mi><mi>i</mi></mrow></msub><mo>&#x0003D;</mo><mn>1</mn></mrow></math></div>

`pearsons_contingency_coefficient_matrix(matrix, *, nan_strategy='replace', nan_replace_value=0)`

```python
matrix = [[0, 0], [0, 0], [0, 0], [0, 1], [1, 0], [1, 1], [1, 1], [1, 1]]
rustscore.pearsons_contingency_coefficient_matrix(matrix=matrix)
```

```r
matrix <- matrix(c(0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1), nrow = 8, byrow = TRUE)
rustscore::pearsons_contingency_coefficient_matrix(matrix = matrix)
```

Expected result is `[[1, 0.4472136], [0.4472136, 1]]`.

### theils_u

Divide mutual information by the entropy of x. The order of the variables can change the score. Zero entropy in x yields zero. One-dimensional labels may be integer codes, Booleans or text. Two-dimensional scores choose the first maximum along each row, and rows containing missing scores are treated as missing. Missing categories are replaced by default or removed pairwise. For text labels, use a text replacement.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>U</mi><mo stretchy="false">&#x00028;</mo><mi>X</mi><mo>&#x02223;</mo><mi>Y</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mfrac><mrow><mi>I</mi><mo stretchy="false">&#x00028;</mo><mi>X</mi><mi>;</mi><mi>Y</mi><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>X</mi><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`theils_u(x, y, *, nan_strategy='replace', nan_replace_value=0)`

```python
x = [0, 0, 0, 0, 1, 1, 1, 1]
y = [0, 0, 1, 1, 2, 2, 2, 2]
rustscore.theils_u(x=x, y=y)
```

```r
x <- c(0, 0, 0, 0, 1, 1, 1, 1)
y <- c(0, 0, 1, 1, 2, 2, 2, 2)
rustscore::theils_u(x = x, y = y)
```

Expected result is `1`.

### theils_u_matrix

Entry (i, j) measures the fraction of the uncertainty in variable i explained by variable j. Rows are observations and columns are variables, with one on the diagonal. Missing categories are replaced by default or removed pairwise. For text labels, use a text replacement.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>A</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mfrac><mrow><mi>I</mi><mo stretchy="false">&#x00028;</mo><msub><mi>X</mi><mi>i</mi></msub><mi>;</mi><msub><mi>X</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo></mrow><mrow><mi>H</mi><mo stretchy="false">&#x00028;</mo><msub><mi>X</mi><mi>i</mi></msub><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>A</mi><mrow><mi>i</mi><mi>i</mi></mrow></msub><mo>&#x0003D;</mo><mn>1</mn></mrow></math></div>

`theils_u_matrix(matrix, *, nan_strategy='replace', nan_replace_value=0)`

```python
matrix = [[0, 0], [0, 0], [0, 1], [0, 1], [1, 2], [1, 2], [1, 2], [1, 2]]
rustscore.theils_u_matrix(matrix=matrix)
```

```r
matrix <- matrix(c(0, 0, 0, 0, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 1, 2), nrow = 8, byrow = TRUE)
rustscore::theils_u_matrix(matrix = matrix)
```

Expected result is `[[1, 1], [0.66666667, 1]]`.

### tschuprows_t

Normalize Pearson's chi-square statistic by the sample count and geometric mean of the table dimensions minus one, then take the square root. Bias correction applies Yates' correction to a 2 by 2 table and adjusts the statistic and its effective dimensions for finite samples. A constant variable yields NaN. One-dimensional labels may be integer codes, Booleans or text. Two-dimensional scores choose the first maximum along each row, and rows containing missing scores are treated as missing. Missing categories are replaced by default or removed pairwise. For text labels, use a text replacement.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msup><mi>&#x003D5;</mi><mn>2</mn></msup><mo>&#x0003D;</mo><mfrac><mrow><msup><mi>&#x003C7;</mi><mn>2</mn></msup></mrow><mrow><mi>n</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>T</mi><mo>&#x0003D;</mo><msqrt><mrow><mfrac><mrow><msup><mi>&#x003D5;</mi><mn>2</mn></msup></mrow><mrow><msqrt><mrow><mo stretchy="false">&#x00028;</mo><mi>r</mi><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x00028;</mo><mi>c</mi><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></msqrt></mrow></mfrac></mrow></msqrt></mrow></math></div>

`tschuprows_t(x, y, *, bias_correction=True, nan_strategy='replace', nan_replace_value=0)`

```python
x = [0, 0, 0, 0, 1, 1, 1, 1]
y = [0, 0, 0, 0, 1, 1, 1, 1]
rustscore.tschuprows_t(x=x, y=y)
```

```r
x <- c(0, 0, 0, 0, 1, 1, 1, 1)
y <- c(0, 0, 0, 0, 1, 1, 1, 1)
rustscore::tschuprows_t(x = x, y = y)
```

Expected result is `0.69970232`.

### tschuprows_t_matrix

Rows are observations and columns are variables, with one on the diagonal. Missing categories are replaced by default or removed pairwise. For text labels, use a text replacement. Bias correction applies Yates' correction to a 2 by 2 table and adjusts the statistic and its effective dimensions for finite samples.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>A</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><mi>T</mi><mo stretchy="false">&#x00028;</mo><msub><mi>X</mi><mi>i</mi></msub><mo>&#x0002C;</mo><msub><mi>X</mi><mi>j</mi></msub><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>A</mi><mrow><mi>i</mi><mi>i</mi></mrow></msub><mo>&#x0003D;</mo><mn>1</mn></mrow></math></div>

`tschuprows_t_matrix(matrix, *, bias_correction=True, nan_strategy='replace', nan_replace_value=0)`

```python
matrix = [[0, 0], [0, 0], [0, 0], [0, 1], [1, 0], [1, 1], [1, 1], [1, 1]]
rustscore.tschuprows_t_matrix(matrix=matrix, bias_correction=False)
```

```r
matrix <- matrix(c(0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1), nrow = 8, byrow = TRUE)
rustscore::tschuprows_t_matrix(matrix = matrix, bias_correction = FALSE)
```

Expected result is `[[1, 0.5], [0.5, 1]]`.

### fleiss_kappa

Compare average observed and chance agreement using the maximum row total as the rater count and a 1e-5 stabilizer in the denominator. Counts are a sample-by-category table. In probs mode pass a sample-by-category-by-rater tensor and take the first maximum category for each rater. Fewer than two raters yields NaN.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mover><mi>P</mi><mo stretchy="true">&#x000AF;</mo></mover><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>N</mi></mrow></mfrac><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mi>N</mi></munderover><mfrac><mrow><msub><mo>&#x02211;</mo><mi>c</mi></msub><msubsup><mi>n</mi><mrow><mi>i</mi><mi>c</mi></mrow><mn>2</mn></msubsup><mo>&#x02212;</mo><mi>r</mi></mrow><mrow><mi>r</mi><mo stretchy="false">&#x00028;</mo><mi>r</mi><mo>&#x02212;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>P</mi><mi>e</mi></msub><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>c</mi></munder><msup><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><msub><mo>&#x02211;</mo><mi>i</mi></msub><msub><mi>n</mi><mrow><mi>i</mi><mi>c</mi></mrow></msub></mrow><mrow><mi>N</mi><mi>r</mi></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow><mn>2</mn></msup><mo>&#x0002C;</mo><mspace width="1em" /><mi>&#x003BA;</mi><mo>&#x0003D;</mo><mfrac><mrow><mover><mi>P</mi><mo stretchy="true">&#x000AF;</mo></mover><mo>&#x02212;</mo><msub><mi>P</mi><mi>e</mi></msub></mrow><mrow><mn>1</mn><mo>&#x02212;</mo><msub><mi>P</mi><mi>e</mi></msub><mo>&#x0002B;</mo><msup><mn>10</mn><mrow><mo>&#x02212;</mo><mn>5</mn></mrow></msup></mrow></mfrac></mrow></math></div>

`fleiss_kappa(ratings, *, mode='counts')`

```python
ratings = [[3, 0], [0, 3], [2, 1]]
rustscore.fleiss_kappa(ratings=ratings)
```

```r
ratings <- matrix(c(3, 0, 0, 3, 2, 1), nrow = 3, byrow = TRUE)
rustscore::fleiss_kappa(ratings = ratings)
```

Expected result is `0.54998886`.

## Ranking evaluation

### auc

Compute the signed ordinate area from paired x and y coordinates. The x coordinates must be monotonically increasing or decreasing. The integration direction does not change the result. Repeated x coordinates add zero width.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>A</mi><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi><mo>&#x02212;</mo><mn>1</mn></mrow></munderover><mo stretchy="false">&#x0007C;</mo><msub><mi>x</mi><mrow><mi>i</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub><mo>&#x02212;</mo><msub><mi>x</mi><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><mfrac><mrow><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0002B;</mo><msub><mi>y</mi><mrow><mi>i</mi><mo>&#x0002B;</mo><mn>1</mn></mrow></msub></mrow><mrow><mn>2</mn></mrow></mfrac></mrow></math></div>

`auc(curve_x, curve_y)`

```python
curve_x = [4, 2, 2, 0]
curve_y = [1, 2, 0, 0]
rustscore.auc(curve_x=curve_x, curve_y=curve_y)
```

```r
curve_x <- c(4, 2, 2, 0)
curve_y <- c(1, 2, 0, 0)
rustscore::auc(curve_x = curve_x, curve_y = curve_y)
```

Expected result is `3`.

### dcg_score

Use one query per matrix row and one document per column. Discount the relevance of documents in descending score order. Tied scores share mean relevance unless ignore_ties=True; use that option for distinct scores. Supply optional nonnegative query weights. Set log_base to a value greater than one.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">D</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">G</mi></mrow><mi>k</mi></msub><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>k</mi></mrow></munderover><mfrac><mrow><msub><mi>r</mi><mrow><msub><mi>&#x003C0;</mi><mi>i</mi></msub></mrow></msub></mrow><mrow><msub><mi>log</mi><mi>b</mi></msub><mo stretchy="false">&#x00028;</mo><mi>i</mi><mo>&#x0002B;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></mfrac></mrow></math></div>

`dcg_score(document_relevance, ranking_scores, *, k=None, ignore_ties=False, sample_weight=None, log_base=2.0)`

```python
document_relevance = [[3, 1, 2]]
ranking_scores = [[0.2, 0.9, 0.9]]
rustscore.dcg_score(document_relevance=document_relevance, ranking_scores=ranking_scores, k=2)
```

```r
document_relevance <- matrix(c(3, 1, 2), nrow = 1, byrow = TRUE)
ranking_scores <- matrix(c(0.2, 0.9, 0.9), nrow = 1, byrow = TRUE)
rustscore::dcg_score(document_relevance = document_relevance, ranking_scores = ranking_scores, k = 2)
```

Expected result is `2.4463946`.

### ndcg_score

Use one query per matrix row and one document per column. Discount the relevance of documents in descending score order. Tied scores share mean relevance unless ignore_ties=True; use that option for distinct scores. Supply optional nonnegative query weights. Divide by the ideal gain, using zero for an all-zero relevance row.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mrow><mi mathvariant="normal">D</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">G</mi></mrow><mi>k</mi></msub><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>i</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>k</mi></mrow></munderover><mfrac><mrow><msub><mi>r</mi><mrow><msub><mi>&#x003C0;</mi><mi>i</mi></msub></mrow></msub></mrow><mrow><msub><mi>log</mi><mi>b</mi></msub><mo stretchy="false">&#x00028;</mo><mi>i</mi><mo>&#x0002B;</mo><mn>1</mn><mo stretchy="false">&#x00029;</mo></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mrow><mi mathvariant="normal">N</mi><mi mathvariant="normal">D</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">G</mi></mrow><mi>k</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mrow><mi mathvariant="normal">D</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">G</mi></mrow><mi>k</mi></msub></mrow><mrow><msub><mrow><mi mathvariant="normal">I</mi><mi mathvariant="normal">D</mi><mi mathvariant="normal">C</mi><mi mathvariant="normal">G</mi></mrow><mi>k</mi></msub></mrow></mfrac></mrow></math></div>

`ndcg_score(document_relevance, ranking_scores, *, k=None, ignore_ties=False, sample_weight=None)`

```python
document_relevance = [[3, 1, 2]]
ranking_scores = [[0.2, 0.9, 0.9]]
rustscore.ndcg_score(document_relevance=document_relevance, ranking_scores=ranking_scores, k=2)
```

```r
document_relevance <- matrix(c(3, 1, 2), nrow = 1, byrow = TRUE)
ranking_scores <- matrix(c(0.2, 0.9, 0.9), nrow = 1, byrow = TRUE)
rustscore::ndcg_score(document_relevance = document_relevance, ranking_scores = ranking_scores, k = 2)
```

Expected result is `0.57402048`.

### confusion_matrix_at_thresholds

Return five series in order: true negatives, false positives, false negatives, true positives, and thresholds, with thresholds from high to low. A score at least as large as the threshold predicts the positive class. Labels use event 1 by default for {0,1} or {-1,1}; pass pos_label for other encodings. Weights are finite and nonnegative.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>T</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><msub><mi>w</mi><mi>i</mi></msub><mo stretchy="false">[</mo><msub><mi>y</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mn>1</mn><mo stretchy="false">]</mo><mo stretchy="false">[</mo><msub><mi>s</mi><mi>i</mi></msub><mo>&#x02265;</mo><mi>t</mi><mo stretchy="false">]</mo></mrow></math></div>

`confusion_matrix_at_thresholds(y_true, y_pred, *, pos_label=None, sample_weight=None)`

```python
y_true = [0, 1, 0, 1]
y_pred = [0.1, 0.7, 0.8, 0.9]
rustscore.confusion_matrix_at_thresholds(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 1, 0, 1)
y_pred <- c(0.1, 0.7, 0.8, 0.9)
rustscore::confusion_matrix_at_thresholds(y_true = y_true, y_pred = y_pred)
```

Expected result is `[[2, 1, 1, 0], [0, 1, 1, 2], [1, 1, 0, 0], [1, 1, 2, 2], [0.9, 0.8, 0.7, 0.1]]`.

### det_curve

Return three series in order: false positive rates, false negative rates, and thresholds. Trim repeated extremes and order thresholds from low to high. The threshold can be positive infinity. A score at least as large as the threshold predicts the positive class. Labels use event 1 by default for {0,1} or {-1,1}; pass pos_label for other encodings. Weights are finite and nonnegative.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">P</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>F</mi><mi>P</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002F;</mo><mi>N</mi><mo>&#x0002C;</mo><mspace width="1em" /><mrow><mi mathvariant="normal">F</mi><mi mathvariant="normal">N</mi><mi mathvariant="normal">R</mi></mrow><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><mi>F</mi><mi>N</mi><mo stretchy="false">&#x00028;</mo><mi>t</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002F;</mo><mi>P</mi></mrow></math></div>

`det_curve(y_true, y_pred, *, pos_label=None, sample_weight=None, drop_intermediate=False)`

```python
y_true = [0, 1, 0, 1]
y_pred = [0.1, 0.7, 0.8, 0.9]
rustscore.det_curve(y_true=y_true, y_pred=y_pred)
```

```r
y_true <- c(0, 1, 0, 1)
y_pred <- c(0.1, 0.7, 0.8, 0.9)
rustscore::det_curve(y_true = y_true, y_pred = y_pred)
```

Expected result is `[[0.5, 0.5, 0], [0, 0.5, 0.5], [0.7, 0.8, 0.9]]`.

## Paired model comparisons

### prediction_agreement

Count equal predictions and divide by the number of examples. Use one class label or string per example in each set.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>A</mi><mo>&#x0003D;</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac><munder><mo>&#x02211;</mo><mi>i</mi></munder><mo stretchy="false">[</mo><msub><mi>a</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mi>b</mi><mi>i</mi></msub><mo stretchy="false">]</mo></mrow></math></div>

`prediction_agreement(prediction_a, prediction_b)`

```python
prediction_a = ['cat', 'dog', 'dog']
prediction_b = ['cat', 'dog', 'fox']
rustscore.prediction_agreement(prediction_a=prediction_a, prediction_b=prediction_b)
```

```r
prediction_a <- c("cat", "dog", "dog")
prediction_b <- c("cat", "dog", "fox")
rustscore::prediction_agreement(prediction_a = prediction_a, prediction_b = prediction_b)
```

Expected result is `0.66666667`.

### mcnemar_test

Count cases where only one model predicts the reference correctly. Compute the uncorrected chi-square statistic and a p-value with one degree of freedom. The result is two corresponding lists for statistic names and values. At least one example must have different correctness between the sets.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msup><mi>&#x003C7;</mi><mn>2</mn></msup><mo>&#x0003D;</mo><mfrac><mrow><mo stretchy="false">&#x00028;</mo><mi>b</mi><mo>&#x02212;</mo><mi>c</mi><msup><mo stretchy="false">&#x00029;</mo><mn>2</mn></msup></mrow><mrow><mi>b</mi><mo>&#x0002B;</mo><mi>c</mi></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><mi>p</mi><mo>&#x0003D;</mo><mi>P</mi><mo stretchy="false">&#x00028;</mo><msubsup><mi>&#x003C7;</mi><mn>1</mn><mn>2</mn></msubsup><mo>&#x02265;</mo><msup><mi>&#x003C7;</mi><mn>2</mn></msup><mo stretchy="false">&#x00029;</mo></mrow></math></div>

`mcnemar_test(prediction_a, prediction_b, *, references)`

```python
prediction_a = [1, 0, 0]
prediction_b = [0, 1, 1]
references = [1, 0, 0]
rustscore.mcnemar_test(prediction_a=prediction_a, prediction_b=prediction_b, references=references)
```

```r
prediction_a <- c(1, 0, 0)
prediction_b <- c(0, 1, 1)
references <- c(1, 0, 0)
rustscore::mcnemar_test(prediction_a = prediction_a, prediction_b = prediction_b, references = references)
```

Expected result is `[[stat, p], [3, 0.083264517]]`.

### wilcoxon_signed_rank

Discard zero differences and rank their absolute values with average ranks for ties. The statistic is the smaller of the positive and negative rank sums. Use exact sign probabilities up to 50 untied nonzero observations or up to 13 pairs with ties or zeros. Larger samples use the normal approximation with a tie correction and no continuity correction. Return the statistic and two-sided p-value in corresponding name and value lists.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>W</mi><mo>&#x0003D;</mo><mo>min</mo><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><msub><mo>&#x02211;</mo><mrow><msub><mi>d</mi><mi>i</mi></msub><mo>&#x0003E;</mo><mn>0</mn></mrow></msub><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">k</mi></mrow><mo stretchy="false">&#x00028;</mo><mo stretchy="false">&#x0007C;</mo><msub><mi>d</mi><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><msub><mo>&#x02211;</mo><mrow><msub><mi>d</mi><mi>i</mi></msub><mo>&#x0003C;</mo><mn>0</mn></mrow></msub><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">k</mi></mrow><mo stretchy="false">&#x00028;</mo><mo stretchy="false">&#x0007C;</mo><msub><mi>d</mi><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

`wilcoxon_signed_rank(scores_a, scores_b)`

```python
scores_a = [2, 1, -1, -3, 0]
scores_b = [0, 0, 0, 0, 0]
rustscore.wilcoxon_signed_rank(scores_a=scores_a, scores_b=scores_b)
```

```r
scores_a <- c(2, 1, -1, -3, 0)
scores_b <- c(0, 0, 0, 0, 0)
rustscore::wilcoxon_signed_rank(scores_a = scores_a, scores_b = scores_b)
```

Expected result is `[[stat, p], [4.5, 1]]`.

## Reinforcement learning reliability

### rl_reliability_offline

Each row of rewards contains the returns of one rollout set. The six output rows follow MadAcrossRollouts, IqrAcrossRollouts, StddevAcrossRollouts, LowerCVaRAcrossRollouts, UpperCVaRAcrossRollouts, and MedianPerfAcrossRollouts, with one column per rollout set. MAD is unscaled, IQR uses linear quartiles, and standard deviation uses n − 1. CVaR averages all values at or beyond the linearly interpolated tail quantile, including ties. The default baseline divides dispersion and CVaR by the median of each rollout set. CVaR applies normalization before selecting its tail. Use baseline='none' for raw returns or pass a numeric divisor. Median performance always uses raw returns.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">D</mi></mrow><mo>&#x0003D;</mo><msub><mo>med</mo><mi>i</mi></msub><mo stretchy="false">&#x0007C;</mo><msub><mi>r</mi><mi>i</mi></msub><mo>&#x02212;</mo><mo>med</mo><mo stretchy="false">&#x00028;</mo><mi>r</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">&#x0007C;</mo><mo>&#x0002C;</mo><mspace width="1em" /><mrow><mi mathvariant="normal">I</mi><mi mathvariant="normal">Q</mi><mi mathvariant="normal">R</mi></mrow><mo>&#x0003D;</mo><msub><mi>Q</mi><mrow><mn>0.75</mn></mrow></msub><mo>&#x02212;</mo><msub><mi>Q</mi><mrow><mn>0.25</mn></mrow></msub><mo>&#x0002C;</mo><mspace width="1em" /><msub><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">V</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">R</mi></mrow><mrow><mi mathvariant="normal">l</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">w</mi></mrow></msub><mo>&#x0003D;</mo><mo>mean</mo><mo stretchy="false">&#x0007B;</mo><msub><mi>r</mi><mi>i</mi></msub><mi>:</mi><msub><mi>r</mi><mi>i</mi></msub><mo>&#x02264;</mo><msub><mi>Q</mi><mi>&#x003B1;</mi></msub><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

`rl_reliability_offline(timesteps, rewards, *, baseline='default', alpha=0.05)`

```python
timesteps = [[3, 7, 9, 10], [1, 2, 9, 15], [0, 2, 10]]
rewards = [[10, 20, 30, 40], [-8, -4, -2, -2], [1, 3, 9]]
rustscore.rl_reliability_offline(timesteps=timesteps, rewards=rewards, alpha=0.25)
```

```r
timesteps <- list(list(3, 7, 9, 10), list(1, 2, 9, 15), list(0, 2, 10))
rewards <- list(list(10, 20, 30, 40), list(-8, -4, -2, -2), list(1, 3, 9))
rustscore::rl_reliability_offline(timesteps = timesteps, rewards = rewards, alpha = 0.25)
```

Expected result is `[[0.4, -0.33333333, 0.66666667], [0.6, -1, 1.3333333], [0.51639778, -0.94280904, 1.3877773], [0.4, 0.66666667, 0.33333333], [1.6, 2.6666667, 3], [25, -3, 3]]`.

### rl_reliability_online

Each run pairs a reward series with strictly increasing timesteps. Within-run dispersion uses slope differences in trailing windows. Across-run dispersion and CVaR use the input samples nearest each evaluation point in centered windows. The default curve_range baseline is the 95th percentile minus the first reward. Across-run dispersion divides by the median range, and across-run CVaR normalizes each run first. Drawdown is the gap below the running peak. Alpha sets the lower raw tail and all upper tails. Other lower tails use 0.05. The unfiltered suite requires freq_thresh=0. HighFreqEnergy is one when positive-frequency power exists and NaN otherwise. Default eval_points run from 50,000 to 1,950,000 in steps of 100,000. The output order is HighFreqEnergyWithinRuns, IqrWithinRuns, IqrAcrossRuns, LowerCVaROnDiffs, LowerCVaROnDrawdown, LowerCVaROnAcross, LowerCVaROnRaw, MadAcrossRuns, MadWithinRuns, MaxDrawdown, StddevAcrossRuns, StddevWithinRuns, UpperCVaROnAcross, UpperCVaROnDiffs, UpperCVaROnDrawdown, UpperCVaROnRaw, MedianPerfDuringTraining. Outputs indexed by run and evaluation point are matrices. The remaining outputs are vectors.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>&#x00394;</mi><mi>i</mi></msub><mo>&#x0003D;</mo><mfrac><mrow><msub><mi>r</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>r</mi><mrow><mi>i</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub></mrow><mrow><msub><mi>t</mi><mi>i</mi></msub><mo>&#x02212;</mo><msub><mi>t</mi><mrow><mi>i</mi><mo>&#x02212;</mo><mn>1</mn></mrow></msub></mrow></mfrac><mo>&#x0002C;</mo><mspace width="1em" /><msub><mi>D</mi><mi>i</mi></msub><mo>&#x0003D;</mo><msub><mo>max</mo><mrow><mi>j</mi><mo>&#x02264;</mo><mi>i</mi></mrow></msub><msub><mi>r</mi><mi>j</mi></msub><mo>&#x02212;</mo><msub><mi>r</mi><mi>i</mi></msub><mo>&#x0002C;</mo><mspace width="1em" /><mi>b</mi><mo>&#x0003D;</mo><msub><mi>Q</mi><mrow><mn>0.95</mn></mrow></msub><mo stretchy="false">&#x00028;</mo><mi>r</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><msub><mi>r</mi><mn>0</mn></msub></mrow></math></div>

`rl_reliability_online(timesteps, rewards, *, baseline='default', freq_thresh=0.0, window_size=100000, window_size_trimmed=99000, alpha=0.05, eval_points=None)`

```python
timesteps = [[0, 1, 2, 4, 6, 7, 8], [0, 1, 3, 4, 6, 7], [0, 2, 3, 5, 6, 8]]
rewards = [[1, 2, 2, 5, 4, 6, 3], [2, 5, 3, 5, 7, 4], [4, 3, 2, 0, 1, 1]]
eval_points = [4, 6]
rustscore.rl_reliability_online(timesteps=timesteps, rewards=rewards, eval_points=eval_points, window_size=5, window_size_trimmed=4, alpha=0.35)
```

```r
timesteps <- list(list(0, 1, 2, 4, 6, 7, 8), list(0, 1, 3, 4, 6, 7), list(0, 2, 3, 5, 6, 8))
rewards <- list(list(1, 2, 2, 5, 4, 6, 3), list(2, 5, 3, 5, 7, 4), list(4, 3, 2, 0, 1, 1))
eval_points <- c(4, 6)
rustscore::rl_reliability_online(timesteps = timesteps, rewards = rewards, eval_points = eval_points, window_size = 5, window_size_trimmed = 4, alpha = 0.35)
```

Expected result is `[[1, 1, 1], [[0.15957447, 0.21276596], [0.44444444, 0.33333333], [-1, -4]], [0.33333333, 0.66666667], [-0.63829787, -0.66666667, -4], [0, 0, 0], [-8, -4], [0.35460993, 0.55555556, -14], [0, 0.66666667], [[0.10638298, 0.21276596], [0.22222222, 0.22222222], [-1, 0]], [3, 3, 4], [0.38490018, 0.66666667], [[0.16250268, 0.3008965], [0.46259244, 0.33945005], [-1.4142136, -4.6188022]], [1.1111111, 1.5555556], [0.37234043, 0.55555556, 4], [0.12158055, 0.55555556, 4], [1.0638298, 1.2592593, -2.6666667], [[2, 4], [4, 5], [3, 1.5]]]`.
