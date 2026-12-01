# Metric reference

RustScore exposes 91 definitions in Python and R.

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

Sum of p(i,j) × log(p(i,j)/(p(i) × p(j))).

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>I</mi><mo stretchy="false">&#x00028;</mo><mi>C</mi><mi>;</mi><mi>K</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0003D;</mo><munder><mo>&#x02211;</mo><mi>i</mi></munder><munder><mo>&#x02211;</mo><mi>j</mi></munder><msub><mi>p</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mi>ln</mi><mrow><mo stretchy="true" fence="true" form="prefix">&#x00028;</mo><mfrac><mrow><msub><mi>p</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub></mrow><mrow><msub><mi>p</mi><mi>i</mi></msub><msub><mi>p</mi><mi>j</mi></msub></mrow></mfrac><mo stretchy="true" fence="true" form="postfix">&#x00029;</mo></mrow></mrow></math></div>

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

Mutual information adjusted for chance and normalized.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">I</mi></mrow><mo>&#x0003D;</mo><mfrac><mrow><mi>I</mi><mo stretchy="false">&#x00028;</mo><mi>C</mi><mi>;</mi><mi>K</mi><mo stretchy="false">&#x00029;</mo><mo>&#x02212;</mo><mi>&#x1D53C;</mi><mo stretchy="false">[</mo><mi>I</mi><mo stretchy="false">&#x00028;</mo><mi>C</mi><mi>;</mi><mi>K</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">]</mo></mrow><mrow><mi>M</mi><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">(</mo><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>C</mi><mo stretchy="false">&#x00029;</mo><mo>&#x0002C;</mo><mi>H</mi><mo stretchy="false">&#x00028;</mo><mi>K</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="true" fence="true" minsize="1.2em" maxsize="1.2em">)</mo><mo>&#x02212;</mo><mi>&#x1D53C;</mi><mo stretchy="false">[</mo><mi>I</mi><mo stretchy="false">&#x00028;</mo><mi>C</mi><mi>;</mi><mi>K</mi><mo stretchy="false">&#x00029;</mo><mo stretchy="false">]</mo></mrow></mfrac></mrow></math></div>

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

Counts of samples in each pair of true and predicted clusters.

<div class="metric-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>N</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>&#x0003D;</mo><munderover><mo>&#x02211;</mo><mrow><mi>&#x02113;</mi><mo>&#x0003D;</mo><mn>1</mn></mrow><mrow><mi>n</mi></mrow></munderover><mrow><mn mathvariant="bold">1</mn></mrow><mo stretchy="false">&#x0007B;</mo><msub><mi>y</mi><mi>&#x02113;</mi></msub><mo>&#x0003D;</mo><mi>i</mi><mo>&#x0002C;</mo><mtext>&#x000A0;</mtext><msub><mover><mrow><mi>y</mi></mrow><mo>&#x0005E;</mo></mover><mi>&#x02113;</mi></msub><mo>&#x0003D;</mo><mi>j</mi><mo stretchy="false">&#x0007D;</mo></mrow></math></div>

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
