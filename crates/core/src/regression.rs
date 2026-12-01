//! Metrics for paired numeric targets and predictions.

use crate::{MetricError, Result};

/// Reduction of elementwise losses over samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reduction {
    #[default]
    Mean,
    Sum,
    None,
}

/// Reduction of multiple output columns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Multioutput {
    #[default]
    UniformAverage,
    RawValues,
    VarianceWeighted,
}

/// Reference predictor for relative squared error.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RegressionBaseline {
    #[default]
    Mean,
    Median,
    Zero,
}

/// Scalar or elementwise quantile for pinball loss.
#[derive(Clone, Copy, Debug)]
pub enum Quantiles<'a> {
    Scalar(f64),
    Elementwise(&'a [f64]),
}

/// Metric and its formula-specific parameters.
#[derive(Clone, Copy, Debug)]
pub enum RegressionMetric<'a> {
    Mae,
    Mse {
        squared: bool,
    },
    Mape {
        epsilon: f64,
    },
    Msle {
        squared: bool,
        epsilon: f64,
    },
    MeanBias {
        relative: bool,
    },
    MedianAbsoluteError {
        normal_scale: bool,
    },
    Smape {
        epsilon: f64,
    },
    RelativeSquaredError {
        baseline: RegressionBaseline,
        epsilon: f64,
    },
    RSquared {
        variance_ratio: bool,
        predictors: Option<usize>,
        epsilon: f64,
    },
    ExplainedVariance {
        variance_ratio: bool,
        epsilon: f64,
    },
    Huber {
        delta: f64,
    },
    LogCosh {
        approximate: bool,
    },
    MaxError {
        return_index: bool,
    },
    Tweedie {
        power: f64,
        epsilon: f64,
        safe_log: bool,
    },
    Pinball {
        quantiles: Quantiles<'a>,
    },
}

/// Optional observation weights and reductions.
#[derive(Clone, Copy, Debug, Default)]
pub struct RegressionOptions<'a> {
    pub sample_weights: Option<&'a [f64]>,
    pub reduction: Reduction,
    pub multioutput: Multioutput,
}

/// Output shape follows the requested reduction. The max-error index is a flat zero-based index.
#[derive(Debug, PartialEq)]
pub enum RegressionValue {
    Scalar(f64),
    PerOutput(Vec<f64>),
    Elementwise(Vec<f64>),
    Indexed { value: f64, index: usize },
}

/// Evaluate row-major arrays with a fixed number of output columns.
pub fn evaluate(
    metric: RegressionMetric<'_>,
    y_true: &[f64],
    y_pred: &[f64],
    output_count: usize,
    options: RegressionOptions<'_>,
) -> Result<RegressionValue> {
    use RegressionMetric::*;

    if output_count == 0
        || y_true.is_empty()
        || y_true.len() != y_pred.len()
        || !y_true.chunks_exact(output_count).remainder().is_empty()
    {
        return Err(MetricError::new(
            "targets and predictions must have the same nonempty shape",
        ));
    }
    if y_true.iter().chain(y_pred).any(|value| !value.is_finite()) {
        return Err(MetricError::new("targets and predictions must be finite"));
    }
    let rows = y_true.len() / output_count;
    let weights = Weights::new(options.sample_weights, rows)?;

    match metric {
        MaxError { return_index } => {
            let mut maximum = (0.0, 0);
            for (index, (&actual, &predicted)) in y_true.iter().zip(y_pred).enumerate() {
                let loss = weighted((actual - predicted).abs(), weights.at(index / output_count));
                finite(loss)?;
                if loss > maximum.0 {
                    maximum = (loss, index);
                }
            }
            return if return_index {
                Ok(RegressionValue::Indexed {
                    value: maximum.0,
                    index: maximum.1,
                })
            } else {
                Ok(RegressionValue::Scalar(maximum.0))
            };
        }
        MedianAbsoluteError { normal_scale } => {
            let values =
                y_true
                    .iter()
                    .zip(y_pred)
                    .enumerate()
                    .map(|(index, (&actual, &predicted))| {
                        ((actual - predicted).abs(), weights.at(index / output_count))
                    });
            let median = median(
                values,
                weights.explicit(),
                weights.total * output_count as f64,
            );
            let value = median * if normal_scale { 1.4826 } else { 1.0 };
            return Ok(RegressionValue::Scalar(finite(value)?));
        }
        RelativeSquaredError { baseline, epsilon } => {
            validate_epsilon(epsilon)?;
            let center = match baseline {
                RegressionBaseline::Mean => mean(y_true.iter().copied()),
                RegressionBaseline::Median => median(
                    y_true.iter().map(|&value| (value, 1.0)),
                    false,
                    y_true.len() as f64,
                ),
                RegressionBaseline::Zero => 0.0,
            };
            let norm = residual_norm(y_true.iter().zip(y_pred).enumerate().map(
                |(i, (&actual, &predicted))| (actual - predicted, weights.at(i / output_count)),
            ));
            let baseline_norm = residual_norm(
                y_true
                    .iter()
                    .enumerate()
                    .map(|(i, &actual)| (actual - center, weights.at(i / output_count))),
            );
            if baseline_norm == 0.0 || baseline_norm < epsilon.sqrt() {
                return Err(MetricError::new(
                    "target deviation around the baseline is too small",
                ));
            }
            finite(baseline_norm)?;
            return Ok(RegressionValue::Scalar(finite(
                (norm / baseline_norm).powi(2),
            )?));
        }
        RSquared {
            variance_ratio,
            predictors,
            epsilon,
        } => {
            let correction = if let Some(predictors) = predictors {
                let degrees = rows.checked_sub(1).and_then(|n| n.checked_sub(predictors));
                let degrees = degrees.filter(|&n| n > 0).ok_or_else(|| {
                    MetricError::new(
                        "adjusted R-squared requires more observations than predictors plus one",
                    )
                })?;
                (rows - 1) as f64 / degrees as f64
            } else {
                1.0
            };
            return variance_scores(
                y_true,
                y_pred,
                output_count,
                weights,
                options.multioutput,
                epsilon,
                variance_ratio,
                false,
                correction,
            );
        }
        ExplainedVariance {
            variance_ratio,
            epsilon,
        } => {
            return variance_scores(
                y_true,
                y_pred,
                output_count,
                weights,
                options.multioutput,
                epsilon,
                variance_ratio,
                true,
                1.0,
            );
        }
        _ => {}
    }

    if options.multioutput == Multioutput::VarianceWeighted {
        return Err(MetricError::new(
            "variance-weighted output requires R-squared or explained variance",
        ));
    }
    let relative_scale = match metric {
        MeanBias { relative: true } => {
            let scale = mean(y_true.iter().map(|value| value.abs()));
            if scale == 0.0 {
                return Err(MetricError::new(
                    "relative mean bias requires a nonzero mean absolute target",
                ));
            }
            scale
        }
        _ => 1.0,
    };
    validate_loss(metric, y_true, y_pred)?;

    let root = matches!(metric, Mse { squared: false } | Msle { squared: false, .. });
    let mut values = if options.reduction == Reduction::None {
        Vec::with_capacity(y_true.len())
    } else if options.multioutput == Multioutput::RawValues {
        vec![0.0; output_count]
    } else {
        vec![0.0]
    };

    for (index, (&actual, &predicted)) in y_true.iter().zip(y_pred).enumerate() {
        let loss = point_loss(metric, actual, predicted, relative_scale, index);
        let mut weight = weights.at(index / output_count);
        if options.reduction == Reduction::Mean {
            weight /= weights.total;
            if options.multioutput != Multioutput::RawValues {
                weight /= output_count as f64;
            }
        }
        match options.reduction {
            Reduction::None => {
                let value = if root {
                    weighted(loss, weight.sqrt()).abs()
                } else {
                    weighted(loss, weight)
                };
                values.push(value);
            }
            Reduction::Mean | Reduction::Sum => {
                let column = if options.multioutput == Multioutput::RawValues {
                    index % output_count
                } else {
                    0
                };
                if root {
                    values[column] = values[column].hypot(weighted(loss, weight.sqrt()));
                } else {
                    values[column] += weighted(loss, weight);
                }
            }
        }
    }
    for &value in &values {
        finite(value)?;
    }
    match options.reduction {
        Reduction::None => Ok(RegressionValue::Elementwise(values)),
        _ if options.multioutput == Multioutput::RawValues => {
            Ok(RegressionValue::PerOutput(values))
        }
        _ => Ok(RegressionValue::Scalar(values[0])),
    }
}

#[derive(Clone, Copy)]
struct Weights<'a> {
    values: Option<&'a [f64]>,
    total: f64,
}

impl<'a> Weights<'a> {
    fn new(values: Option<&'a [f64]>, rows: usize) -> Result<Self> {
        let Some(weights) = values else {
            return Ok(Self {
                values,
                total: rows as f64,
            });
        };
        if weights.len() != rows
            || weights
                .iter()
                .any(|&value| !value.is_finite() || value < 0.0)
        {
            return Err(MetricError::new(
                "sample weights must match the sample count and be finite and nonnegative",
            ));
        }
        let total = weights.iter().sum::<f64>();
        if total <= 0.0 || !total.is_finite() {
            return Err(MetricError::new(
                "sample weights must have a finite positive sum",
            ));
        }
        Ok(Self { values, total })
    }

    fn at(self, row: usize) -> f64 {
        self.values.map_or(1.0, |weights| weights[row])
    }

    fn explicit(self) -> bool {
        self.values.is_some()
    }
}

fn weighted(value: f64, weight: f64) -> f64 {
    if weight == 0.0 {
        0.0
    } else {
        value * weight
    }
}

fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(MetricError::new(
            "metric result is outside the finite f64 range",
        ))
    }
}

fn mean(values: impl ExactSizeIterator<Item = f64>) -> f64 {
    let count = values.len() as f64;
    values.map(|value| value / count).sum()
}

fn residual_norm(values: impl Iterator<Item = (f64, f64)>) -> f64 {
    values.fold(0.0_f64, |norm, (value, weight)| {
        norm.hypot(weighted(value, weight.sqrt()))
    })
}

fn median(values: impl Iterator<Item = (f64, f64)>, has_weights: bool, total: f64) -> f64 {
    let mut values: Vec<_> = values.filter(|(_, weight)| *weight > 0.0).collect();
    values.sort_by(|left, right| left.0.total_cmp(&right.0));
    if !has_weights {
        let mid = values.len() / 2;
        return if values.len() % 2 == 0 {
            0.5 * values[mid - 1].0 + 0.5 * values[mid].0
        } else {
            values[mid].0
        };
    }
    let (mut previous, mut weight_sum) = (values[0].0, 0.0);
    for (value, weight) in values {
        let fraction = (total / 2.0 - weight_sum) / weight;
        if fraction <= 1.0 {
            return if previous == value {
                value
            } else {
                (1.0 - fraction) * previous + fraction * value
            };
        }
        weight_sum += weight;
        previous = value;
    }
    previous
}

fn validate_epsilon(epsilon: f64) -> Result<()> {
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Err(MetricError::new("epsilon must be finite and nonnegative"));
    }
    Ok(())
}

fn validate_loss(metric: RegressionMetric<'_>, y_true: &[f64], y_pred: &[f64]) -> Result<()> {
    use RegressionMetric::*;
    match metric {
        Mape { epsilon } => {
            validate_epsilon(epsilon)?;
            if y_true
                .iter()
                .any(|value| *value == 0.0 || value.abs() < epsilon)
            {
                return Err(MetricError::new(
                    "mean absolute percentage error requires targets away from zero",
                ));
            }
        }
        Smape { epsilon } => validate_epsilon(epsilon)?,
        Msle { epsilon, .. } => {
            validate_epsilon(epsilon)?;
            if y_true
                .iter()
                .chain(y_pred)
                .any(|&value| value <= -1.0 + epsilon)
            {
                return Err(MetricError::new(
                    "mean squared log error requires values greater than -1 plus epsilon",
                ));
            }
        }
        Huber { delta } if !delta.is_finite() || delta <= 0.0 => {
            return Err(MetricError::new("delta must be finite and positive"));
        }
        Tweedie {
            power,
            epsilon,
            safe_log,
        } => {
            validate_epsilon(epsilon)?;
            if !power.is_finite() || (power > 0.0 && power < 1.0) {
                return Err(MetricError::new(
                    "Tweedie power must be finite and at most zero or at least one",
                ));
            }
            if safe_log && !(0.0 < epsilon && epsilon <= (-1.0_f64).exp()) {
                return Err(MetricError::new(
                    "safe logarithms require epsilon in (0, exp(-1)]",
                ));
            }
            if (power != 0.0 && y_pred.iter().any(|&value| value <= 0.0))
                || (power >= 1.0 && y_true.iter().any(|&value| value < 0.0))
                || (power >= 2.0 && y_true.contains(&0.0))
            {
                return Err(MetricError::new(
                    "targets or predictions are outside the Tweedie power domain",
                ));
            }
        }
        Pinball { quantiles } => {
            let in_range = |quantile| 0.0 < quantile && quantile < 1.0;
            let valid = match quantiles {
                Quantiles::Scalar(quantile) => in_range(quantile),
                Quantiles::Elementwise(quantiles) => {
                    quantiles.len() == y_true.len() && quantiles.iter().copied().all(in_range)
                }
            };
            if !valid {
                return Err(MetricError::new(
                    "tau must be in (0, 1) and its array shape must match targets",
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

fn point_loss(
    metric: RegressionMetric<'_>,
    actual: f64,
    predicted: f64,
    relative_scale: f64,
    index: usize,
) -> f64 {
    use RegressionMetric::*;
    let residual = actual - predicted;
    let absolute = residual.abs();
    match metric {
        Mae => absolute,
        Mse { squared: true } => absolute.powi(2),
        Mse { squared: false } => absolute,
        Mape { epsilon } => {
            let scale = actual.abs().max(predicted.abs()).max(epsilon);
            100.0
                * ((actual / scale - predicted / scale).abs()
                    / (actual.abs() / scale + epsilon / scale))
        }
        Msle { squared, epsilon } => {
            let difference = (actual + epsilon).ln_1p() - (predicted + epsilon).ln_1p();
            if squared {
                difference.powi(2)
            } else {
                difference
            }
        }
        MeanBias { .. } => residual / relative_scale,
        Smape { epsilon } => {
            let scale = actual.abs().max(predicted.abs()).max(epsilon);
            if scale == 0.0 {
                return 0.0;
            }
            let (actual, predicted) = (actual / scale, predicted / scale);
            200.0
                * ((actual - predicted).abs() / (actual.abs() + predicted.abs() + epsilon / scale))
        }
        Huber { delta } => {
            let capped = delta.min(absolute);
            capped * (absolute - 0.5 * capped)
        }
        LogCosh { approximate: true } => {
            if absolute < 1.0 {
                0.5 * absolute.powi(2)
            } else {
                absolute - std::f64::consts::LN_2
            }
        }
        LogCosh { approximate: false } => {
            if absolute < 1.0 {
                // cosh(x) - 1 = 2 sinh(x / 2)^2, avoiding cancellation near zero.
                (2.0 * (0.5 * absolute).sinh().powi(2)).ln_1p()
            } else {
                absolute + (-2.0 * absolute).exp().ln_1p() - std::f64::consts::LN_2
            }
        }
        Tweedie {
            power,
            epsilon,
            safe_log,
        } => tweedie(actual, predicted, power, epsilon, safe_log),
        Pinball { quantiles } => {
            let alpha = match quantiles {
                Quantiles::Scalar(alpha) => alpha,
                Quantiles::Elementwise(alpha) => alpha[index],
            };
            if residual >= 0.0 {
                alpha * residual
            } else {
                (alpha - 1.0) * residual
            }
        }
        _ => unreachable!("non-elementwise metrics are handled before iterating"),
    }
}

fn tweedie(actual: f64, predicted: f64, power: f64, epsilon: f64, safe_log: bool) -> f64 {
    if actual == predicted {
        return 0.0;
    }
    let log_ratio = || {
        let value = actual.ln() - predicted.ln();
        if safe_log {
            value.clamp(epsilon.ln(), -epsilon.ln())
        } else {
            value
        }
    };
    if power == 0.0 {
        (actual - predicted).powi(2)
    } else if power == 1.0 {
        let log_term = if actual == 0.0 {
            0.0
        } else {
            actual * log_ratio()
        };
        2.0 * (log_term + predicted - actual)
    } else if power == 2.0 {
        let log = log_ratio();
        2.0 * (log.exp_m1() - log)
    } else {
        2.0 * (actual.max(0.0).powf(2.0 - power) / ((1.0 - power) * (2.0 - power))
            - actual * predicted.powf(1.0 - power) / (1.0 - power)
            + predicted.powf(2.0 - power) / (2.0 - power))
    }
}

#[allow(clippy::too_many_arguments)]
fn variance_scores(
    y_true: &[f64],
    y_pred: &[f64],
    outputs: usize,
    weights: Weights<'_>,
    multioutput: Multioutput,
    epsilon: f64,
    variance_ratio: bool,
    explained: bool,
    correction: f64,
) -> Result<RegressionValue> {
    validate_epsilon(epsilon)?;
    let mut scores = Vec::with_capacity(outputs);
    let mut baselines = Vec::with_capacity(outputs);
    for column in 0..outputs {
        let truth = y_true.chunks_exact(outputs).map(|row| row[column]);
        let prediction = y_pred.chunks_exact(outputs).map(|row| row[column]);
        let residuals = truth.clone().zip(prediction.clone()).map(|(a, b)| a - b);
        let mean_of = |values: &mut dyn Iterator<Item = f64>| -> f64 {
            values
                .enumerate()
                .map(|(row, value)| weighted(value, weights.at(row) / weights.total))
                .sum()
        };
        let norm_of = |values: &mut dyn Iterator<Item = f64>, center: f64| -> f64 {
            residual_norm(
                values
                    .enumerate()
                    .map(|(row, value)| (value - center, weights.at(row) / weights.total)),
            )
        };
        let target_mean = mean_of(&mut truth.clone());
        let baseline = norm_of(&mut truth.clone(), target_mean);
        if baseline == 0.0 || baseline < epsilon.sqrt() {
            if explained {
                scores.push(0.0);
                baselines.push(0.0);
                continue;
            }
            return Err(MetricError::new(
                "target variance must be positive and above epsilon",
            ));
        }
        finite(baseline)?;
        let score = if variance_ratio {
            let prediction_mean = mean_of(&mut prediction.clone());
            (norm_of(&mut prediction.clone(), prediction_mean) / baseline).powi(2)
        } else {
            let residual_mean = if explained {
                mean_of(&mut residuals.clone())
            } else {
                0.0
            };
            1.0 - (norm_of(&mut residuals.clone(), residual_mean) / baseline).powi(2)
        };
        scores.push(finite(score + (score - 1.0) * (correction - 1.0))?);
        baselines.push(baseline);
    }
    match multioutput {
        Multioutput::RawValues => Ok(RegressionValue::PerOutput(scores)),
        Multioutput::UniformAverage => {
            Ok(RegressionValue::Scalar(finite(mean(scores.into_iter()))?))
        }
        Multioutput::VarianceWeighted => {
            let largest = baselines.iter().copied().fold(0.0, f64::max);
            if largest == 0.0 {
                return Ok(RegressionValue::Scalar(0.0));
            }
            let (value, total) = scores.into_iter().zip(baselines).fold(
                (0.0, 0.0),
                |(value, total), (score, baseline)| {
                    let weight = (baseline / largest).powi(2);
                    (value + score * weight, total + weight)
                },
            );
            Ok(RegressionValue::Scalar(finite(value / total)?))
        }
    }
}

fn scalar(metric: RegressionMetric<'_>, y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    match evaluate(metric, y_true, y_pred, 1, RegressionOptions::default())? {
        RegressionValue::Scalar(value) => Ok(value),
        _ => unreachable!("scalar metrics use scalar output"),
    }
}

/// Mean absolute residual.
pub fn mean_absolute_error(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    scalar(RegressionMetric::Mae, y_true, y_pred)
}

/// Mean squared residual.
pub fn mean_squared_error(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    scalar(RegressionMetric::Mse { squared: true }, y_true, y_pred)
}

/// Root mean squared residual.
pub fn root_mean_squared_error(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    scalar(RegressionMetric::Mse { squared: false }, y_true, y_pred)
}

/// Mean signed residual, target minus prediction.
pub fn mean_bias_deviation(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    scalar(
        RegressionMetric::MeanBias { relative: false },
        y_true,
        y_pred,
    )
}

/// Relative squared error using the target mean as baseline.
pub fn relative_squared_error(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    scalar(
        RegressionMetric::RelativeSquaredError {
            baseline: RegressionBaseline::Mean,
            epsilon: 0.0,
        },
        y_true,
        y_pred,
    )
}

/// Coefficient of determination.
pub fn r_squared(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    scalar(
        RegressionMetric::RSquared {
            variance_ratio: false,
            predictors: None,
            epsilon: 0.0,
        },
        y_true,
        y_pred,
    )
}

/// Coefficient of determination corrected for the number of predictors.
pub fn adjusted_r_squared(y_true: &[f64], y_pred: &[f64], predictors: usize) -> Result<f64> {
    scalar(
        RegressionMetric::RSquared {
            variance_ratio: false,
            predictors: Some(predictors),
            epsilon: 0.0,
        },
        y_true,
        y_pred,
    )
}

/// Mean absolute relative error expressed as a percentage.
pub fn mean_absolute_percentage_error(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    scalar(RegressionMetric::Mape { epsilon: 1e-10 }, y_true, y_pred)
}

/// Mean symmetric absolute relative error expressed as a percentage, in [0, 200].
pub fn symmetric_mean_absolute_percentage_error(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    scalar(RegressionMetric::Smape { epsilon: 1e-10 }, y_true, y_pred)
}

/// Mean Huber loss with positive threshold delta.
pub fn huber_loss(y_true: &[f64], y_pred: &[f64], delta: f64) -> Result<f64> {
    scalar(RegressionMetric::Huber { delta }, y_true, y_pred)
}

/// Mean squared difference of `ln(1 + value)`.
pub fn mean_squared_log_error(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    scalar(
        RegressionMetric::Msle {
            squared: true,
            epsilon: 1e-15,
        },
        y_true,
        y_pred,
    )
}

/// Root mean squared logarithmic error.
pub fn root_mean_squared_log_error(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    scalar(
        RegressionMetric::Msle {
            squared: false,
            epsilon: 1e-15,
        },
        y_true,
        y_pred,
    )
}

/// Mean logarithm of the hyperbolic cosine of residuals.
pub fn log_cosh_loss(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    scalar(
        RegressionMetric::LogCosh { approximate: false },
        y_true,
        y_pred,
    )
}

/// Fraction of target variance explained by the predictions.
pub fn explained_variance(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    scalar(
        RegressionMetric::ExplainedVariance {
            variance_ratio: false,
            epsilon: 0.0,
        },
        y_true,
        y_pred,
    )
}

/// Median of the absolute residuals.
pub fn median_absolute_error(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    scalar(
        RegressionMetric::MedianAbsoluteError {
            normal_scale: false,
        },
        y_true,
        y_pred,
    )
}

/// Largest absolute residual.
pub fn max_error(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    scalar(
        RegressionMetric::MaxError {
            return_index: false,
        },
        y_true,
        y_pred,
    )
}

/// Mean Tweedie deviance for power no greater than zero or no less than one.
pub fn mean_tweedie_deviance(y_true: &[f64], y_pred: &[f64], power: f64) -> Result<f64> {
    scalar(
        RegressionMetric::Tweedie {
            power,
            epsilon: 1e-10,
            safe_log: false,
        },
        y_true,
        y_pred,
    )
}

/// Mean quantile loss at alpha in (0, 1).
pub fn mean_pinball_loss(y_true: &[f64], y_pred: &[f64], alpha: f64) -> Result<f64> {
    scalar(
        RegressionMetric::Pinball {
            quantiles: Quantiles::Scalar(alpha),
        },
        y_true,
        y_pred,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: Result<f64>, expected: f64) {
        let actual = actual.unwrap();
        assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
    }

    #[test]
    fn regression_formulas() {
        let truth = [1.0, 2.0, 3.0];
        let prediction = [1.0, 3.0, 1.0];
        close(mean_absolute_error(&truth, &prediction), 1.0);
        close(mean_squared_error(&truth, &prediction), 5.0 / 3.0);
        close(
            root_mean_squared_error(&truth, &prediction),
            (5.0_f64 / 3.0).sqrt(),
        );
        close(mean_bias_deviation(&truth, &prediction), 1.0 / 3.0);
        close(relative_squared_error(&truth, &prediction), 2.5);
        close(r_squared(&truth, &prediction), -1.5);
        close(adjusted_r_squared(&truth, &prediction, 1), -4.0);
        close(
            mean_absolute_percentage_error(&truth, &prediction),
            100.0 * (1.0 / (2.0 + 1e-10) + 2.0 / (3.0 + 1e-10)) / 3.0,
        );
        close(
            symmetric_mean_absolute_percentage_error(&truth, &prediction),
            200.0 * (1.0 / (5.0 + 1e-10) + 2.0 / (4.0 + 1e-10)) / 3.0,
        );
        close(huber_loss(&truth, &prediction, 1.0), 2.0 / 3.0);
        close(
            mean_squared_log_error(&truth, &prediction),
            ((0.75_f64).ln().powi(2) + (2.0_f64).ln().powi(2)) / 3.0,
        );
        close(
            root_mean_squared_log_error(&truth, &prediction),
            mean_squared_log_error(&truth, &prediction).unwrap().sqrt(),
        );
        close(
            log_cosh_loss(&[0.0], &[1000.0]),
            1000.0 - std::f64::consts::LN_2,
        );
        close(explained_variance(&truth, &prediction), -4.0 / 3.0);
        close(median_absolute_error(&truth, &prediction), 1.0);
        close(max_error(&truth, &prediction), 2.0);
        close(mean_tweedie_deviance(&[0.0, 2.0], &[1.0, 2.0], 1.0), 1.0);
        close(
            mean_tweedie_deviance(&[2.0], &[1.0], 2.0),
            2.0 * (1.0 - 2.0_f64.ln()),
        );
        close(mean_pinball_loss(&truth, &prediction, 0.25), 1.25 / 3.0);
    }

    #[test]
    fn weighted_multioutput_losses_and_indexed_max() {
        let truth = [1.0, 2.0, 4.0, 9.0];
        let prediction = [0.0, 2.0, 1.0, 5.0];
        let options = RegressionOptions {
            sample_weights: Some(&[1.0, 3.0]),
            multioutput: Multioutput::RawValues,
            reduction: Reduction::Mean,
        };
        assert_eq!(
            evaluate(RegressionMetric::Mae, &truth, &prediction, 2, options).unwrap(),
            RegressionValue::PerOutput(vec![2.5, 3.0])
        );
        assert_eq!(
            evaluate(
                RegressionMetric::MaxError { return_index: true },
                &truth,
                &prediction,
                2,
                options
            )
            .unwrap(),
            RegressionValue::Indexed {
                value: 12.0,
                index: 3
            }
        );
        let options = RegressionOptions {
            reduction: Reduction::None,
            ..RegressionOptions::default()
        };
        assert_eq!(
            evaluate(
                RegressionMetric::Pinball {
                    quantiles: Quantiles::Elementwise(&[0.25, 0.5, 0.5, 0.75])
                },
                &truth,
                &prediction,
                2,
                options
            )
            .unwrap(),
            RegressionValue::Elementwise(vec![0.25, 0.0, 1.5, 3.0])
        );
    }

    #[test]
    fn rejects_invalid_domains() {
        assert!(mean_squared_error(&[1.0, 2.0], &[1.0]).is_err());
        assert!(mean_absolute_error(&[f64::NAN], &[1.0]).is_err());
        assert!(mean_absolute_percentage_error(&[0.0], &[1.0]).is_err());
        assert!(mean_squared_log_error(&[-1.0], &[0.0]).is_err());
        assert!(r_squared(&[1.0, 1.0], &[1.0, 1.0]).is_err());
        assert!(adjusted_r_squared(&[1.0, 2.0], &[1.0, 2.0], 1).is_err());
        assert!(mean_tweedie_deviance(&[1.0], &[1.0], 0.5).is_err());
        assert!(mean_tweedie_deviance(&[0.0], &[1.0], 2.0).is_err());
        assert!(mean_pinball_loss(&[0.0], &[1.0], f64::NAN).is_err());
    }
}
