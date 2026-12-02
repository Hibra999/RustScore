//! Additional regression scores with explicit reference conventions.

use crate::regression::{self, RegressionMetric, RegressionOptions, RegressionValue};
use crate::{MetricError, Result};

struct SampleWeights<'a> {
    values: Option<&'a [f64]>,
    total: f64,
}

impl<'a> SampleWeights<'a> {
    fn new(values: Option<&'a [f64]>, rows: usize) -> Result<Self> {
        let total = match values {
            None => rows as f64,
            Some(weights)
                if weights.len() == rows && weights.iter().all(|w| w.is_finite() && *w >= 0.0) =>
            {
                weights.iter().sum()
            }
            Some(_) => {
                return Err(MetricError::new(
                    "sample_weights must contain one finite nonnegative weight per observation",
                ))
            }
        };
        if !total.is_finite() || total <= 0.0 {
            return Err(MetricError::new(
                "sample_weights must have a finite positive sum",
            ));
        }
        Ok(Self { values, total })
    }

    fn at(&self, row: usize) -> f64 {
        self.values.map_or(1.0, |weights| weights[row])
    }

    fn mean(&self, values: impl Iterator<Item = f64>) -> f64 {
        values
            .enumerate()
            .filter(|(i, _)| self.at(*i) > 0.0)
            .map(|(i, value)| self.at(i) / self.total * value)
            .sum()
    }
}

fn validate(truth: &[f64], prediction: &[f64], outputs: usize) -> Result<usize> {
    if outputs == 0
        || truth.is_empty()
        || truth.len() != prediction.len()
        || !truth.len().is_multiple_of(outputs)
        || truth
            .iter()
            .chain(prediction)
            .any(|value| !value.is_finite())
    {
        return Err(MetricError::new(
            "targets and predictions must have the same nonempty shape and finite values",
        ));
    }
    Ok(truth.len() / outputs)
}

fn scalar(
    metric: RegressionMetric<'_>,
    truth: &[f64],
    prediction: &[f64],
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    let value = regression::evaluate(
        metric,
        truth,
        prediction,
        1,
        RegressionOptions {
            sample_weights,
            ..RegressionOptions::default()
        },
    )?;
    match value {
        RegressionValue::Scalar(value) => Ok(value),
        _ => Err(MetricError::new("expected a scalar regression result")),
    }
}

fn rmse(truth: &[f64], prediction: &[f64], sample_weights: Option<&[f64]>) -> Result<f64> {
    scalar(
        RegressionMetric::Mse { squared: false },
        truth,
        prediction,
        sample_weights,
    )
}

/// Absolute error relative to a predictor that always uses the reference mean.
pub fn relative_absolute_error(
    truth: &[f64],
    prediction: &[f64],
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    let absolute = scalar(RegressionMetric::Mae, truth, prediction, sample_weights)?;
    let weights = SampleWeights::new(sample_weights, truth.len())?;
    let center = weights.mean(truth.iter().copied());
    let baseline = weights.mean(truth.iter().map(|value| (value - center).abs()));
    Ok(absolute / baseline)
}

/// Ratio of yardstick's unbiased reference standard deviation to RMSE.
pub fn rpd(truth: &[f64], prediction: &[f64], sample_weights: Option<&[f64]>) -> Result<f64> {
    let rmse = rmse(truth, prediction, sample_weights)?;
    let weights = SampleWeights::new(sample_weights, truth.len())?;
    if truth.len() == 1 {
        return Ok(f64::NAN);
    }
    let center = weights.mean(truth.iter().copied());
    let variance = weights.mean(truth.iter().map(|value| (value - center).powi(2)));
    let correction = 1.0
        - (0..truth.len())
            .map(|i| (weights.at(i) / weights.total).powi(2))
            .sum::<f64>();
    Ok((variance / correction).sqrt() / rmse)
}

fn interpolate(left: f64, right: f64, weight: f64) -> f64 {
    left * (1.0 - weight) + right * weight
}

fn type_seven(values: &[f64], probability: f64) -> f64 {
    let index = ((values.len() - 1) as f64) * probability;
    let floor = index.floor() as usize;
    interpolate(values[floor], values[index.ceil() as usize], index.fract())
}

fn weighted_type_four(values: &[f64], weights: &SampleWeights<'_>) -> Vec<(f64, f64)> {
    let mut sorted: Vec<_> = values
        .iter()
        .enumerate()
        .map(|(i, &value)| (value, weights.at(i)))
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut cumulative = 0.0;
    let sorted_cdf: Vec<_> = sorted
        .into_iter()
        .map(|(value, weight)| {
            cumulative += weight;
            (cumulative / weights.total, value)
        })
        .collect();
    // stats::approx() groups equal CDF positions and averages their ordinates.
    sorted_cdf
        .chunk_by(|a, b| a.0 == b.0)
        .map(|group| {
            (
                group[0].0,
                group
                    .iter()
                    .map(|&(_, value)| value / group.len() as f64)
                    .sum(),
            )
        })
        .collect()
}

fn percentile_cdf(cdf: &[(f64, f64)], probability: f64) -> f64 {
    let index = cdf.partition_point(|&(p, _)| p < probability);
    if index == 0 {
        return cdf[0].1;
    }
    if index == cdf.len() {
        return cdf[index - 1].1;
    }
    let (x0, y0) = cdf[index - 1];
    let (x1, y1) = cdf[index];
    interpolate(y0, y1, (probability - x0) / (x1 - x0))
}

/// Ratio of the reference IQR to RMSE with yardstick's quantile conventions.
pub fn rpiq(truth: &[f64], prediction: &[f64], sample_weights: Option<&[f64]>) -> Result<f64> {
    let rmse = rmse(truth, prediction, sample_weights)?;
    let iqr = if sample_weights.is_some() {
        let cdf = weighted_type_four(truth, &SampleWeights::new(sample_weights, truth.len())?);
        if truth.len() > 1 && cdf.len() < 2 {
            return Err(MetricError::new(
                "weighted RPIQ needs two distinct cumulative weight positions",
            ));
        }
        percentile_cdf(&cdf, 0.75) - percentile_cdf(&cdf, 0.25)
    } else {
        let mut sorted = truth.to_vec();
        sorted.sort_by(f64::total_cmp);
        type_seven(&sorted, 0.75) - type_seven(&sorted, 0.25)
    };
    Ok(iqr / rmse)
}

/// RMSE divided by the range of the reference observations, as in yardstick.
pub fn rmse_relative(
    truth: &[f64],
    prediction: &[f64],
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    let rmse = rmse(truth, prediction, sample_weights)?;
    let min = truth.iter().copied().fold(f64::INFINITY, f64::min);
    let max = truth.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Ok(rmse / (max - min))
}

#[derive(Clone, Copy, Debug)]
pub enum SmapeVariant {
    Yardstick,
    Evaluate,
    TorchMetrics,
    AllMetrics,
}

/// Per-output SMAPE with a selected denominator stabilization and output scale.
pub fn smape(
    truth: &[f64],
    prediction: &[f64],
    outputs: usize,
    weights: Option<&[f64]>,
    variant: SmapeVariant,
) -> Result<Vec<f64>> {
    let rows = validate(truth, prediction, outputs)?;
    let weights = SampleWeights::new(weights, rows)?;
    let epsilon = match variant {
        SmapeVariant::Yardstick => 0.0,
        SmapeVariant::Evaluate => f64::EPSILON,
        SmapeVariant::TorchMetrics => 1.17e-6,
        SmapeVariant::AllMetrics => 1e-10,
    };
    let mut scores = vec![0.0; outputs];
    for (row, (actual, predicted)) in truth
        .chunks_exact(outputs)
        .zip(prediction.chunks_exact(outputs))
        .enumerate()
    {
        let weight = weights.at(row) / weights.total;
        if weight == 0.0 {
            continue;
        }
        for (column, (&a, &p)) in actual.iter().zip(predicted).enumerate() {
            let scale = a.abs().max(p.abs()).max(epsilon);
            if scale == 0.0 {
                scores[column] = f64::NAN;
                continue;
            }
            let (a, p, epsilon) = (a / scale, p / scale, epsilon / scale);
            let absolute_sum = a.abs() + p.abs();
            let (denominator, multiplier) = match variant {
                SmapeVariant::Yardstick => (absolute_sum, 200.0),
                SmapeVariant::Evaluate => (a.abs().max(epsilon) + p.abs().max(epsilon), 2.0),
                SmapeVariant::TorchMetrics => (absolute_sum.max(epsilon), 2.0),
                SmapeVariant::AllMetrics => (absolute_sum + epsilon, 200.0),
            };
            scores[column] += weight * multiplier * ((a - p).abs() / denominator);
        }
    }
    Ok(scores)
}

pub(crate) fn averaged_weighted_quantile(values: &mut [(f64, f64)], alpha: f64) -> f64 {
    values.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total = values.iter().map(|&(_, weight)| weight).sum::<f64>();
    let target = (alpha * total).max(f64::from_bits(1));
    let mut cumulative = 0.0;
    for (i, &(value, weight)) in values.iter().enumerate() {
        cumulative += weight;
        if cumulative >= target {
            if cumulative - target > f64::EPSILON {
                return value;
            }
            return values[i + 1..]
                .iter()
                .find(|(_, weight)| *weight > 0.0)
                .map_or(value, |&(next, _)| interpolate(value, next, 0.5));
        }
    }
    values.last().expect("each output has at least one value").0
}

/// Fraction of the baseline pinball loss explained by a quantile forecast.
pub fn d2_pinball_score(
    truth: &[f64],
    prediction: &[f64],
    outputs: usize,
    alpha: f64,
    sample_weights: Option<&[f64]>,
) -> Result<Vec<f64>> {
    let rows = validate(truth, prediction, outputs)?;
    let weights = SampleWeights::new(sample_weights, rows)?;
    if !(0.0..=1.0).contains(&alpha) {
        return Err(MetricError::new("alpha must be between zero and one"));
    }
    if rows < 2 {
        return Ok(vec![f64::NAN; outputs]);
    }
    let loss = |target: f64, estimate: f64| {
        if target >= estimate {
            alpha * (target - estimate)
        } else {
            (1.0 - alpha) * (estimate - target)
        }
    };
    let mut quantiles = Vec::with_capacity(rows);
    Ok((0..outputs)
        .map(|column| {
            let observed = truth.chunks_exact(outputs).map(|row| row[column]);
            let predicted = prediction.chunks_exact(outputs).map(|row| row[column]);
            quantiles.clear();
            quantiles.extend(
                observed
                    .clone()
                    .enumerate()
                    .map(|(row, value)| (value, weights.at(row))),
            );
            let median = averaged_weighted_quantile(&mut quantiles, alpha);
            let numerator = weights.mean(
                observed
                    .clone()
                    .zip(predicted)
                    .map(|(actual, predicted)| loss(actual, predicted)),
            );
            let denominator = weights.mean(observed.map(|actual| loss(actual, median)));
            if numerator == 0.0 {
                1.0
            } else if denominator == 0.0 {
                0.0
            } else {
                1.0 - numerator / denominator
            }
        })
        .collect())
}

/// Mean Tweedie deviance with the strict numerical convention used by scikit-learn.
pub fn deviance(
    truth: &[f64],
    prediction: &[f64],
    power: f64,
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    scalar(
        RegressionMetric::Tweedie {
            power,
            epsilon: 0.0,
            safe_log: false,
        },
        truth,
        prediction,
        sample_weights,
    )
}

/// Fraction of the weighted-mean baseline Tweedie deviance explained by a forecast.
pub fn d2_tweedie_score(
    truth: &[f64],
    prediction: &[f64],
    power: f64,
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    let rows = validate(truth, prediction, 1)?;
    let weights = SampleWeights::new(sample_weights, rows)?;
    if rows < 2 {
        return Ok(f64::NAN);
    }
    let numerator = deviance(truth, prediction, power, sample_weights)?;
    let mean = weights.mean(truth.iter().copied());
    if mean == 0.0 && power >= 1.0 {
        let denominator = if power == 1.0 { 0.0 } else { f64::NAN };
        return Ok(1.0 - numerator / denominator);
    }
    if mean <= 0.0 && power < 0.0 {
        // Scikit-learn's constant baseline uses the unvalidated mean even if the
        // observations were negative. Noninteger powers may have no real result.
        let denominator = weights.mean(truth.iter().map(|&value| {
            2.0 * (value.max(0.0).powf(2.0 - power) / ((1.0 - power) * (2.0 - power))
                - value * mean.powf(1.0 - power) / (1.0 - power)
                + mean.powf(2.0 - power) / (2.0 - power))
        }));
        return Ok(1.0 - numerator / denominator);
    }
    let baseline = vec![mean; rows];
    let denominator = deviance(truth, &baseline, power, sample_weights)?;
    Ok(1.0 - numerator / denominator)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-10,
            "{actual} differs from {expected}"
        );
    }

    #[test]
    fn yardstick_errors_match_weighted_reference() {
        let true_values = [1.0, 3.0, 9.0, 10.0];
        let predicted = [2.0, 2.0, 8.0, 14.0];
        let weights = [0.0, 2.0, 1.0, 3.0];
        close(
            rpd(&true_values, &predicted, None).unwrap(),
            2.0304696544257586,
        );
        close(
            rpd(&true_values, &predicted, Some(&weights)).unwrap(),
            1.404_728_454_928_411,
        );
        close(
            rpiq(&true_values, &predicted, None).unwrap(),
            3.0971124072525837,
        );
        close(
            rpiq(&true_values, &predicted, Some(&weights)).unwrap(),
            2.4009801919951235,
        );
        close(
            rmse_relative(&true_values, &predicted, Some(&weights)).unwrap(),
            0.32394177193585005,
        );
        close(
            smape(
                &true_values,
                &predicted,
                1,
                Some(&weights),
                SmapeVariant::Yardstick,
            )
            .unwrap()[0],
            31.960784313725494,
        );
        close(
            relative_absolute_error(&true_values, &predicted, None).unwrap(),
            7.0 / 15.0,
        );
    }

    #[test]
    fn smape_scales_and_floors_match_each_variant() {
        let score = |variant| smape(&[0.0, 1.0], &[0.0, 2.0], 1, None, variant).unwrap()[0];
        assert!(score(SmapeVariant::Yardstick).is_nan());
        close(score(SmapeVariant::Evaluate), 1.0 / 3.0);
        close(score(SmapeVariant::TorchMetrics), 1.0 / 3.0);
        close(score(SmapeVariant::AllMetrics), 100.0 / (3.0 + 1e-10));
        let score = |variant| smape(&[0.0], &[f64::EPSILON], 1, None, variant).unwrap()[0];
        close(score(SmapeVariant::Evaluate), 1.0);
        assert!(score(SmapeVariant::TorchMetrics) < 1e-8);
    }

    #[test]
    fn sklearn_weighted_d2_pinball_and_absolute_error() {
        let t = [1.0, 3.0, 3.0, 2.0, 9.0, 4.0, 10.0, 8.0];
        let p = [2.0, 1.0, 2.0, 3.0, 8.0, 6.0, 14.0, 7.0];
        let w = [0.0, 2.0, 1.0, 3.0];
        for (alpha, expected) in [
            (0.0, [0.0, 0.0]),
            (0.25, [-4.0 / 9.0, 0.25]),
            (0.5, [0.0, 0.5625]),
            (1.0, [0.0, 0.0]),
        ] {
            let scores = d2_pinball_score(&t, &p, 2, alpha, Some(&w)).unwrap();
            for (actual, expected) in scores.into_iter().zip(expected) {
                close(actual, expected);
            }
        }
        assert_eq!(
            d2_pinball_score(&[1.0; 3], &[1.0; 3], 1, 0.5, None).unwrap(),
            [1.0]
        );
        assert!(d2_pinball_score(&[1.0], &[1.0], 1, 0.5, None).unwrap()[0].is_nan());
    }

    #[test]
    fn sklearn_weighted_tweedie_scores_and_named_deviances() {
        let t = [1.0, 3.0, 9.0, 10.0];
        let p = [2.0, 2.0, 8.0, 14.0];
        let w = [0.0, 2.0, 1.0, 3.0];
        for (power, expected) in [
            (-1.0, -0.48831635710005905),
            (0.0, 0.1707317073170732),
            (1.0, 0.4975144660465949),
            (1.5, 0.5606629288048732),
            (2.0, 0.557222383892209),
            (3.0, 0.3055867346938781),
        ] {
            close(d2_tweedie_score(&t, &p, power, Some(&w)).unwrap(), expected);
        }
        close(deviance(&t, &p, 1.0, Some(&w)).unwrap(), 0.7995569569733495);
        close(
            deviance(&t, &p, 2.0, Some(&w)).unwrap(),
            0.11618686694935636,
        );
        let negative = [-3.0, -2.0, -1.0];
        let positive = [1.0, 2.0, 1.0];
        close(
            d2_tweedie_score(&negative, &positive, -1.0, None).unwrap(),
            -4.0 / 3.0,
        );
        assert!(d2_tweedie_score(&negative, &positive, -1.5, None)
            .unwrap()
            .is_nan());
        assert!(rpiq(&t, &p, Some(&[1.0, 0.0, 0.0, 0.0])).is_err());
    }
}
