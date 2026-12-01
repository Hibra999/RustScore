//! Mean absolute scaled error and quantile forecast scores.

use crate::regression::{self, Multioutput, RegressionMetric, RegressionOptions, RegressionValue};
use crate::{MetricError, Result};

#[derive(Clone, Copy, Debug, Default)]
pub enum MaseMultioutput<'a> {
    #[default]
    UniformAverage,
    RawValues,
    Weighted(&'a [f64]),
}

#[derive(Clone, Copy, Debug)]
pub struct MaseOptions<'a> {
    pub periodicity: usize,
    pub sample_weights: Option<&'a [f64]>,
    pub multioutput: MaseMultioutput<'a>,
}

impl Default for MaseOptions<'_> {
    fn default() -> Self {
        Self {
            periodicity: 1,
            sample_weights: None,
            multioutput: MaseMultioutput::UniformAverage,
        }
    }
}

/// Seasonal-naive scaled MAE for one or more row-major output columns.
/// With output averaging, aggregate each MAE before taking their ratio.
pub fn mase(
    truth: &[f64],
    prediction: &[f64],
    training: &[f64],
    columns: usize,
    options: MaseOptions<'_>,
) -> Result<RegressionValue> {
    let lag = columns
        .checked_mul(options.periodicity)
        .filter(|&lag| lag > 0 && lag < training.len())
        .ok_or_else(|| {
            MetricError::new("periodicity must be positive and shorter than the training series")
        })?;
    let output_weights = match options.multioutput {
        MaseMultioutput::Weighted(weights) => {
            if columns < 2 {
                return Err(MetricError::new(
                    "custom multioutput weights require multiple outputs",
                ));
            }
            validate_weights(weights, columns, false)?;
            let total: f64 = weights.iter().sum();
            if total <= 0.0 || !total.is_finite() {
                return Err(MetricError::new(
                    "multioutput weights must have a finite positive sum",
                ));
            }
            Some((weights, total))
        }
        _ => None,
    };
    let errors = |truth: &[f64], prediction: &[f64], sample_weights| match regression::evaluate(
        RegressionMetric::Mae,
        truth,
        prediction,
        columns,
        RegressionOptions {
            sample_weights,
            multioutput: Multioutput::RawValues,
            ..Default::default()
        },
    )? {
        RegressionValue::PerOutput(values) => Ok(values),
        _ => unreachable!("raw mean absolute errors return a value per output"),
    };
    let baseline = errors(&training[lag..], &training[..training.len() - lag], None)?;
    let forecast = errors(truth, prediction, options.sample_weights)?;
    let scaled = |error: f64, scale: f64| -> Result<f64> {
        let value = error / scale.max(f64::EPSILON);
        if !value.is_finite() {
            return Err(MetricError::new(
                "scaled forecast error exceeds the numeric range",
            ));
        }
        Ok(value)
    };
    if matches!(options.multioutput, MaseMultioutput::RawValues) {
        return forecast
            .into_iter()
            .zip(baseline)
            .map(|(error, scale)| scaled(error, scale))
            .collect::<Result<_>>()
            .map(RegressionValue::PerOutput);
    }
    let aggregate = |values: &[f64]| -> f64 {
        match output_weights {
            Some((weights, total)) => values
                .iter()
                .zip(weights)
                .map(|(&value, &weight)| value * (weight / total))
                .sum(),
            None => values.iter().map(|value| value / columns as f64).sum(),
        }
    };
    scaled(aggregate(&forecast), aggregate(&baseline)).map(RegressionValue::Scalar)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MissingQuantiles {
    #[default]
    Impute,
    Drop,
    Propagate,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct IntervalScoreOptions<'a> {
    pub quantile_levels: Option<&'a [f64]>,
    pub missing: MissingQuantiles,
    pub na_rm: bool,
    pub case_weights: Option<&'a [f64]>,
}

/// Twice the mean pinball loss per observation, averaged with optional case weights.
/// NaN truth, estimates, and case weights represent missing values.
pub fn weighted_interval_score(
    truth: &[f64],
    estimates: &[Vec<f64>],
    estimate_levels: &[f64],
    options: IntervalScoreOptions<'_>,
) -> Result<f64> {
    validate_levels(estimate_levels)?;
    let levels = options.quantile_levels.unwrap_or(estimate_levels);
    validate_levels(levels)?;
    if truth.is_empty()
        || truth.len() != estimates.len()
        || estimates
            .iter()
            .any(|row| row.len() != estimate_levels.len())
    {
        return Err(MetricError::new(
            "estimate rows must match the truth and quantile levels",
        ));
    }
    if truth
        .iter()
        .chain(estimates.iter().flatten())
        .any(|value| value.is_infinite())
    {
        return Err(MetricError::new(
            "truth and quantile estimates must be finite or missing",
        ));
    }
    if let Some(weights) = options.case_weights {
        validate_weights(weights, truth.len(), true)?;
    }
    let columns: Vec<_> = levels
        .iter()
        .map(|&level| find_level(estimate_levels, level).ok())
        .collect();
    if columns.contains(&None) {
        match options.missing {
            MissingQuantiles::Drop => {
                return Err(MetricError::new(
                    "drop requires every requested quantile level to be present in the estimates",
                ))
            }
            MissingQuantiles::Propagate => return Ok(f64::NAN),
            MissingQuantiles::Impute => {}
        }
    }
    if options.missing == MissingQuantiles::Impute && estimate_levels.len() < 2 {
        return Err(MetricError::new(
            "imputation requires at least two estimate quantile levels",
        ));
    }
    let mut scores = Vec::with_capacity(truth.len());
    for (index, (&actual, row)) in truth.iter().zip(estimates).enumerate() {
        let weight = options.case_weights.map_or(1.0, |weights| weights[index]);
        if actual.is_nan() || weight.is_nan() {
            if options.na_rm {
                continue;
            }
            return Ok(f64::NAN);
        }
        let values = if options.missing == MissingQuantiles::Impute
            && columns
                .iter()
                .any(|column| column.is_none_or(|index| row[index].is_nan()))
        {
            impute_quantiles(estimate_levels, row, levels)
        } else {
            columns
                .iter()
                .map(|index| row[index.expect("requested columns are available")])
                .collect()
        };
        let losses = values.into_iter().zip(levels).map(|(estimate, &level)| {
            if estimate.is_nan() || (estimate.is_infinite() && (level == 0.0 || level == 1.0)) {
                return f64::NAN;
            }
            if actual >= estimate {
                level * (actual - estimate)
            } else {
                (1.0 - level) * (estimate - actual)
            }
        });
        let mut valid = Vec::with_capacity(levels.len());
        for loss in losses {
            if !loss.is_nan() || options.missing != MissingQuantiles::Drop {
                valid.push(loss);
            }
        }
        let count = valid.len() as f64;
        let score = if valid.is_empty() {
            f64::NAN
        } else {
            2.0 * valid.iter().map(|loss| loss / count).sum::<f64>()
        };
        if score.is_nan() {
            if options.na_rm {
                continue;
            }
            return Ok(f64::NAN);
        }
        if weight > 0.0 {
            scores.push((score, weight));
        }
    }
    let max_weight = scores.iter().map(|&(_, weight)| weight).fold(0.0, f64::max);
    if max_weight == 0.0 {
        return Ok(f64::NAN);
    }
    let total = scores
        .iter()
        .map(|&(_, weight)| weight / max_weight)
        .sum::<f64>();
    Ok(scores
        .iter()
        .map(|&(score, weight)| score * ((weight / max_weight) / total))
        .sum())
}

fn validate_weights(weights: &[f64], size: usize, allow_missing: bool) -> Result<()> {
    if weights.len() != size
        || weights.iter().any(|&weight| {
            !(weight.is_finite() && weight >= 0.0 || allow_missing && weight.is_nan())
        })
    {
        return Err(MetricError::new(
            "weights must match the input length and be nonnegative",
        ));
    }
    Ok(())
}

fn validate_levels(levels: &[f64]) -> Result<()> {
    if levels.is_empty()
        || levels.iter().any(|level| !(0.0..=1.0).contains(level))
        || levels.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(MetricError::new(
            "quantile levels must be unique, increasing, and in [0, 1]",
        ));
    }
    Ok(())
}

fn find_level(levels: &[f64], level: f64) -> std::result::Result<usize, usize> {
    levels.binary_search_by(|value| {
        value
            .partial_cmp(&level)
            .expect("quantile levels are finite")
    })
}

fn impute_quantiles(levels: &[f64], values: &[f64], requested: &[f64]) -> Vec<f64> {
    let (x, y): (Vec<_>, Vec<_>) = levels
        .iter()
        .copied()
        .zip(values.iter().copied())
        .filter(|&(_, value)| !value.is_nan())
        .unzip();
    match y.len() {
        0 => return vec![f64::NAN; requested.len()],
        1 => return vec![y[0]; requested.len()],
        _ => {}
    }
    let derivatives = hyman_derivatives(&x, &y);
    let last = x.len() - 1;
    let mut result: Vec<_> = requested
        .iter()
        .map(|&point| match find_level(&x, point) {
            Ok(i) => y[i],
            Err(i) if i > 0 && i <= last => {
                interpolate(&x, &y, derivatives.as_deref(), i - 1, point)
            }
            Err(_) => f64::NAN,
        })
        .collect();
    if requested[0] < x[0] || requested[requested.len() - 1] > x[last] {
        let mut knots: Vec<_> = x
            .iter()
            .copied()
            .zip(y.iter().copied())
            .chain(
                requested
                    .iter()
                    .copied()
                    .zip(result.iter().copied())
                    .filter(|&(_, y)| !y.is_nan()),
            )
            .collect();
        knots.sort_by(|(a, _), (b, _)| a.total_cmp(b));
        knots.dedup_by(|(a, _), (b, _)| a == b);
        let right = knots.len() - 1;
        for (&point, value) in requested.iter().zip(&mut result) {
            if point < x[0] {
                *value = extrapolate(knots[0], knots[1], point);
            } else if point > x[last] {
                *value = extrapolate(knots[right - 1], knots[right], point);
            }
        }
    }
    result
}

fn interpolate(x: &[f64], y: &[f64], derivatives: Option<&[f64]>, left: usize, point: f64) -> f64 {
    let right = left + 1;
    let width = x[right] - x[left];
    let t = (point - x[left]) / width;
    let Some(slopes) = derivatives else {
        return (1.0 - t) * y[left] + t * y[right];
    };
    let u = 1.0 - t;
    (1.0 + 2.0 * t) * u.powi(2) * y[left]
        + (3.0 - 2.0 * t) * t.powi(2) * y[right]
        + width * t * u * (u * slopes[left] - t * slopes[right])
}

fn extrapolate((x0, y0): (f64, f64), (x1, y1): (f64, f64), point: f64) -> f64 {
    let logit = |p: f64| p.ln() - (1.0 - p).ln();
    let slope = (y1 - y0) / (logit(x1) - logit(x0));
    y0 + slope * (logit(point) - logit(x0))
}

fn hyman_derivatives(x: &[f64], y: &[f64]) -> Option<Vec<f64>> {
    let increasing = y.windows(2).all(|pair| pair[0] <= pair[1]);
    if !increasing && !y.windows(2).all(|pair| pair[0] >= pair[1]) {
        // hardhat falls back to linear interpolation for nonmonotonic values.
        return None;
    }
    let widths: Vec<_> = x.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let secants: Vec<_> = y
        .windows(2)
        .zip(&widths)
        .map(|(pair, &width)| (pair[1] - pair[0]) / width)
        .collect();
    let last = y.len() - 1;
    let second = match last {
        1 => vec![0.0; 2],
        2 => vec![2.0 * (secants[1] - secants[0]) / (widths[0] + widths[1]); 3],
        _ => spline_second_derivatives(&widths, &secants),
    };
    let mut slopes: Vec<_> = (0..last)
        .map(|i| secants[i] - widths[i] * (2.0 * second[i] + second[i + 1]) / 6.0)
        .collect();
    slopes
        .push(secants[last - 1] + widths[last - 1] * (second[last - 1] + 2.0 * second[last]) / 6.0);
    if slopes.iter().any(|slope| !slope.is_finite()) {
        return None;
    }
    for (i, slope) in slopes.iter_mut().enumerate() {
        let left = secants[i.saturating_sub(1)].abs();
        let right = secants[i.min(last - 1)].abs();
        let limit = 3.0 * left.min(right);
        *slope = if increasing {
            slope.clamp(0.0, limit)
        } else {
            slope.clamp(-limit, 0.0)
        };
    }
    Some(slopes)
}

// Fit the third derivative at each endpoint to the cubic through its four closest knots.
// Eliminating the two endpoint values leaves a tridiagonal system for the interior.
fn spline_second_derivatives(widths: &[f64], secants: &[f64]) -> Vec<f64> {
    let last = widths.len();
    let interior = last - 1;
    let end_third_derivative = |i: usize| {
        let a = widths[i];
        let b = widths[i + 1];
        let c = widths[i + 2];
        let left = (secants[i + 1] - secants[i]) / (a + b);
        let right = (secants[i + 2] - secants[i + 1]) / (b + c);
        6.0 * (right - left) / (a + b + c)
    };
    let lead = widths[0] * end_third_derivative(0);
    let tail = widths[last - 1] * end_third_derivative(last - 3);
    let mut upper = Vec::with_capacity(interior);
    let mut rhs = Vec::with_capacity(interior);
    for i in 1..last {
        let a = widths[i - 1];
        let b = widths[i];
        let difference = 6.0 * (secants[i] - secants[i - 1]);
        let (lower, diagonal, next, target) = if i == 1 {
            (0.0, 3.0 * a + 2.0 * b, b, difference + a * lead)
        } else if i == interior {
            (a, 2.0 * a + 3.0 * b, 0.0, difference - b * tail)
        } else {
            (a, 2.0 * (a + b), b, difference)
        };
        let diagonal = diagonal - lower * upper.last().copied().unwrap_or(0.0);
        rhs.push((target - lower * rhs.last().copied().unwrap_or(0.0)) / diagonal);
        upper.push(next / diagonal);
    }
    let mut second = vec![0.0; last + 1];
    for i in (1..last).rev() {
        second[i] = rhs[i - 1] - upper[i - 1] * second[i + 1];
    }
    second[0] = second[1] - lead;
    second[last] = second[last - 1] + tail;
    second
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(value: f64, expected: f64) {
        assert!((value - expected).abs() < 1e-12, "{value} != {expected}");
    }

    #[test]
    fn mase_scales_after_output_reduction() {
        let truth = [0.5, 1.0, -1.0, 1.0, 7.0, -6.0];
        let predictions = [0.0, 2.0, -1.0, 2.0, 8.0, -5.0];
        let evaluate = |multioutput| {
            mase(
                &truth,
                &predictions,
                &truth,
                2,
                MaseOptions {
                    multioutput,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let RegressionValue::Scalar(uniform) = evaluate(MaseMultioutput::UniformAverage) else {
            panic!("expected scalar");
        };
        close(uniform, 0.18181818181818182);
        let RegressionValue::PerOutput(raw) = evaluate(MaseMultioutput::RawValues) else {
            panic!("expected scores by column");
        };
        close(raw[0], 2.0 / 19.0);
        close(raw[1], 2.0 / 7.0);
        let RegressionValue::Scalar(weighted) = evaluate(MaseMultioutput::Weighted(&[0.3, 0.7]))
        else {
            panic!("expected scalar");
        };
        close(weighted, 0.21935483870967742);
    }

    #[test]
    fn mase_honors_seasonal_lag_weights_and_epsilon() {
        let RegressionValue::Scalar(upstream) = mase(
            &[3.0, -0.5, 2.0, 7.0, 2.0],
            &[2.5, 0.0, 2.0, 8.0, 1.25],
            &[5.0, 0.5, 4.0, 6.0, 3.0, 5.0, 2.0],
            1,
            Default::default(),
        )
        .unwrap() else {
            panic!("expected scalar");
        };
        close(upstream, 0.18333333333333335);
        let options = MaseOptions {
            periodicity: 2,
            sample_weights: Some(&[2.0, 0.0]),
            ..Default::default()
        };
        assert_eq!(
            mase(&[1.0, 4.0], &[3.0, 8.0], &[0.0, 1.0, 2.0, 3.0], 1, options).unwrap(),
            RegressionValue::Scalar(1.0)
        );
        assert_eq!(
            mase(&[1.0], &[2.0], &[0.0, 0.0], 1, Default::default()).unwrap(),
            RegressionValue::Scalar(1.0 / f64::EPSILON)
        );
        assert!(mase(
            &[1.0],
            &[2.0],
            &[0.0, 0.0],
            1,
            MaseOptions {
                periodicity: 2,
                ..Default::default()
            }
        )
        .is_err());
    }

    #[test]
    fn interval_score_matches_yardstick_known_results() {
        let levels = [0.2, 0.4, 0.6, 0.8];
        let estimates = [vec![1.0, 2.0, 3.0, 4.0], vec![8.0, 9.0, 10.0, 11.0]];
        close(
            weighted_interval_score(&[3.3, 7.1], &estimates, &levels, Default::default()).unwrap(),
            1.275,
        );
        let estimates = [vec![1.0, 2.0, 4.0, 9.0], vec![8.0, 9.0, 10.0, 11.0]];
        close(
            weighted_interval_score(
                &[3.3, 7.1],
                &estimates,
                &levels,
                IntervalScoreOptions {
                    quantile_levels: Some(&[0.1, 0.25, 0.5, 0.75, 0.9]),
                    case_weights: Some(&[2.0, 1.0]),
                    ..Default::default()
                },
            )
            .unwrap(),
            1.3177053405832384,
        );
        close(
            weighted_interval_score(
                &[5.0],
                &[vec![1.0, 3.0, 3.5, 10.0, 11.0]],
                &[0.1, 0.21, 0.45, 0.7, 0.82],
                IntervalScoreOptions {
                    quantile_levels: Some(&[0.05, 0.16, 0.3, 0.6, 0.78, 0.9]),
                    ..Default::default()
                },
            )
            .unwrap(),
            1.3334127015557162,
        );
    }

    #[test]
    fn interval_score_distinguishes_drop_impute_and_propagate() {
        let levels = [0.2, 0.4, 0.6, 0.8];
        let truth = [2.5, 2.5];
        let estimates = [vec![1.0, 2.0, 3.0, 4.0], vec![1.0, 2.0, f64::NAN, 4.0]];
        let score = |options| weighted_interval_score(&truth, &estimates, &levels, options);
        close(score(IntervalScoreOptions::default()).unwrap(), 0.5);
        close(
            score(IntervalScoreOptions {
                quantile_levels: Some(&[0.4, 0.6]),
                missing: MissingQuantiles::Drop,
                ..Default::default()
            })
            .unwrap(),
            0.4,
        );
        assert!(score(IntervalScoreOptions {
            missing: MissingQuantiles::Propagate,
            ..Default::default()
        })
        .unwrap()
        .is_nan());
        close(
            score(IntervalScoreOptions {
                missing: MissingQuantiles::Propagate,
                na_rm: true,
                ..Default::default()
            })
            .unwrap(),
            0.5,
        );
        assert!(score(IntervalScoreOptions {
            quantile_levels: Some(&[0.25, 0.5, 0.75]),
            missing: MissingQuantiles::Drop,
            ..Default::default()
        })
        .is_err());
    }
}
