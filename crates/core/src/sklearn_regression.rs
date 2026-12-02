//! Dense float64 regression conventions from scikit-learn.

use crate::regression::{
    self, Multioutput, Quantiles, Reduction, RegressionMetric, RegressionOptions, RegressionValue,
};
use crate::regression_extra::averaged_weighted_quantile;
use crate::{MetricError, Result};

#[derive(Clone, Copy)]
pub enum Metric {
    Absolute,
    Maximum,
    Squared { root: bool },
    Percentage,
    SquaredLog { root: bool },
    Median,
    Pinball { alpha: f64 },
    RSquared { force_finite: bool },
    ExplainedVariance { force_finite: bool },
    Tweedie { power: f64 },
}

#[derive(Clone, Copy)]
pub enum Outputs<'a> {
    Raw,
    Uniform,
    Variance,
    Weighted(&'a [f64]),
}

struct Samples<'a> {
    weights: Option<&'a [f64]>,
    total: f64,
}

impl Samples<'_> {
    fn weight(&self, index: usize) -> f64 {
        self.weights.map_or(1.0, |weights| weights[index])
    }

    fn sum(&self, values: impl Iterator<Item = f64>) -> f64 {
        values
            .enumerate()
            .map(|(index, value)| value * self.weight(index))
            .sum()
    }

    fn average(&self, values: impl Iterator<Item = f64>) -> f64 {
        self.sum(values) / self.total
    }

    fn reusable(&self) -> bool {
        self.total.is_finite()
            && self.total > 0.0
            && self
                .weights
                .is_none_or(|weights| weights.iter().all(|&weight| weight >= 0.0))
    }
}

pub fn evaluate(
    metric: Metric,
    truth: &[f64],
    prediction: &[f64],
    columns: usize,
    sample_weight: Option<&[f64]>,
    multioutput: Outputs<'_>,
) -> Result<RegressionValue> {
    if columns == 0
        || truth.is_empty()
        || truth.len() != prediction.len()
        || !truth.len().is_multiple_of(columns)
        || truth.iter().chain(prediction).any(|v| !v.is_finite())
    {
        return Err(MetricError::new(
            "targets and predictions must have the same nonempty finite shape",
        ));
    }
    let rows = truth.len() / columns;
    if matches!(metric, Metric::Maximum) {
        if columns != 1 {
            return Err(MetricError::new(
                "maximum absolute error accepts one output",
            ));
        }
        let value = truth
            .iter()
            .zip(prediction)
            .map(|(y, p)| (y - p).abs())
            .fold(0.0, f64::max);
        return Ok(RegressionValue::Scalar(value));
    }
    if sample_weight.is_some_and(|weights| {
        weights.len() != rows
            || weights.iter().any(|w| !w.is_finite())
            || weights.iter().all(|&w| w == 0.0)
    }) {
        return Err(MetricError::new(
            "sample_weight must be finite, align with rows, and contain a nonzero value",
        ));
    }
    let samples = Samples {
        weights: sample_weight,
        total: sample_weight.map_or(rows as f64, |w| w.iter().sum()),
    };
    if let Outputs::Weighted(weights) = multioutput {
        if columns == 1 || weights.len() != columns || weights.iter().any(|w| !w.is_finite()) {
            return Err(MetricError::new(
                "multioutput weights require at least two outputs and one finite weight per output",
            ));
        }
    }
    if let Metric::RSquared { force_finite } | Metric::ExplainedVariance { force_finite } = metric {
        let explained = matches!(metric, Metric::ExplainedVariance { .. });
        if !explained && rows < 2 {
            return Ok(RegressionValue::Scalar(f64::NAN));
        }
        require_nonzero(samples.total)?;
        let (scores, baselines) = variance_scores(
            truth,
            prediction,
            columns,
            &samples,
            force_finite,
            explained,
        );
        return reduce(multioutput, scores, Some(&baselines));
    }
    if matches!(multioutput, Outputs::Variance) {
        return Err(MetricError::new(
            "variance_weighted is available for R-squared and explained variance",
        ));
    }
    if let Metric::Tweedie { power } = metric {
        if columns != 1 {
            return Err(MetricError::new("mean Tweedie deviance accepts one output"));
        }
        require_nonzero(samples.total)?;
        let tweedie = RegressionMetric::Tweedie {
            power,
            epsilon: 0.0,
            safe_log: false,
        };
        let value = if samples.reusable() {
            regression::evaluate(
                tweedie,
                truth,
                prediction,
                1,
                RegressionOptions {
                    sample_weights: sample_weight,
                    ..RegressionOptions::default()
                },
            )?
        } else {
            let pointwise = regression::evaluate(
                tweedie,
                truth,
                prediction,
                1,
                RegressionOptions {
                    reduction: Reduction::None,
                    ..RegressionOptions::default()
                },
            )?;
            let RegressionValue::Elementwise(losses) = pointwise else {
                unreachable!()
            };
            RegressionValue::Scalar(samples.average(losses.into_iter()))
        };
        return Ok(value);
    }
    if matches!(metric, Metric::SquaredLog { .. })
        && truth.iter().chain(prediction).any(|&value| value <= -1.0)
    {
        return Err(MetricError::new(
            "squared logarithmic error requires every observation to be greater than -1",
        ));
    }
    if let Metric::Pinball { alpha } = metric {
        if !(0.0..=1.0).contains(&alpha) {
            return Err(MetricError::new("pinball alpha must be in [0, 1]"));
        }
    }
    if !matches!(metric, Metric::Median) {
        require_nonzero(samples.total)?;
    }
    let scores = loss_scores(metric, truth, prediction, columns, &samples);
    reduce(multioutput, scores, None)
}

fn require_nonzero(total: f64) -> Result<()> {
    if total == 0.0 {
        return Err(MetricError::new(
            "weights sum to zero and cannot be normalized",
        ));
    }
    Ok(())
}

fn reduce(
    mode: Outputs<'_>,
    scores: Vec<f64>,
    baselines: Option<&[f64]>,
) -> Result<RegressionValue> {
    let weights = match mode {
        Outputs::Raw => return Ok(RegressionValue::PerOutput(scores)),
        Outputs::Uniform => None,
        Outputs::Variance => {
            baselines.filter(|weights| weights.iter().any(|&weight| weight != 0.0))
        }
        Outputs::Weighted(weights) => Some(weights),
    };
    let total = weights.map_or(scores.len() as f64, |weights| weights.iter().sum());
    require_nonzero(total)?;
    Ok(RegressionValue::Scalar(
        Samples { weights, total }.average(scores.into_iter()),
    ))
}

fn loss_scores(
    metric: Metric,
    truth: &[f64],
    prediction: &[f64],
    columns: usize,
    samples: &Samples<'_>,
) -> Vec<f64> {
    let shared = match metric {
        Metric::Absolute => Some(RegressionMetric::Mae),
        Metric::Squared { .. } => Some(RegressionMetric::Mse { squared: true }),
        Metric::SquaredLog { .. } => Some(RegressionMetric::Msle {
            squared: true,
            epsilon: 0.0,
        }),
        Metric::Pinball { alpha } if alpha > 0.0 && alpha < 1.0 => {
            Some(RegressionMetric::Pinball {
                quantiles: Quantiles::Scalar(alpha),
            })
        }
        _ => None,
    };
    let root = matches!(
        metric,
        Metric::Squared { root: true } | Metric::SquaredLog { root: true }
    );
    let result = shared.filter(|_| samples.reusable()).and_then(|shared| {
        regression::evaluate(
            shared,
            truth,
            prediction,
            columns,
            RegressionOptions {
                sample_weights: samples.weights,
                multioutput: Multioutput::RawValues,
                ..RegressionOptions::default()
            },
        )
        .ok()
    });
    let mut values = if let Some(RegressionValue::PerOutput(values)) = result {
        values
    } else {
        (0..columns)
            .map(|column| {
                let observations = truth.iter().zip(prediction).skip(column).step_by(columns);
                if matches!(metric, Metric::Median) {
                    let mut residuals = observations
                        .enumerate()
                        .map(|(row, (&y, &p))| ((y - p).abs(), samples.weight(row)))
                        .collect::<Vec<_>>();
                    if samples.reusable() {
                        return averaged_weighted_quantile(&mut residuals, 0.5);
                    }
                    return signed_weighted_median(&mut residuals);
                }
                let values = observations.map(|(&y, &p)| match metric {
                    Metric::Absolute => (y - p).abs(),
                    Metric::Squared { .. } => (y - p).powi(2),
                    Metric::Percentage => (y - p).abs() / y.abs().max(f64::EPSILON),
                    Metric::SquaredLog { .. } => (y.ln_1p() - p.ln_1p()).powi(2),
                    Metric::Pinball { alpha } => {
                        let difference = y - p;
                        let sign = f64::from(u8::from(difference >= 0.0));
                        alpha * sign * difference - (1.0 - alpha) * (1.0 - sign) * difference
                    }
                    _ => unreachable!(),
                });
                samples.average(values)
            })
            .collect()
    };
    if root {
        values.iter_mut().for_each(|value| *value = value.sqrt());
    }
    values
}

fn signed_weighted_median(values: &mut [(f64, f64)]) -> f64 {
    values.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut sum = 0.0;
    let cumulative = values
        .iter()
        .map(|&(_, weight)| {
            sum += weight;
            sum
        })
        .collect::<Vec<_>>();
    let percentile = if sum == 0.0 {
        f64::from_bits(1)
    } else {
        sum / 2.0
    };
    let last = values.len() - 1;
    let at = cumulative_bound(&cumulative, percentile, false).min(last);
    if cumulative[at] - percentile > f64::EPSILON {
        return values[at].0;
    }
    let mut next = (at + 1).min(last);
    if values[next].1 == 0.0 {
        let candidate = cumulative_bound(&cumulative, cumulative[at], true);
        next = if candidate > last { at } else { candidate };
    }
    (values[at].0 + values[next].0) / 2.0
}

fn cumulative_bound(values: &[f64], target: f64, right: bool) -> usize {
    // Follow NumPy's binary search, including its behavior on signed weight CDFs.
    let (mut start, mut end) = (0, values.len());
    while start < end {
        let middle = start + (end - start) / 2;
        if values[middle] < target || (right && values[middle] == target) {
            start = middle + 1;
        } else {
            end = middle;
        }
    }
    start
}

fn variance_scores(
    truth: &[f64],
    prediction: &[f64],
    columns: usize,
    samples: &Samples<'_>,
    force_finite: bool,
    explained: bool,
) -> (Vec<f64>, Vec<f64>) {
    (0..columns)
        .map(|column| {
            let target = truth.iter().skip(column).step_by(columns).copied();
            let pred = prediction.iter().skip(column).step_by(columns).copied();
            let residuals = target.clone().zip(pred).map(|(y, p)| y - p);
            let center_y = samples.average(target.clone());
            let center_error = if explained {
                samples.average(residuals.clone())
            } else {
                0.0
            };
            let denom = samples.sum(target.map(|y| (y - center_y).powi(2)));
            let numer = samples.sum(residuals.map(|error| (error - center_error).powi(2)));
            let (numer, denom) = if explained {
                (numer / samples.total, denom / samples.total)
            } else {
                (numer, denom)
            };
            let score = if force_finite && numer == 0.0 {
                1.0
            } else if force_finite && denom == 0.0 {
                0.0
            } else {
                1.0 - numer / denom
            };
            (score, denom)
        })
        .unzip()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(value: f64, expected: f64) {
        assert!(
            (value - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "{value} != {expected}"
        );
    }

    fn scalar(score: RegressionValue) -> f64 {
        let RegressionValue::Scalar(value) = score else {
            panic!("expected scalar score")
        };
        value
    }

    fn raw(score: RegressionValue) -> Vec<f64> {
        let RegressionValue::PerOutput(value) = score else {
            panic!("expected scores by output")
        };
        value
    }

    #[test]
    fn sklearn_weighted_output_losses() {
        let truth = [0., 4., 1., -0.5, 3., 2., 5., 8.];
        let pred = [1., 2., 2., -0.25, 7., 0., 9., 7.];
        let weights = [0., 2., 1., 4.];
        let results = [
            (
                Metric::Absolute,
                [3.142857142857143, 0.9285714285714286],
                1.4821428571428572,
            ),
            (
                Metric::Squared { root: false },
                [11.714285714285714, 1.1607142857142858],
                3.799107142857143,
            ),
            (
                Metric::Squared { root: true },
                [3.4226138716316967, 1.0773645092141684],
                1.6636768498185504,
            ),
            (
                Metric::Percentage,
                [0.9333333333333333, 0.35714285714285715],
                0.5011904761904762,
            ),
            (
                Metric::SquaredLog { root: false },
                [0.2647183133268839, 0.22732060607894924],
                0.2366700328909329,
            ),
            (
                Metric::SquaredLog { root: true },
                [0.5145078360208752, 0.47678150769398475],
                0.4862130897757074,
            ),
            (Metric::Median, [4.0, 1.0], 1.75),
        ];
        for (metric, expected, adjusted) in results {
            for (got, expected) in
                raw(evaluate(metric, &truth, &pred, 2, Some(&weights), Outputs::Raw).unwrap())
                    .into_iter()
                    .zip(expected)
            {
                close(got, expected);
            }
            close(
                scalar(
                    evaluate(
                        metric,
                        &truth,
                        &pred,
                        2,
                        Some(&weights),
                        Outputs::Weighted(&[1., 3.]),
                    )
                    .unwrap(),
                ),
                adjusted,
            );
        }
        close(
            scalar(
                evaluate(
                    Metric::Absolute,
                    &truth,
                    &pred,
                    2,
                    Some(&[2., -1., 3., 1.]),
                    Outputs::Weighted(&[-1., 2.]),
                )
                .unwrap(),
            ),
            0.9,
        );
        let root = raw(evaluate(
            Metric::Squared { root: true },
            &[0.; 4],
            &[0., 1., 2., 0.],
            2,
            Some(&[2., -1.]),
            Outputs::Raw,
        )
        .unwrap());
        assert!(root[0].is_nan());
        close(root[1], std::f64::consts::SQRT_2);
        close(
            scalar(
                evaluate(
                    Metric::Percentage,
                    &[0., -2., 3.],
                    &[1., -1., 2.],
                    1,
                    None,
                    Outputs::Uniform,
                )
                .unwrap(),
            ),
            1501199875790165.2,
        );
        assert!(evaluate(
            Metric::SquaredLog { root: false },
            &[-1.],
            &[0.],
            1,
            None,
            Outputs::Uniform
        )
        .is_err());
        close(
            scalar(
                evaluate(
                    Metric::SquaredLog { root: false },
                    &[-0.9999999999999999],
                    &[-0.5],
                    1,
                    None,
                    Outputs::Uniform,
                )
                .unwrap(),
            ),
            1299.1449496348164,
        );
        let median = |weights| {
            evaluate(
                Metric::Median,
                &[0.; 4],
                &[1., 2., 3., 4.],
                1,
                Some(weights),
                Outputs::Uniform,
            )
        };
        assert_eq!(scalar(median(&[1., 0., 1., 0.]).unwrap()), 2.0);
        assert_eq!(scalar(median(&[2., -1., 3., 1.]).unwrap()), 3.0);
        assert!(median(&[0.; 4]).is_err());
    }

    #[test]
    fn sklearn_pinball_endpoints_and_single_output_maximum() {
        let truth = [0., 4., 1., -0.5, 3., 2., 5., 8.];
        let pred = [1., 2., 2., -0.25, 7., 0., 9., 7.];
        let weights = [0., 2., 1., 4.];
        let cases = [
            (0.0, [22. / 7., 1. / 14.]),
            (0.35, [2.042857142857143, 0.3464285714285714]),
            (1.0, [0., 6. / 7.]),
        ];
        for (alpha, expected) in cases {
            let scores = raw(evaluate(
                Metric::Pinball { alpha },
                &truth,
                &pred,
                2,
                Some(&weights),
                Outputs::Raw,
            )
            .unwrap());
            for (value, expected) in scores.into_iter().zip(expected) {
                close(value, expected);
            }
        }
        close(
            scalar(
                evaluate(
                    Metric::Pinball { alpha: 0.35 },
                    &truth,
                    &pred,
                    2,
                    Some(&[2., -1., 3., 1.]),
                    Outputs::Weighted(&[-1., 2.]),
                )
                .unwrap(),
            ),
            -0.735,
        );
        assert_eq!(
            scalar(
                evaluate(
                    Metric::Maximum,
                    &[1., 2., 9.],
                    &[2., 3., 5.],
                    1,
                    None,
                    Outputs::Uniform
                )
                .unwrap()
            ),
            4.0
        );
        assert!(evaluate(Metric::Maximum, &truth, &pred, 2, None, Outputs::Uniform).is_err());
    }

    #[test]
    fn sklearn_force_finite_and_tweedie_domains() {
        let truth = [4., 0., 1., 4., 1., 1., 4., 2., 1.];
        let pred = [4., 0.5, 2., 4., 1., 2., 4., 3., 2.];
        let weights = [1., 2., 3.];
        let r2 = Metric::RSquared { force_finite: true };
        let ev = Metric::ExplainedVariance { force_finite: true };
        let evaluate_metric =
            |metric, mode| evaluate(metric, &truth, &pred, 3, Some(&weights), mode).unwrap();
        let score = raw(evaluate_metric(r2, Outputs::Raw));
        assert_eq!(score[0], 1.0);
        close(score[1], 0.025);
        assert_eq!(score[2], 0.0);
        let score = raw(evaluate_metric(
            Metric::RSquared {
                force_finite: false,
            },
            Outputs::Raw,
        ));
        assert!(score[0].is_nan());
        assert_eq!(score[2], f64::NEG_INFINITY);
        let score = raw(evaluate_metric(ev, Outputs::Raw));
        assert_eq!(score[0], 1.0);
        close(score[1], 0.6375);
        assert_eq!(score[2], 1.0);
        assert!(scalar(evaluate_metric(
            Metric::ExplainedVariance {
                force_finite: false
            },
            Outputs::Variance
        ))
        .is_nan());
        close(
            scalar(
                evaluate(
                    r2,
                    &[4., 1., 4., 1.],
                    &[4., 2., 4., 0.],
                    2,
                    None,
                    Outputs::Variance,
                )
                .unwrap(),
            ),
            0.5,
        );
        assert!(
            scalar(evaluate(r2, &[1., 2.], &[2., 3.], 2, None, Outputs::Raw).unwrap()).is_nan()
        );
        assert_eq!(
            raw(evaluate(ev, &[1., 2.], &[2., 3.], 2, None, Outputs::Raw).unwrap()),
            [1.0, 1.0]
        );
        for (metric, expected) in [(r2, -12.621794871794872), (ev, -7.458333333333333)] {
            let result = evaluate(
                metric,
                &[1., 3., 4., 1., 5., 0.],
                &[2., 1., 3., 3., 5., 4.],
                2,
                Some(&[1., -2., 3.]),
                Outputs::Weighted(&[-2., 4.]),
            )
            .unwrap();
            close(scalar(result), expected);
        }
        for (power, expected) in [
            (-1., 6.5),
            (0., 2.5),
            (1., 1.231968578095562),
            (1.5, 1.2297136691744888),
            (2., 0.354940669289942),
            (3., 0.14351851851851852),
        ] {
            let truth = [
                if power < 0.0 {
                    -1.
                } else if power < 2.0 {
                    0.
                } else {
                    1.
                },
                2.,
                4.,
            ];
            close(
                scalar(
                    evaluate(
                        Metric::Tweedie { power },
                        &truth,
                        &[1., 3., 2.],
                        1,
                        Some(&weights),
                        Outputs::Uniform,
                    )
                    .unwrap(),
                ),
                expected,
            );
        }
        close(
            scalar(
                evaluate(
                    Metric::Tweedie { power: 1.5 },
                    &[1., 2., 4.],
                    &[1., 3., 2.],
                    1,
                    Some(&[-1., 2., 3.]),
                    Outputs::Uniform,
                )
                .unwrap(),
            ),
            0.844570503761733,
        );
    }
}
