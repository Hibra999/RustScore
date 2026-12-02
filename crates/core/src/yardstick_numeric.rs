//! Numeric regression metrics with yardstick 1.5.0 definitions.

use crate::{MetricError, Result};

#[derive(Clone, Copy)]
pub enum NumericMetric {
    Mpe,
    PseudoHuber { delta: f64 },
    PoissonLogLoss,
    Ccc { bias: bool },
    Iic,
    Rsq,
    Gini,
}

struct Observations<'a> {
    truth: &'a [f64],
    prediction: &'a [f64],
    weights: Option<&'a [f64]>,
    total: f64,
}

impl Observations<'_> {
    fn weight(&self, index: usize) -> f64 {
        self.weights.map_or(1.0, |weights| weights[index]) / self.total
    }

    fn rows(&self) -> impl Iterator<Item = (f64, f64, f64)> + '_ {
        self.truth
            .iter()
            .zip(self.prediction)
            .enumerate()
            .map(|(index, (&truth, &prediction))| (truth, prediction, self.weight(index)))
            .filter(|&(_, _, weight)| weight > 0.0)
    }

    fn scale(&self, truth: bool) -> f64 {
        let scale = self
            .rows()
            .map(|(actual, predicted, _)| if truth { actual } else { predicted })
            .map(f64::abs)
            .fold(0.0, f64::max);
        if scale > 0.0 {
            scale
        } else {
            1.0
        }
    }
}

pub fn evaluate(
    metric: NumericMetric,
    truth: &[f64],
    prediction: &[f64],
    weights: Option<&[f64]>,
) -> Result<f64> {
    if truth.len() != prediction.len()
        || truth.is_empty()
        || truth
            .iter()
            .chain(prediction)
            .any(|value| !value.is_finite())
    {
        return Err(MetricError::new(
            "expected paired, nonempty finite observations",
        ));
    }
    if let NumericMetric::PseudoHuber { delta } = metric {
        if !delta.is_finite() || delta < 0.0 {
            return Err(MetricError::new("delta must be finite and nonnegative"));
        }
    }
    let total = if let Some(weights) = weights {
        let total = weights.iter().sum::<f64>();
        if weights.len() != truth.len()
            || weights.iter().any(|&value| value < 0.0)
            || !total.is_finite()
        {
            return Err(MetricError::new(
                "sample weights must be nonnegative, match the observations, and have a finite sum",
            ));
        }
        total
    } else {
        truth.len() as f64
    };
    if total == 0.0 {
        return match metric {
            NumericMetric::Ccc { .. } => {
                Err(MetricError::new("CCC requires a positive sum of weights"))
            }
            _ => Ok(f64::NAN),
        };
    }
    let data = Observations {
        truth,
        prediction,
        weights,
        total,
    };
    let score = match metric {
        NumericMetric::Mpe => 100.0 * data.rows().map(|(y, p, w)| w * ((y - p) / y)).sum::<f64>(),
        NumericMetric::PseudoHuber { delta } => {
            if delta == 0.0 {
                return Ok(f64::NAN);
            }
            data.rows()
                .map(|(y, p, w)| w * pseudo_huber((y - p).abs(), delta))
                .sum()
        }
        NumericMetric::PoissonLogLoss => data.rows().map(|(y, p, w)| w * poisson(y, p)).sum(),
        NumericMetric::Ccc { bias } => concordance(&data, bias),
        NumericMetric::Iic => {
            let (mut negative_weight, mut nonnegative_weight) = (0.0, 0.0);
            let (mut negative_error, mut nonnegative_error) = (0.0, 0.0);
            for (y, p, w) in data.rows() {
                let residual = y - p;
                if residual < 0.0 {
                    negative_weight += w;
                    negative_error -= w * residual;
                } else {
                    nonnegative_weight += w;
                    nonnegative_error += w * residual;
                }
            }
            if negative_weight == 0.0 || nonnegative_weight == 0.0 {
                return Ok(f64::NAN);
            }
            let negative_mae = negative_error / negative_weight;
            let nonnegative_mae = nonnegative_error / nonnegative_weight;
            Moments::from_data(&data).pearson()
                * (negative_mae.min(nonnegative_mae) / negative_mae.max(nonnegative_mae))
        }
        NumericMetric::Rsq => Moments::from_data(&data).pearson().powi(2),
        NumericMetric::Gini => normalized_gini(&data),
    };
    Ok(score)
}

fn pseudo_huber(residual: f64, delta: f64) -> f64 {
    // Rationalize the square root to preserve accuracy near zero.
    if residual <= delta {
        residual * (residual / ((residual / delta).hypot(1.0) + 1.0))
    } else {
        let ratio = delta / residual;
        residual * (delta / (ratio.hypot(1.0) + ratio))
    }
}

fn poisson(truth: f64, prediction: f64) -> f64 {
    let count = truth.trunc();
    if count <= i32::MIN as f64 || count > i32::MAX as f64 {
        return f64::NAN;
    }
    if count < 0.0 {
        return f64::INFINITY;
    }
    let rate = prediction.max(1e-15);
    let log_factorial = if count < 256.0 {
        (2..=count as u32).map(|value| (value as f64).ln()).sum()
    } else {
        let inverse = 1.0 / count;
        (count + 0.5) * count.ln() - count + 0.5 * std::f64::consts::TAU.ln() + inverse / 12.0
            - inverse.powi(3) / 360.0
            + inverse.powi(5) / 1260.0
    };
    log_factorial + rate - count * rate.ln()
}

struct Moments {
    truth_scale: f64,
    prediction_scale: f64,
    truth_mean: f64,
    prediction_mean: f64,
    truth_variance: f64,
    prediction_variance: f64,
    covariance: f64,
    weight_correction: f64,
}

impl Moments {
    fn from_data(data: &Observations<'_>) -> Self {
        let truth_scale = data.scale(true);
        let prediction_scale = data.scale(false);
        let (truth_anchor, prediction_anchor, _) = data.rows().next().unwrap();
        let truth_anchor = truth_anchor / truth_scale;
        let prediction_anchor = prediction_anchor / prediction_scale;
        let centered_rows = || {
            data.rows().map(|(y, p, w)| {
                (
                    y / truth_scale - truth_anchor,
                    p / prediction_scale - prediction_anchor,
                    w,
                )
            })
        };
        let (mut truth_mean, mut prediction_mean, mut weight_squares) = (0.0, 0.0, 0.0);
        for (y, p, w) in centered_rows() {
            truth_mean += w * y;
            prediction_mean += w * p;
            weight_squares += w * w;
        }
        let (mut truth_variance, mut prediction_variance, mut covariance) = (0.0, 0.0, 0.0);
        for (y, p, w) in centered_rows() {
            let y = y - truth_mean;
            let p = p - prediction_mean;
            truth_variance += w * y * y;
            prediction_variance += w * p * p;
            covariance += w * y * p;
        }
        Self {
            truth_scale,
            prediction_scale,
            truth_mean: truth_anchor + truth_mean,
            prediction_mean: prediction_anchor + prediction_mean,
            truth_variance,
            prediction_variance,
            covariance,
            weight_correction: 1.0 - weight_squares,
        }
    }

    fn pearson(&self) -> f64 {
        (self.covariance / (self.truth_variance.sqrt() * self.prediction_variance.sqrt()))
            .clamp(-1.0, 1.0)
    }
}

fn concordance(data: &Observations<'_>, bias: bool) -> f64 {
    let moments = Moments::from_data(data);
    if moments.weight_correction <= 0.0 {
        return f64::NAN;
    }
    let common_scale = moments.truth_scale.max(moments.prediction_scale);
    let truth_factor = moments.truth_scale / common_scale;
    let prediction_factor = moments.prediction_scale / common_scale;
    let mean_gap = moments.truth_mean * truth_factor - moments.prediction_mean * prediction_factor;
    let variance = moments.truth_variance * truth_factor.powi(2)
        + moments.prediction_variance * prediction_factor.powi(2);
    let covariance = moments.covariance * truth_factor * prediction_factor;
    let bias_factor = if bias {
        (data.total - 1.0) / data.total
    } else {
        1.0
    };
    2.0 * covariance * bias_factor
        / (variance * bias_factor + moments.weight_correction * mean_gap.powi(2))
}

fn normalized_gini(data: &Observations<'_>) -> f64 {
    if data.truth.iter().all(|&value| value == data.truth[0])
        || data.truth.iter().sum::<f64>().abs() < f64::EPSILON
    {
        return f64::NAN;
    }
    let truth_scale = data.scale(true);
    let truth_total = data
        .rows()
        .map(|(y, _, w)| w * (y / truth_scale))
        .sum::<f64>();
    if truth_total == 0.0 {
        return f64::NAN;
    }
    let mut order: Vec<usize> = (0..data.truth.len()).collect();
    let mut gini = |scores: &[f64]| {
        order.sort_unstable_by(|&left, &right| {
            scores[right]
                .partial_cmp(&scores[left])
                .unwrap()
                .then_with(|| data.truth[right].partial_cmp(&data.truth[left]).unwrap())
        });
        let (mut cumulative, mut area_twice) = (0.0, 0.0);
        for &index in &order {
            let weight = data.weight(index);
            if weight == 0.0 {
                continue;
            }
            let next = cumulative + weight * (data.truth[index] / truth_scale);
            area_twice += weight * (cumulative + next);
            cumulative = next;
        }
        1.0 - area_twice / truth_total
    };
    gini(data.prediction) / gini(data.truth)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
    }

    #[test]
    fn yardstick_weighted_and_unweighted_oracles() {
        let truth = [1.0, 3.0, 9.0, 10.0];
        let pred = [2.0, 2.0, 8.0, 14.0];
        let weights = [0.0, 2.0, 1.0, 3.0];
        let cases = [
            (NumericMetric::Mpe, -23.88888888888889, -7.03703703703704),
            (
                NumericMetric::PseudoHuber { delta: 1.0 },
                1.0914365781842366,
                1.7686595939953778,
            ),
            (
                NumericMetric::PoissonLogLoss,
                1.9549659072185401,
                2.275501215138033,
            ),
            (
                NumericMetric::Ccc { bias: false },
                0.884359074872599,
                0.8123076923076923,
            ),
            (
                NumericMetric::Ccc { bias: true },
                0.88125,
                0.8068459657701711,
            ),
            (NumericMetric::Iic, 0.3697665110948702, 0.2392561011083684),
            (NumericMetric::Rsq, 0.8545454545454546, 0.9158957106812449),
        ];
        for (metric, unweighted, weighted) in cases {
            close(evaluate(metric, &truth, &pred, None).unwrap(), unweighted);
            close(
                evaluate(metric, &truth, &pred, Some(&weights)).unwrap(),
                weighted,
            );
        }
        let pred = [14.0, 2.0, 8.0, 2.0];
        close(
            evaluate(NumericMetric::Gini, &truth, &pred, None).unwrap(),
            -0.2121212121212121,
        );
        close(
            evaluate(NumericMetric::Gini, &truth, &pred, Some(&weights)).unwrap(),
            0.8947368421052636,
        );
    }

    #[test]
    fn undefined_values_and_precision() {
        let score = |metric| evaluate(metric, &[1.0, 1.0], &[2.0, 2.0], None).unwrap();
        assert!(score(NumericMetric::Iic).is_nan());
        assert!(score(NumericMetric::Rsq).is_nan());
        assert!(score(NumericMetric::Gini).is_nan());
        assert!(score(NumericMetric::PseudoHuber { delta: 0.0 }).is_nan());
        assert_eq!(score(NumericMetric::Ccc { bias: false }), 0.0);
        assert_eq!(pseudo_huber(1e-12, 1.0), 5e-25);
        close(poisson(2.9, 1.0), std::f64::consts::LN_2 + 1.0);
        assert_eq!(poisson(0.0, -2.0), 1e-15);
        assert_eq!(poisson(-1.0, 1.0), f64::INFINITY);
        assert!(poisson(2147483648.0, 1.0).is_nan());
        close(poisson(256.0, 256.0), 3.691852776112455);
        assert!(evaluate(NumericMetric::Mpe, &[1.0], &[1.0], Some(&[0.0]))
            .unwrap()
            .is_nan());
        assert!(evaluate(
            NumericMetric::Ccc { bias: false },
            &[1.0, 1.0],
            &[1.0, 1.0],
            Some(&[0.0, 0.0])
        )
        .is_err());
    }
}
