//! Vector evaluation for the yardstick residual-based regression metrics.

use crate::{MetricError, Result};

#[derive(Clone, Copy)]
pub enum ResidualMetric {
    Mae,
    Mse,
    Rmse,
    Mape,
    Msd,
    Huber { delta: f64 },
    Mase { lag: usize, mae_train: Option<f64> },
    R2,
}

pub fn evaluate(
    metric: ResidualMetric,
    truth: &[f64],
    prediction: &[f64],
    weights: Option<&[f64]>,
) -> Result<f64> {
    if truth.len() != prediction.len()
        || weights
            .is_some_and(|w| w.len() != truth.len() || w.iter().any(|v| !v.is_finite() || *v < 0.0))
    {
        return Err(MetricError::new(
            "predictions and nonnegative case weights must match the truth",
        ));
    }
    let denom = match metric {
        ResidualMetric::Huber { delta } if !delta.is_finite() || delta < 0.0 => {
            return Err(MetricError::new("delta must be finite and nonnegative"));
        }
        ResidualMetric::Mase { lag, mae_train } => {
            if lag == 0 || mae_train.is_some_and(|x| !x.is_finite() || x < 0.0) {
                return Err(MetricError::new(
                    "m must be positive and mae_train must be finite and nonnegative",
                ));
            }
            if let Some(mae) = mae_train {
                mae
            } else {
                if truth.len() <= lag {
                    return Err(MetricError::new(
                        "m must be smaller than the complete observation count",
                    ));
                }
                let mut count = 0usize;
                let sum = truth[lag..]
                    .iter()
                    .zip(truth)
                    .map(|(later, earlier)| (later - earlier).abs())
                    .filter(|value| !value.is_nan())
                    .inspect(|_| count += 1)
                    .sum::<f64>();
                sum / count as f64
            }
        }
        _ => 1.0,
    };
    let total = weights.map_or(truth.len() as f64, |w| w.iter().sum());
    let weight = |i| weights.map_or(1.0, |w| w[i]);
    let weighted_sum = |values: &mut dyn Iterator<Item = f64>| {
        values
            .enumerate()
            .filter_map(|(i, x)| {
                let w = weight(i);
                (w != 0.0).then_some(w * x)
            })
            .sum::<f64>()
    };
    let mean = if matches!(metric, ResidualMetric::R2) {
        weighted_sum(&mut truth.iter().copied()) / total
    } else {
        0.0
    };
    let squared = |x: f64| x * x;
    let loss = weighted_sum(
        &mut truth.iter().zip(prediction).map(|(&actual, &predicted)| {
            let residual = actual - predicted;
            match metric {
                ResidualMetric::Mae => residual.abs(),
                ResidualMetric::Mse | ResidualMetric::Rmse | ResidualMetric::R2 => {
                    squared(residual)
                }
                ResidualMetric::Mape => (residual / actual).abs(),
                ResidualMetric::Msd => residual,
                ResidualMetric::Huber { delta } => {
                    if residual.abs() <= delta {
                        0.5 * squared(residual)
                    } else {
                        delta * (residual.abs() - 0.5 * delta)
                    }
                }
                ResidualMetric::Mase { .. } => (residual / denom).abs(),
            }
        }),
    );
    Ok(match metric {
        ResidualMetric::R2 => {
            let variance = weighted_sum(&mut truth.iter().map(|&value| squared(value - mean)));
            1.0 - loss / variance
        }
        ResidualMetric::Rmse => (loss / total).sqrt(),
        ResidualMetric::Mape => 100.0 * (loss / total),
        _ => loss / total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mase_uses_an_unweighted_seasonal_naive_reference() {
        let truth = [2.0, 5.0, 11.0, 20.0];
        let pred = [1.0, 3.0, 8.0, 16.0];
        let weights = [1.0, 0.0, 0.0, 2.0];
        let metric = ResidualMetric::Mase {
            lag: 2,
            mae_train: None,
        };
        assert_eq!(
            evaluate(metric, &truth, &pred, Some(&weights)).unwrap(),
            0.25
        );
    }

    #[test]
    fn percentage_loss_propagates_undefined_positive_weight_residuals() {
        assert!(evaluate(ResidualMetric::Mape, &[0.0], &[0.0], None)
            .unwrap()
            .is_nan());
        assert!(evaluate(ResidualMetric::Mape, &[0.0], &[1.0], None)
            .unwrap()
            .is_infinite());
        assert_eq!(
            evaluate(
                ResidualMetric::Mape,
                &[0.0, 1.0],
                &[0.0, 0.0],
                Some(&[0.0, 2.0])
            )
            .unwrap(),
            100.0
        );
    }
}
