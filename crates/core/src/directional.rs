//! One-step directional forecasting scores.

use crate::{MetricError, Result};

#[derive(Clone, Copy, Debug)]
pub enum DirectionalScore {
    Accuracy { reward: f64, penalty: f64 },
    Value,
    PercentageValue,
}

/// Compare each forecast and observation against the previous observed value.
pub fn directional_score(truth: &[f64], forecast: &[f64], score: DirectionalScore) -> Result<f64> {
    if truth.is_empty()
        || truth.len() != forecast.len()
        || truth.iter().chain(forecast).any(|value| !value.is_finite())
    {
        return Err(MetricError::new(
            "directional scores require equal nonempty finite time series",
        ));
    }
    if let DirectionalScore::Accuracy { reward, penalty } = score {
        if !reward.is_finite() || !penalty.is_finite() {
            return Err(MetricError::new(
                "directional reward and penalty must be finite",
            ));
        }
    }
    let mut total = 0.0;
    let mut observations = 0_usize;
    for (window, &prediction) in truth.windows(2).zip(&forecast[1..]) {
        let (previous, actual) = (window[0], window[1]);
        let correct = actual.partial_cmp(&previous) == prediction.partial_cmp(&previous);
        let direction = if correct { 1.0 } else { -1.0 };
        let change = (actual - previous).abs();
        let value = match score {
            DirectionalScore::Accuracy { .. } => f64::from(u8::from(correct)),
            DirectionalScore::Value => direction * change,
            DirectionalScore::PercentageValue => direction * (change / actual.abs()),
        };
        // fabletools' default removes undefined percentage contributions (0/0).
        if value.is_nan() {
            continue;
        }
        total += value;
        observations += 1;
    }
    let average = total / observations as f64;
    Ok(match score {
        DirectionalScore::Accuracy { reward, penalty } => {
            reward * average + penalty * (1.0 - average)
        }
        DirectionalScore::Value => average,
        DirectionalScore::PercentageValue => 100.0 * average,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn used_previous_observations_and_preserves_flat_directions() {
        let truth = [2.0, 4.0, 4.0, 1.0];
        let prediction = [0.0, 3.0, 3.0, 2.0];
        let accuracy = DirectionalScore::Accuracy {
            reward: 1.0,
            penalty: 0.0,
        };
        assert_eq!(
            directional_score(&truth, &prediction, accuracy).unwrap(),
            2.0 / 3.0
        );
        let custom = DirectionalScore::Accuracy {
            reward: 2.0,
            penalty: -1.0,
        };
        assert!((directional_score(&truth, &prediction, custom).unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(
            directional_score(&truth, &prediction, DirectionalScore::Value).unwrap(),
            5.0 / 3.0
        );
        assert!(
            (directional_score(&truth, &prediction, DirectionalScore::PercentageValue).unwrap()
                - 350.0 / 3.0)
                .abs()
                < 1e-12
        );
        assert!(directional_score(&[1.0], &[2.0], accuracy)
            .unwrap()
            .is_nan());
    }

    #[test]
    fn percentage_ignores_zero_over_zero_but_keeps_nonzero_over_zero() {
        assert_eq!(
            directional_score(
                &[0.0, 0.0, 1.0],
                &[0.0, 0.0, 1.0],
                DirectionalScore::PercentageValue
            )
            .unwrap(),
            100.0
        );
        assert_eq!(
            directional_score(&[1.0, 0.0], &[0.0, 1.0], DirectionalScore::PercentageValue).unwrap(),
            f64::NEG_INFINITY
        );
    }
}
