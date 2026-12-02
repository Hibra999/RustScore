//! Numerical reductions and label statistics for Evaluate-compatible entry points.

use crate::classification_evaluation::{checked_weights, multilabel_confusion_matrix, TargetPairs};
use crate::{MetricError, Result};

/// Accuracy gives each matching observation its sample weight, including complete indicator rows.
pub fn accuracy<T: PartialEq>(
    truth: &[T],
    predicted: &[T],
    weights: Option<&[f64]>,
    normalize: bool,
) -> Result<f64> {
    if truth.is_empty() || truth.len() != predicted.len() {
        return Err(MetricError::new(
            "accuracy inputs must have the same positive length",
        ));
    }
    let total = checked_weights(weights, truth.len())?;
    let correct: f64 = truth
        .iter()
        .zip(predicted)
        .enumerate()
        .filter(|(_, (actual, predicted))| actual == predicted)
        .map(|(row, _)| weights.map_or(1.0, |weights| weights[row]))
        .sum();
    if !normalize {
        return Ok(correct);
    }
    if total == 0.0 {
        return Err(MetricError::new("sample weights have zero sum"));
    }
    Ok(correct / total)
}

/// Global multiclass Matthews correlation, allowing signed sample weights.
pub fn matthews_correlation(
    truth: &[i64],
    predicted: &[i64],
    weights: Option<&[f64]>,
) -> Result<f64> {
    let total = checked_weights(weights, truth.len())?;
    let matrices =
        multilabel_confusion_matrix(TargetPairs::Labels(truth, predicted), None, false, weights)?;
    let (mut correct, mut products, mut actual_squares, mut predicted_squares) =
        (0.0, 0.0, 0.0, 0.0);
    for [[_, false_positive], [false_negative, true_positive]] in matrices {
        let actual = false_negative + true_positive;
        let prediction = false_positive + true_positive;
        correct += true_positive;
        products += actual * prediction;
        actual_squares += actual.powi(2);
        predicted_squares += prediction.powi(2);
    }
    let mass = total.powi(2);
    let denominator = (mass - actual_squares) * (mass - predicted_squares);
    Ok(if denominator == 0.0 {
        0.0
    } else {
        (correct * total - products) / denominator.sqrt()
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Loss {
    Absolute,
    Percentage,
    Squared,
    RootSquared,
    Pinball(f64),
}

/// Compute sample-weighted per-output errors. Take any squared-loss roots before aggregating outputs.
pub fn per_output_errors(
    truth: &[f64],
    prediction: &[f64],
    outputs: usize,
    sample_weights: Option<&[f64]>,
    loss: Loss,
) -> Result<Vec<f64>> {
    if matches!(loss, Loss::Pinball(alpha) if !(0.0..=1.0).contains(&alpha)) {
        return Err(MetricError::new("pinball alpha must be in [0, 1]"));
    }
    if truth.is_empty()
        || truth.len() != prediction.len()
        || truth.len().checked_rem(outputs) != Some(0)
        || truth
            .iter()
            .chain(prediction)
            .any(|value| !value.is_finite())
    {
        return Err(MetricError::new(
            "losses require matching nonempty finite arrays",
        ));
    }
    let total = checked_weights(sample_weights, truth.len() / outputs)?;
    if total == 0.0 {
        return Err(MetricError::new("sample weights have zero sum"));
    }
    let mut values = vec![0.0; outputs];
    for (index, (&actual, &prediction)) in truth.iter().zip(prediction).enumerate() {
        let residual = actual - prediction;
        let error = match loss {
            Loss::Absolute => residual.abs(),
            Loss::Percentage => residual.abs() / actual.abs().max(f64::EPSILON),
            Loss::Squared | Loss::RootSquared => residual.powi(2),
            Loss::Pinball(alpha) => {
                if residual >= 0.0 {
                    alpha * residual
                } else {
                    (alpha - 1.0) * residual
                }
            }
        };
        let weight = sample_weights.map_or(1.0, |weights| weights[index / outputs]);
        values[index % outputs] += error * weight;
    }
    for value in &mut values {
        *value /= total;
        if loss == Loss::RootSquared {
            *value = value.sqrt();
        }
    }
    Ok(values)
}

/// Evaluate R² converts inputs to float32 and rounds the resulting score to three places.
/// Constant truth produces IEEE NaN or negative infinity.
pub fn rounded_r_squared(actual: &[f64], prediction: &[f64]) -> Result<f64> {
    if actual.is_empty() || actual.len() != prediction.len() {
        return Err(MetricError::new(
            "R-squared requires paired nonempty vectors",
        ));
    }
    let float32 = |value: f64| f64::from(value as f32);
    let mean = actual.iter().copied().map(float32).sum::<f64>() / actual.len() as f64;
    let (mut residual, mut variation) = (0.0, 0.0);
    for (&truth, &prediction) in actual.iter().zip(prediction) {
        let truth = float32(truth);
        residual += (truth - float32(prediction)).powi(2);
        variation += (truth - mean).powi(2);
    }
    Ok(((1.0 - residual / variation) * 1000.0).round_ties_even() / 1000.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluate_rounds_three_places_and_propagates_constant_degeneracies() {
        assert_eq!(
            rounded_r_squared(&[0.9, 2.1, 3.2, 3.8], &[1.0, 2.0, 3.0, 4.0]).unwrap(),
            0.98
        );
        assert!(rounded_r_squared(&[3.0, 3.0], &[3.0, 3.0])
            .unwrap()
            .is_nan());
        assert_eq!(
            rounded_r_squared(&[3.0, 3.0], &[3.0, 4.0]).unwrap(),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn roots_before_output_averaging_and_supports_signed_weights() {
        let actual = [0.0, 0.0, 0.0, 0.0];
        let preds = [1.0, 3.0, 1.0, 3.0];
        assert_eq!(
            per_output_errors(&actual, &preds, 2, Some(&[2.0, -1.0]), Loss::RootSquared).unwrap(),
            [1.0, 3.0]
        );
        assert_eq!(
            accuracy(&[0, 1], &[1, 1], Some(&[-1.0, 2.0]), true).unwrap(),
            2.0
        );
        assert_eq!(matthews_correlation(&[0, 1], &[0, 0], None).unwrap(), 0.0);
    }
}
