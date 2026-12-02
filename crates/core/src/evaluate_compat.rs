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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loss {
    Absolute,
    Squared,
    RootSquared,
}

/// Compute sample-weighted per-output errors. Take any squared-loss roots before aggregating outputs.
pub fn per_output_errors(
    truth: &[f64],
    prediction: &[f64],
    outputs: usize,
    sample_weights: Option<&[f64]>,
    loss: Loss,
) -> Result<Vec<f64>> {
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
        let error = if loss == Loss::Absolute {
            (actual - prediction).abs()
        } else {
            (actual - prediction).powi(2)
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

#[cfg(test)]
mod tests {
    use super::*;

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
