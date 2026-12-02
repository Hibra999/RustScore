//! Fraction of probabilistic classification loss explained by the model.

use crate::{classification_evaluation::checked_weights, MetricError, Result};

#[derive(Clone, Copy)]
pub enum ProbabilityLoss {
    LogLoss,
    Brier,
}

/// D-squared uses a null model that always predicts the observed class frequencies.
pub fn d2_classification_score(
    truth: &[usize],
    probabilities: &[Vec<f64>],
    weights: Option<&[f64]>,
    loss: ProbabilityLoss,
) -> Result<f64> {
    if probabilities.len() < 2 {
        return Ok(f64::NAN);
    }
    let classes = probabilities[0].len();
    if truth.len() != probabilities.len()
        || classes < 2
        || truth.iter().any(|&target| target >= classes)
        || probabilities
            .iter()
            .any(|row| row.len() != classes || row.iter().any(|p| !(0.0..=1.0).contains(p)))
    {
        return Err(MetricError::new(
            "provide one probability in [0, 1] per class and target",
        ));
    }
    let total = checked_weights(weights, truth.len())?;
    if total == 0.0 {
        return Err(MetricError::new("sample weights have zero sum"));
    }
    let weight = |index| weights.map_or(1.0, |weights| weights[index]);
    let mut base = vec![0.0; classes];
    for (i, &target) in truth.iter().enumerate() {
        base[target] += weight(i);
    }
    for value in &mut base {
        *value /= total;
    }
    let compute = |probabilities: &[f64], target: usize| match loss {
        ProbabilityLoss::LogLoss => -probabilities[target]
            .clamp(f64::EPSILON, 1.0 - f64::EPSILON)
            .ln(),
        ProbabilityLoss::Brier => probabilities
            .iter()
            .enumerate()
            .map(|(i, p)| (f64::from(i == target) - p).powi(2))
            .sum(),
    };
    let (mut numerator, mut denominator) = (0.0, 0.0);
    for (i, (&target, probability)) in truth.iter().zip(probabilities).enumerate() {
        numerator += weight(i) * compute(probability, target);
        denominator += weight(i) * compute(&base, target);
    }
    Ok(1.0 - numerator / denominator)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_loss_and_brier_compare_with_weighted_null_model() {
        let actual = [0, 1, 1, 0];
        let probabilities = [
            vec![0.8, 0.2],
            vec![0.1, 0.9],
            vec![0.4, 0.6],
            vec![0.7, 0.3],
        ];
        let baseline = vec![vec![0.5, 0.5]; 4];
        for loss in [ProbabilityLoss::LogLoss, ProbabilityLoss::Brier] {
            assert_eq!(
                d2_classification_score(&actual, &baseline, None, loss).unwrap(),
                0.0
            );
            assert!(d2_classification_score(&actual, &probabilities, None, loss).unwrap() > 0.5);
        }
        assert!(
            d2_classification_score(&[0], &[vec![1.0, 0.0]], None, ProbabilityLoss::Brier)
                .unwrap()
                .is_nan()
        );
    }
}
