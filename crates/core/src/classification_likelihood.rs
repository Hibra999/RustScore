//! Binary-class likelihood ratios with scikit-learn's undefined-value rules.

use crate::{MetricError, Result};
use std::collections::BTreeSet;

/// Return positive and negative likelihood ratios in that order.
pub fn class_likelihood_ratios(
    truth: &[i64],
    prediction: &[i64],
    labels: [i64; 2],
    sample_weight: Option<&[f64]>,
    replacement: [f64; 2],
) -> Result<[f64; 2]> {
    if truth.is_empty() || truth.len() != prediction.len() {
        return Err(MetricError::new(
            "class likelihood ratios require equally sized nonempty label vectors",
        ));
    }
    if truth
        .iter()
        .chain(prediction)
        .collect::<BTreeSet<_>>()
        .len()
        > 2
    {
        return Err(MetricError::new(
            "class likelihood ratios require binary targets and predictions",
        ));
    }
    if !truth.iter().any(|label| labels.contains(label)) {
        return Err(MetricError::new(
            "at least one label must occur in the targets",
        ));
    }
    let [positive_replacement, negative_replacement] = replacement;
    if !(positive_replacement.is_nan() || positive_replacement >= 1.0)
        || !(negative_replacement.is_nan() || (0.0..=1.0).contains(&negative_replacement))
    {
        return Err(MetricError::new("LR+ replacement must be at least one and LR- replacement must lie in [0, 1]; either may be NaN"));
    }
    if sample_weight.is_some_and(|weights| {
        weights.len() != truth.len()
            || weights.iter().any(|w| !w.is_finite())
            || weights.iter().all(|&w| w == 0.0)
    }) {
        return Err(MetricError::new(
            "sample weights must be finite, match the samples, and include a nonzero weight",
        ));
    }
    let mut confusion = [[0.0; 2]; 2];
    let index = |label| labels.iter().rposition(|&value| value == label);
    for (i, (&actual, &predicted)) in truth.iter().zip(prediction).enumerate() {
        if let (Some(actual), Some(predicted)) = (index(actual), index(predicted)) {
            confusion[actual][predicted] += sample_weight.map_or(1.0, |weights| weights[i]);
        }
    }
    let [[tn, fp], [missed, tp]] = confusion;
    let actual_positive = tp + missed;
    let actual_negative = tn + fp;
    let positive = if fp == 0.0 {
        positive_replacement
    } else {
        (tp * actual_negative) / (fp * actual_positive)
    };
    let negative = if tn == 0.0 {
        negative_replacement
    } else {
        (missed * actual_negative) / (tn * actual_positive)
    };
    Ok([positive, negative])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_likelihood_ratios_uses_negative_then_positive_label_order() {
        let actual = [0, 1, 0, 1, 0];
        let predicted = [1, 1, 0, 0, 0];
        let result =
            class_likelihood_ratios(&actual, &predicted, [0, 1], None, [f64::NAN; 2]).unwrap();
        assert_eq!(result, [1.5, 0.75]);
        let result =
            class_likelihood_ratios(&actual, &predicted, [1, 0], None, [f64::NAN; 2]).unwrap();
        assert_eq!(result, [4.0 / 3.0, 2.0 / 3.0]);
    }

    #[test]
    fn class_likelihood_ratios_replaces_only_zero_false_positives_or_true_negatives() {
        let actual = [0, 1];
        let result =
            class_likelihood_ratios(&actual, &actual, [0, 1], None, [f64::INFINITY, 0.0]).unwrap();
        assert_eq!(result, [f64::INFINITY, 0.0]);
        let result = class_likelihood_ratios(&[0, 0], &[0, 0], [0, 1], None, [1.0; 2]).unwrap();
        assert_eq!(result[0], 1.0);
        assert!(result[1].is_nan());
        assert!(
            class_likelihood_ratios(&actual, &actual, [0, 1], Some(&[0.0; 2]), [f64::NAN; 2])
                .is_err()
        );
    }
}
