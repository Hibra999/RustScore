//! Differences between group rates for binary or one-vs-rest predictions.

use crate::classification::validate_weights;
use crate::{MetricError, Result};
use std::collections::BTreeMap;

#[derive(Default)]
struct GroupCounts {
    positive: f64,
    negative: f64,
    true_positive: f64,
    false_positive: f64,
}

fn group_counts(
    y_true: &[bool],
    y_pred: &[bool],
    groups: &[i64],
    sample_weights: Option<&[f64]>,
) -> Result<BTreeMap<i64, GroupCounts>> {
    let samples = y_true.len();
    if samples == 0 || y_pred.len() != samples || groups.len() != samples {
        return Err(MetricError::new(
            "targets, predictions and groups must have the same nonzero length",
        ));
    }
    if let Some(weights) = sample_weights {
        validate_weights(weights, samples)?;
    }

    let mut counts = BTreeMap::<i64, GroupCounts>::new();
    for (i, ((&truth, &prediction), &group)) in y_true.iter().zip(y_pred).zip(groups).enumerate() {
        let weight = sample_weights.map_or(1.0, |weights| weights[i]);
        let predicted_positive = if prediction { weight } else { 0.0 };
        let counts = counts.entry(group).or_default();
        if truth {
            counts.positive += weight;
            counts.true_positive += predicted_positive;
        } else {
            counts.negative += weight;
            counts.false_positive += predicted_positive;
        }
    }
    Ok(counts)
}

fn rate_range(
    groups: &BTreeMap<i64, GroupCounts>,
    components: impl Fn(&GroupCounts) -> (f64, f64),
    rate: &str,
) -> Result<f64> {
    let (mut min_rate, mut max_rate) = (1.0_f64, 0.0_f64);
    for counts in groups.values() {
        let (numerator, denominator) = components(counts);
        if denominator == 0.0 {
            return Err(MetricError::new(format!(
                "{rate} is undefined for a protected group with zero denominator"
            )));
        }
        let rate = numerator / denominator;
        min_rate = min_rate.min(rate);
        max_rate = max_rate.max(rate);
    }
    Ok(max_rate - min_rate)
}

fn true_positive_range(groups: &BTreeMap<i64, GroupCounts>) -> Result<f64> {
    rate_range(
        groups,
        |counts| (counts.true_positive, counts.positive),
        "true positive rate",
    )
}

/// Difference between the largest and smallest predicted positive rate across groups.
/// Target values do not affect the rate. Each group must have positive total weight.
pub fn demographic_parity(
    y_true: &[bool],
    y_pred: &[bool],
    groups: &[i64],
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    rate_range(
        &group_counts(y_true, y_pred, groups, sample_weights)?,
        |counts| {
            (
                counts.true_positive + counts.false_positive,
                counts.positive + counts.negative,
            )
        },
        "predicted positive rate",
    )
}

/// Difference between the largest and smallest true positive rate across groups.
/// Each group must have a positive-weight true positive class.
pub fn equal_opportunity(
    y_true: &[bool],
    y_pred: &[bool],
    groups: &[i64],
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    true_positive_range(&group_counts(y_true, y_pred, groups, sample_weights)?)
}

/// Maximum of the true positive and false positive rate ranges across groups.
/// Each group must have positive observation weight for both target classes.
pub fn equalized_odds(
    y_true: &[bool],
    y_pred: &[bool],
    groups: &[i64],
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    let groups = group_counts(y_true, y_pred, groups, sample_weights)?;
    let true_positive = true_positive_range(&groups)?;
    let false_positive = rate_range(
        &groups,
        |counts| (counts.false_positive, counts.negative),
        "false positive rate",
    )?;
    Ok(true_positive.max(false_positive))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groupwise_ranges_match_binary_and_weighted_formulas() {
        let truth = [true, true, false, false, true, true, false, false];
        let prediction = [true, false, true, true, true, true, false, false];
        let groups = [10, 10, 10, 10, -1, -1, -1, -1];
        let weights = [1.0, 3.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0];
        assert_eq!(
            demographic_parity(&truth, &prediction, &groups, None).unwrap(),
            0.25
        );
        assert_eq!(
            equal_opportunity(&truth, &prediction, &groups, None).unwrap(),
            0.5
        );
        assert_eq!(
            equalized_odds(&truth, &prediction, &groups, None).unwrap(),
            1.0
        );
        let weighted = demographic_parity(&truth, &prediction, &groups, Some(&weights)).unwrap();
        assert!((weighted - 1.0 / 6.0).abs() < 1e-12);
        assert_eq!(
            equal_opportunity(&truth, &prediction, &groups, Some(&weights)).unwrap(),
            0.75
        );
        assert_eq!(
            equalized_odds(&truth, &prediction, &groups, Some(&weights)).unwrap(),
            1.0
        );
        assert_eq!(
            demographic_parity(&[true; 8], &prediction, &groups, None).unwrap(),
            0.25
        );
    }

    #[test]
    fn rejects_undefined_rates_and_misaligned_data() {
        let truth = [true, false, false];
        let prediction = [true, false, true];
        let groups = [1, 1, 2];
        assert!(equal_opportunity(&truth, &prediction, &groups, None).is_err());
        assert!(equalized_odds(&truth, &prediction, &[1, 2, 2], None).is_err());
        assert!(demographic_parity(&truth, &prediction, &groups, Some(&[1.0, 1.0, 0.0])).is_err());
        assert!(demographic_parity(&truth, &prediction, &groups[..2], None).is_err());
        assert!(demographic_parity(&truth, &prediction, &groups, Some(&[1.0, -1.0, 0.0])).is_err());
        assert_eq!(
            equalized_odds(&truth, &prediction, &[1; 3], None).unwrap(),
            0.0
        );
    }
}
