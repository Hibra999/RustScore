//! Calibration and multilabel ranking scores for classifiers.

use super::{score_columns, validate_weights};
use crate::{MetricError, Result};
use std::collections::BTreeMap;

/// Expected calibration error of the predicted class, using equal-width bins.
/// Bins include their upper endpoint, and later columns win prediction ties.
pub fn expected_calibration_error(
    y_true: &[i64],
    probabilities: &[Vec<f64>],
    labels: &[i64],
    n_bins: usize,
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    if n_bins == 0 {
        return Err(MetricError::new("n_bins must be positive"));
    }
    let columns = score_columns(y_true, probabilities, labels)?;
    if probabilities.iter().any(|row| {
        row.iter().any(|value| !(0.0..=1.0).contains(value))
            || (row.iter().sum::<f64>() - 1.0).abs() > 1e-6
    }) {
        return Err(MetricError::new(
            "probabilities must be in [0, 1] and each row must sum to one",
        ));
    }
    let total_weight = match sample_weights {
        Some(weights) => validate_weights(weights, y_true.len())?,
        None => y_true.len() as f64,
    };
    let mut residual_by_bin = BTreeMap::<usize, f64>::new();
    for (index, (row, actual)) in probabilities.iter().zip(columns).enumerate() {
        let mut prediction = 0;
        for column in 1..row.len() {
            if row[column] >= row[prediction] {
                prediction = column;
            }
        }
        let confidence = row[prediction];
        let bin = ((confidence * n_bins as f64).ceil() as usize).saturating_sub(1);
        let correct = f64::from(prediction == actual);
        let weight = sample_weights.map_or(1.0, |weights| weights[index]) / total_weight;
        *residual_by_bin.entry(bin).or_default() += weight * (correct - confidence);
    }
    Ok(residual_by_bin
        .values()
        .map(|residual| residual.abs())
        .sum())
}

/// Average number of ranked labels needed to cover every true label.
/// All labels tied with the lowest-ranked true label are included.
pub fn coverage_error(
    y_true: &[Vec<bool>],
    scores: &[Vec<f64>],
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    ranking_average(y_true, scores, sample_weights, |truth, scores| {
        let threshold = truth
            .iter()
            .zip(scores)
            .filter_map(|(&is_positive, &score)| is_positive.then_some(score))
            .fold(f64::INFINITY, f64::min);
        scores.iter().filter(|&&score| score >= threshold).count() as f64
    })
}

/// Average precision of each true label's score among labels ranked at least as high.
/// Rows with all or no labels relevant receive 1.
pub fn label_ranking_average_precision_score(
    y_true: &[Vec<bool>],
    scores: &[Vec<f64>],
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    ranking_average(y_true, scores, sample_weights, |truth, scores| {
        ranking_row(truth, scores).0
    })
}

/// Fraction of positive-negative label pairs ordered incorrectly, including ties.
/// Rows without a positive-negative pair receive 0.
pub fn label_ranking_loss(
    y_true: &[Vec<bool>],
    scores: &[Vec<f64>],
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    ranking_average(y_true, scores, sample_weights, |truth, scores| {
        ranking_row(truth, scores).1
    })
}

fn ranking_average(
    y_true: &[Vec<bool>],
    scores: &[Vec<f64>],
    sample_weights: Option<&[f64]>,
    row_score: fn(&[bool], &[f64]) -> f64,
) -> Result<f64> {
    let labels = y_true.first().map_or(0, Vec::len);
    if y_true.len() != scores.len()
        || labels < 2
        || y_true.iter().zip(scores).any(|(truth, row)| {
            truth.len() != labels
                || row.len() != labels
                || row.iter().any(|value| !value.is_finite())
        })
    {
        return Err(MetricError::new(
            "multilabel targets and scores must have matching nonempty shapes with at least two columns and finite scores",
        ));
    }
    let total_weight = match sample_weights {
        Some(weights) => validate_weights(weights, y_true.len())?,
        None => y_true.len() as f64,
    };
    Ok(y_true
        .iter()
        .zip(scores)
        .enumerate()
        .map(|(index, (truth, row))| {
            let weight = sample_weights.map_or(1.0, |weights| weights[index]) / total_weight;
            row_score(truth, row) * weight
        })
        .sum())
}

fn ranking_row(truth: &[bool], scores: &[f64]) -> (f64, f64) {
    let positives = truth.iter().filter(|&&is_positive| is_positive).count();
    if positives == 0 || positives == truth.len() {
        return (1.0, 0.0);
    }
    let mut ranked: Vec<_> = scores.iter().copied().zip(truth.iter().copied()).collect();
    ranked.sort_unstable_by(|left, right| right.0.total_cmp(&left.0));
    let mut labels_seen = 0;
    let mut positives_seen = 0;
    let mut precision_sum = 0.0;
    let mut misordered = 0.0;
    for tied in ranked.chunk_by(|left, right| left.0 == right.0) {
        let tied_positives = tied.iter().filter(|(_, is_positive)| *is_positive).count();
        labels_seen += tied.len();
        positives_seen += tied_positives;
        precision_sum += tied_positives as f64 * positives_seen as f64 / labels_seen as f64;
        misordered += tied_positives as f64 * (labels_seen - positives_seen) as f64;
    }
    (
        precision_sum / positives as f64,
        misordered / (positives as f64 * (truth.len() - positives) as f64),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(value: f64, expected: f64) {
        assert!((value - expected).abs() < 1e-12, "{value} != {expected}");
    }

    #[test]
    fn calibration_honors_edges_ties_and_weights() {
        let truth = [9, 9, 9, 4];
        let probabilities = [
            vec![0.5, 0.5],
            vec![0.4, 0.6],
            vec![0.25, 0.75],
            vec![0.15, 0.85],
        ];
        let labels = [4, 9];
        let weights = [2.0, 1.0, 3.0, 4.0];
        let weighted = Some(&weights[..]);
        close(
            expected_calibration_error(&truth, &probabilities, &labels, 2, weighted).unwrap(),
            0.325,
        );
        close(
            expected_calibration_error(&truth, &probabilities, &labels, 1, weighted).unwrap(),
            0.125,
        );
        assert!(expected_calibration_error(&truth, &probabilities, &labels, 0, None).is_err());
        assert!(expected_calibration_error(&[9], &[vec![0.5, 0.7]], &labels, 2, None).is_err());
    }

    #[test]
    fn ranking_honors_ties_and_degenerate_rows() {
        let truth = [
            vec![true, false, true],
            vec![false, true, false],
            vec![false; 3],
            vec![true; 3],
        ];
        let scores = [
            vec![0.4, 0.4, 0.9],
            vec![0.5, 0.2, 0.7],
            vec![1.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0],
        ];
        let weights = [2.0, 1.0, 3.0, 4.0];
        let weighted = Some(&weights[..]);
        close(coverage_error(&truth, &scores, weighted).unwrap(), 2.1);
        close(
            label_ranking_average_precision_score(&truth, &scores, weighted).unwrap(),
            0.9,
        );
        close(label_ranking_loss(&truth, &scores, weighted).unwrap(), 0.2);
        assert!(coverage_error(&truth, &scores, Some(&[0.0; 4])).is_err());
        assert!(label_ranking_loss(&[vec![true, false]], &[vec![0.0, f64::NAN]], None).is_err());
    }
}
