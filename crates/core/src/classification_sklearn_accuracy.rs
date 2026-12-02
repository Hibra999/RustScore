//! Dense scikit-learn accuracy and top-k classification conventions.

use super::{correct_total_weight, normalized, TargetPairs};
use crate::{
    classification::{score_columns, top_k_hit},
    MetricError, Result,
};

/// Weighted fraction or count of exact predictions, including whole multilabel rows.
pub fn accuracy_score(
    pairs: TargetPairs<'_>,
    normalize: bool,
    weights: Option<&[f64]>,
) -> Result<f64> {
    let (correct, total) = correct_total_weight(pairs, weights)?;
    if normalize {
        normalized(correct, total)
    } else {
        Ok(correct)
    }
}

fn top_k_score(
    hits: impl ExactSizeIterator<Item = bool>,
    normalize: bool,
    weights: Option<&[f64]>,
) -> Result<f64> {
    let samples = hits.len();
    match weights {
        None => {
            let correct = hits.filter(|&hit| hit).count() as f64;
            Ok(if normalize {
                correct / samples as f64
            } else {
                correct
            })
        }
        Some(weights) if weights.len() == samples => {
            let correct = hits
                .zip(weights)
                .map(|(hit, weight)| f64::from(u8::from(hit)) * weight)
                .sum();
            if normalize {
                normalized(correct, weights.iter().sum())
            } else {
                Ok(correct)
            }
        }
        Some(_) => Err(MetricError::new(
            "sample_weight must contain one weight per sample",
        )),
    }
}

/// Top-k accuracy for a binary margin or positive-class probability vector.
/// The binary case thresholds at one-half for probabilities, zero otherwise.
pub fn top_k_binary(
    truth: &[i64],
    scores: &[f64],
    labels: &[i64],
    k: usize,
    normalize: bool,
    weights: Option<&[f64]>,
) -> Result<f64> {
    let [negative, positive] = labels else {
        return Err(MetricError::new(
            "binary top-k needs exactly two class labels",
        ));
    };
    if k == 0
        || negative >= positive
        || truth.is_empty()
        || truth.len() != scores.len()
        || truth
            .iter()
            .any(|label| label != negative && label != positive)
        || scores.iter().any(|score| !score.is_finite())
    {
        return Err(MetricError::new(
            "invalid binary top-k targets, scores, labels, or k",
        ));
    }
    let threshold = if scores.iter().all(|score| (0.0..=1.0).contains(score)) {
        0.5
    } else {
        0.0
    };
    let hits = truth
        .iter()
        .zip(scores)
        .map(|(label, score)| k >= 2 || (*score > threshold) == (label == positive));
    top_k_score(hits, normalize, weights)
}

/// Top-k accuracy for a multiclass score matrix. Later columns win ties.
pub fn top_k_multiclass(
    truth: &[i64],
    scores: &[Vec<f64>],
    labels: &[i64],
    k: usize,
    normalize: bool,
    weights: Option<&[f64]>,
) -> Result<f64> {
    if k == 0 || labels.len() < 3 || labels.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(MetricError::new(
            "multiclass top-k needs positive k and sorted, unique labels",
        ));
    }
    let columns = score_columns(truth, scores, labels)?;
    let hits = scores
        .iter()
        .zip(columns)
        .map(|(row, column)| top_k_hit(row, column, k));
    top_k_score(hits, normalize, weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_selects_strict_binary_threshold_and_later_multiclass_ties() {
        assert_eq!(
            top_k_binary(&[1, 2], &[0.5, 0.5], &[1, 2], 1, true, None).unwrap(),
            0.5
        );
        assert_eq!(
            top_k_binary(&[1, 2], &[0.5, -0.5], &[1, 2], 1, true, None).unwrap(),
            0.0
        );
        let scores = [vec![0.5, 0.5, 0.5], vec![0.0, 0.7, 0.7]];
        let labels = [1, 2, 3];
        let truth = [3, 2];
        assert_eq!(
            top_k_multiclass(&truth, &scores, &labels, 1, false, Some(&[2.0, 9.0])).unwrap(),
            2.0
        );
        assert_eq!(
            top_k_multiclass(&truth, &scores, &labels, 8, true, None).unwrap(),
            1.0
        );
    }
}
