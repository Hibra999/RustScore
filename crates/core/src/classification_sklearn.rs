//! Exact dense scikit-learn classification reductions.

use super::{checked_weights, confusion_counts, normalized, weight_at, TargetPairs};
use crate::{
    classification::{Average, KappaWeights},
    MetricError, Result,
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Normalize {
    None,
    True,
    Predicted,
    All,
}

pub enum JaccardScore {
    Scalar(f64),
    PerLabel(Vec<f64>),
}

pub fn jaccard(
    pairs: TargetPairs<'_>,
    labels: Option<&[i64]>,
    average: Average,
    zero_division: f64,
    weights: Option<&[f64]>,
) -> Result<JaccardScore> {
    if zero_division != 0.0 && zero_division != 1.0 {
        return Err(MetricError::new(
            "Jaccard zero_division must be warn, zero, or one",
        ));
    }
    let event_label;
    let labels = if let Average::Binary(event) = average {
        super::check_binary_event(pairs, event)?;
        event_label = [event];
        Some(event_label.as_slice())
    } else {
        labels
    };
    let counts = confusion_counts(pairs, labels, average == Average::Samples, weights)?;
    let divide = |tp, union| {
        if union == 0.0 {
            zero_division
        } else {
            tp / union
        }
    };
    if average == Average::Micro {
        let tp = counts.iter().map(|counts| counts.matched).sum();
        let union = counts
            .iter()
            .map(|counts| counts.actual + counts.predicted - counts.matched)
            .sum();
        return Ok(JaccardScore::Scalar(divide(tp, union)));
    }
    let scores: Vec<_> = counts
        .iter()
        .map(|counts| {
            divide(
                counts.matched,
                counts.actual + counts.predicted - counts.matched,
            )
        })
        .collect();
    if average == Average::PerClass {
        return Ok(JaccardScore::PerLabel(scores));
    }
    let average_weights = match average {
        Average::Weighted if counts.iter().any(|count| count.actual != 0.0) => {
            Some(counts.iter().map(|count| count.actual).collect::<Vec<_>>())
        }
        Average::Samples => weights.map(<[f64]>::to_vec),
        _ => None,
    };
    if let Some(weights) = average_weights {
        let score = scores
            .iter()
            .zip(&weights)
            .map(|(score, weight)| score * weight)
            .sum();
        Ok(JaccardScore::Scalar(normalized(
            score,
            weights.iter().sum(),
        )?))
    } else {
        Ok(JaccardScore::Scalar(
            scores.iter().sum::<f64>() / scores.len() as f64,
        ))
    }
}

pub fn balanced_accuracy(
    pairs: TargetPairs<'_>,
    adjusted: bool,
    weights: Option<&[f64]>,
) -> Result<f64> {
    if !matches!(pairs, TargetPairs::Labels(..)) {
        return Err(MetricError::new(
            "balanced accuracy requires one label per observation",
        ));
    }
    let mut sum = 0.0;
    let mut count = 0;
    for counts in confusion_counts(pairs, None, false, weights)? {
        let recall = counts.matched / counts.actual;
        if !recall.is_nan() {
            sum += recall;
            count += 1;
        }
    }
    let score = sum / f64::from(count);
    if !adjusted {
        return Ok(score);
    }
    if count == 0 {
        return Err(MetricError::new(
            "adjusted balanced accuracy needs nonzero class support",
        ));
    }
    let chance = 1.0 / f64::from(count);
    Ok((score - chance) / (1.0 - chance))
}

pub fn hamming_loss(pairs: TargetPairs<'_>, weights: Option<&[f64]>) -> Result<f64> {
    let (samples, columns) = pairs.dimensions()?;
    let total = checked_weights(weights, samples)?;
    match pairs {
        TargetPairs::Labels(a, b) => {
            let errors = a
                .iter()
                .zip(b)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .map(|(i, _)| weight_at(weights, i))
                .sum();
            normalized(errors, total)
        }
        TargetPairs::Indicators(a, b) => {
            let errors: f64 = a
                .iter()
                .zip(b)
                .enumerate()
                .map(|(i, (a, b))| {
                    a.iter().zip(b).filter(|(x, y)| x != y).count() as f64 * weight_at(weights, i)
                })
                .sum();
            Ok(errors / (total * columns as f64))
        }
    }
}

fn matrix_counts(
    pairs: TargetPairs<'_>,
    labels: Option<&[i64]>,
    weights: Option<&[f64]>,
) -> Result<Vec<Vec<f64>>> {
    let TargetPairs::Labels(truth, prediction) = pairs else {
        return Err(MetricError::new(
            "a confusion matrix requires label vectors",
        ));
    };
    let (samples, _) = pairs.dimensions()?;
    checked_weights(weights, samples)?;
    let order: Vec<_> = if let Some(labels) = labels {
        labels.to_vec()
    } else {
        truth
            .iter()
            .chain(prediction)
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    };
    let indices: BTreeMap<_, _> = order
        .iter()
        .enumerate()
        .map(|(idx, &label)| (label, idx))
        .collect();
    if !truth.iter().any(|label| indices.contains_key(label)) {
        return Err(MetricError::new(
            "at least one specified label must occur in the target",
        ));
    }
    let mut matrix = Vec::new();
    matrix
        .try_reserve_exact(order.len())
        .map_err(|_| MetricError::new("confusion matrix is too large"))?;
    for _ in &order {
        let mut row = Vec::new();
        row.try_reserve_exact(order.len())
            .map_err(|_| MetricError::new("confusion matrix is too large"))?;
        row.resize(order.len(), 0.0);
        matrix.push(row);
    }
    for (i, (&truth, &prediction)) in truth.iter().zip(prediction).enumerate() {
        if let (Some(&truth), Some(&prediction)) = (indices.get(&truth), indices.get(&prediction)) {
            matrix[truth][prediction] += weight_at(weights, i);
        }
    }
    Ok(matrix)
}

fn marginal_counts(matrix: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let mut truth = vec![0.0; matrix.len()];
    let mut predicted = truth.clone();
    for (i, row) in matrix.iter().enumerate() {
        for (total, &count) in predicted.iter_mut().zip(row) {
            truth[i] += count;
            *total += count;
        }
    }
    (truth, predicted)
}

fn sanitized_count(value: f64) -> f64 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(-f64::MAX, f64::MAX)
    }
}

/// Class-wise confusion matrix in the given label order.
pub fn confusion_matrix(
    pairs: TargetPairs<'_>,
    labels: Option<&[i64]>,
    weights: Option<&[f64]>,
    normalize: Normalize,
) -> Result<Vec<Vec<f64>>> {
    let mut matrix = matrix_counts(pairs, labels, weights)?;
    let (truth, prediction) = marginal_counts(&matrix);
    let total = truth.iter().sum::<f64>();
    for (i, row) in matrix.iter_mut().enumerate() {
        for (j, count) in row.iter_mut().enumerate() {
            let divisor = match normalize {
                Normalize::None => 1.0,
                Normalize::True => truth[i],
                Normalize::Predicted => prediction[j],
                Normalize::All => total,
            };
            *count = sanitized_count(*count / divisor);
        }
    }
    Ok(matrix)
}

pub fn cohen_kappa(
    pairs: TargetPairs<'_>,
    labels: Option<&[i64]>,
    weights: Option<&[f64]>,
    kind: KappaWeights,
    replacement: f64,
) -> Result<f64> {
    if !replacement.is_nan() && !(-1.0..=1.0).contains(&replacement) {
        return Err(MetricError::new(
            "replace_undefined_by must be NaN or in [-1, 1]",
        ));
    }
    let matrix = confusion_matrix(pairs, labels, weights, Normalize::None)?;
    let (truth, prediction) = marginal_counts(&matrix);
    let total: f64 = prediction.iter().sum();
    if total == 0.0 {
        return Ok(replacement);
    }
    let (mut observed, mut expected) = (0.0, 0.0);
    for (i, row) in matrix.iter().enumerate() {
        for (j, &count) in row.iter().enumerate() {
            let distance = i.abs_diff(j) as f64;
            let penalty = match kind {
                KappaWeights::Unweighted => f64::from(i != j),
                KappaWeights::Linear => distance,
                KappaWeights::Quadratic => distance.powi(2),
            };
            observed += count * penalty;
            expected += prediction[i] * truth[j] / total * penalty;
        }
    }
    Ok(if expected == 0.0 {
        replacement
    } else {
        1.0 - observed / expected
    })
}

pub fn matthews(pairs: TargetPairs<'_>, weights: Option<&[f64]>) -> Result<f64> {
    let matrix = confusion_matrix(pairs, None, weights, Normalize::None)?;
    let (truth, prediction) = marginal_counts(&matrix);
    let total: f64 = prediction.iter().sum();
    let trace: f64 = matrix.iter().enumerate().map(|(i, row)| row[i]).sum();
    let products: f64 = truth.iter().zip(&prediction).map(|(a, b)| a * b).sum();
    let square_sum = |values: &[f64]| values.iter().map(|x| x * x).sum::<f64>();
    let product = (total * total - square_sum(&prediction)) * (total * total - square_sum(&truth));
    Ok(if product == 0.0 {
        0.0
    } else {
        (trace * total - products) / product.sqrt()
    })
}

/// Float64 log loss. Each row can include one or more positive class indices.
pub fn log_loss(
    positive_classes: &[Vec<usize>],
    scores: &[Vec<f64>],
    normalize: bool,
    weights: Option<&[f64]>,
) -> Result<f64> {
    let width = scores.first().map_or(0, Vec::len);
    if width < 2
        || scores.len() != positive_classes.len()
        || scores
            .iter()
            .any(|row| row.len() != width || row.iter().any(|value| !(0.0..=1.0).contains(value)))
        || positive_classes
            .iter()
            .flatten()
            .any(|&label| label >= width)
    {
        return Err(MetricError::new(
            "provide probabilities in [0, 1] with matching sample rows and class columns",
        ));
    }
    let total = checked_weights(weights, scores.len())?;
    let mut loss = 0.0;
    for (i, (classes, scores)) in positive_classes.iter().zip(scores).enumerate() {
        let row_loss: f64 = classes
            .iter()
            .map(|&class| -scores[class].clamp(f64::EPSILON, 1.0 - f64::EPSILON).ln())
            .sum();
        loss += weight_at(weights, i) * row_loss;
    }
    if normalize {
        normalized(loss, total)
    } else {
        Ok(loss)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confusion_filters_unselected_labels_and_preserves_requested_order() {
        let pairs = TargetPairs::Labels(&[0, 1, 2, 2], &[2, 2, 1, 2]);
        let counts = confusion_matrix(
            pairs,
            Some(&[2, 1]),
            Some(&[1.0, 2.0, 3.0, 4.0]),
            Normalize::None,
        )
        .unwrap();
        assert_eq!(counts, [vec![4.0, 3.0], vec![2.0, 0.0]]);
        let proportions = confusion_matrix(
            pairs,
            Some(&[2, 1]),
            Some(&[1.0, 2.0, 3.0, 4.0]),
            Normalize::True,
        )
        .unwrap();
        assert_eq!(proportions, [vec![4.0 / 7.0, 3.0 / 7.0], vec![1.0, 0.0]]);
    }

    #[test]
    fn single_class_matthews_and_kappa_have_distinct_defaults() {
        let pairs = TargetPairs::Labels(&[0, 0], &[0, 0]);
        assert_eq!(matthews(pairs, None).unwrap(), 0.0);
        assert!(
            cohen_kappa(pairs, None, None, KappaWeights::Unweighted, f64::NAN)
                .unwrap()
                .is_nan()
        );
        assert_eq!(
            cohen_kappa(pairs, None, None, KappaWeights::Unweighted, -0.25).unwrap(),
            -0.25
        );
    }

    #[test]
    fn log_loss_clips_endpoints_and_respects_total_versus_mean() {
        let labels = [vec![1], vec![0]];
        let scores = [vec![1.0, 0.0], vec![0.75, 0.25]];
        let weighted = -2.0 * f64::EPSILON.ln() - 0.75_f64.ln();
        assert_eq!(
            log_loss(&labels, &scores, false, Some(&[2.0, 1.0])).unwrap(),
            weighted
        );
        assert_eq!(
            log_loss(&labels, &scores, true, Some(&[2.0, 1.0])).unwrap(),
            weighted / 3.0
        );
    }
}
