//! Confusion matrices and ROC area with the Evaluate/scikit-learn conventions.

use std::collections::{BTreeMap, BTreeSet};

use crate::probability::{RankingAverage, RankingScore};
use crate::{MetricError, Result};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Normalization {
    None,
    True,
    Pred,
    All,
}

pub enum ConfusionWeights<'a> {
    Unit,
    Counts(&'a [i64]),
    Floating(&'a [f64]),
}

pub enum ConfusionMatrix {
    Counts(Vec<Vec<i64>>),
    Floating(Vec<Vec<f64>>),
}

fn validate_weights(weights: Option<&[f64]>, samples: usize) -> Result<()> {
    if weights.is_some_and(|weights| {
        weights.len() != samples || weights.iter().any(|weight| !weight.is_finite())
    }) {
        return Err(MetricError::new(
            "sample_weight must match the samples and be finite",
        ));
    }
    Ok(())
}

pub fn confusion_matrix(
    truth: &[i64],
    predictions: &[i64],
    labels: Option<&[i64]>,
    weights: ConfusionWeights<'_>,
    normalization: Normalization,
) -> Result<ConfusionMatrix> {
    if truth.is_empty()
        || truth.len() != predictions.len()
        || matches!(weights, ConfusionWeights::Counts(weights) if weights.len() != truth.len())
    {
        return Err(MetricError::new(
            "truth, predictions, and sample_weight must have the same nonzero length",
        ));
    }
    match weights {
        ConfusionWeights::Floating(weights) => {
            crate::classification_evaluation::checked_weights(Some(weights), truth.len())?;
        }
        ConfusionWeights::Counts(weights) if weights.iter().all(|&weight| weight == 0) => {
            return Err(MetricError::new(
                "sample_weight must contain at least one nonzero number",
            ));
        }
        _ => {}
    }

    let inferred: Vec<_>;
    let labels = match labels {
        Some([]) => return Err(MetricError::new("labels must contain at least one class")),
        Some(labels) => labels,
        None => {
            inferred = truth
                .iter()
                .chain(predictions)
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            &inferred
        }
    };
    let positions: BTreeMap<_, _> = labels
        .iter()
        .enumerate()
        .map(|(index, &label)| (label, index))
        .collect();
    if !truth.iter().any(|label| positions.contains_key(label)) {
        return Err(MetricError::new(
            "at least one of labels must appear in truth",
        ));
    }

    let size = labels.len();
    let cells =
        truth
            .iter()
            .zip(predictions)
            .enumerate()
            .filter_map(|(sample, (actual, predicted))| {
                Some((sample, *positions.get(actual)?, *positions.get(predicted)?))
            });
    let matrix = match weights {
        ConfusionWeights::Floating(weights) => {
            let mut counts = vec![vec![0.0; size]; size];
            for (sample, actual, predicted) in cells {
                counts[actual][predicted] += weights[sample];
            }
            normalize(counts, normalization, 0.0, |count| count, |a, b| a + b)
        }
        weights => {
            let mut counts = vec![vec![0_i64; size]; size];
            for (sample, actual, predicted) in cells {
                let weight = match weights {
                    ConfusionWeights::Counts(weights) => weights[sample],
                    _ => 1,
                };
                counts[actual][predicted] = counts[actual][predicted].wrapping_add(weight);
            }
            if normalization == Normalization::None {
                return Ok(ConfusionMatrix::Counts(counts));
            }
            normalize(
                counts,
                normalization,
                0,
                |count| count as f64,
                i64::wrapping_add,
            )
        }
    };
    Ok(ConfusionMatrix::Floating(matrix))
}

fn normalize<T: Copy>(
    matrix: Vec<Vec<T>>,
    normalization: Normalization,
    zero: T,
    to_float: impl Fn(T) -> f64,
    add: impl Fn(T, T) -> T,
) -> Vec<Vec<f64>> {
    let totals: Vec<f64> = match normalization {
        Normalization::None => vec![1.0],
        Normalization::True => matrix
            .iter()
            .map(|row| to_float(row.iter().copied().fold(zero, &add)))
            .collect(),
        Normalization::Pred => (0..matrix.len())
            .map(|j| to_float(matrix.iter().map(|row| row[j]).fold(zero, &add)))
            .collect(),
        Normalization::All => vec![to_float(matrix.iter().flatten().copied().fold(zero, &add))],
    };
    matrix
        .into_iter()
        .enumerate()
        .map(|(i, row)| {
            row.into_iter()
                .enumerate()
                .map(|(j, count)| {
                    let denominator = match normalization {
                        Normalization::True => totals[i],
                        Normalization::Pred => totals[j],
                        _ => totals[0],
                    };
                    let value = to_float(count) / denominator;
                    if value.is_nan() {
                        0.0
                    } else {
                        value.clamp(f64::MIN, f64::MAX)
                    }
                })
                .collect()
        })
        .collect()
}

fn weight_at(weights: Option<&[f64]>, index: usize) -> f64 {
    weights.map_or(1.0, |weights| weights[index])
}

fn binary(truth: &[i64], scores: &[f64], weights: Option<&[f64]>, max_fpr: f64) -> Result<f64> {
    let Some(&first) = truth.first() else {
        return Err(MetricError::new("ROC AUC requires at least one sample"));
    };
    if truth.iter().all(|&label| label == first) {
        return Ok(f64::NAN);
    }
    if !truth.contains(&1) || truth.iter().any(|label| !(-1..=1).contains(label)) {
        return Err(MetricError::new(
            "a nonconstant label indicator must use 0/1 or -1/1",
        ));
    }

    let mut samples: Vec<_> = scores
        .iter()
        .enumerate()
        .filter_map(|(i, &score)| {
            let weight = weight_at(weights, i);
            (weight != 0.0).then_some((score, truth[i] == 1, weight))
        })
        .collect();
    if samples.is_empty() {
        return Err(MetricError::new(
            "ROC AUC needs at least one nonzero sample weight",
        ));
    }
    samples.sort_by(|a, b| b.0.partial_cmp(&a.0).expect("scores checked finite"));

    // Group every observation tied at the same threshold before drawing a segment.
    let mut points = Vec::with_capacity(samples.len() + 1);
    points.push((0.0, 0.0));
    let (mut fp, mut tp) = (0.0, 0.0);
    for (index, &(score, positive, weight)) in samples.iter().enumerate() {
        if positive {
            tp += weight;
        } else {
            fp += weight;
        }
        if samples.get(index + 1).is_none_or(|next| next.0 != score) {
            points.push((fp, tp));
        }
    }
    if fp <= 0.0 {
        if max_fpr < 1.0 {
            return Err(MetricError::new(
                "partial ROC AUC requires positive negative-class weight",
            ));
        }
        return Ok(f64::NAN);
    }
    // Remove collinear interior points before selecting the partial curve, including
    // the signed-weight case where the threshold sequence can go backwards.
    let mut curve = vec![points[0], points[1]];
    for triplet in points[1..].windows(3) {
        let [a, b, c] = [triplet[0], triplet[1], triplet[2]];
        if (c.0 - b.0) != (b.0 - a.0) || (c.1 - b.1) != (b.1 - a.1) {
            curve.push(b);
        }
    }
    if points.len() > 2 {
        curve.push((fp, tp));
    }
    for (x, y) in &mut curve {
        *x /= fp;
        *y = if tp <= 0.0 { f64::NAN } else { *y / tp };
    }

    if max_fpr < 1.0 {
        let (mut low, mut high) = (0, curve.len());
        while low < high {
            let middle = low + (high - low) / 2;
            if curve[middle].0 <= max_fpr {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        if low == 0 || low == curve.len() {
            return Err(MetricError::new(
                "partial ROC AUC cannot interpolate at max_fpr",
            ));
        }
        let (x, y) = curve[low - 1];
        let (next_x, next_y) = curve[low];
        let y_at_cap = if max_fpr == x {
            y
        } else {
            y + (next_y - y) * (max_fpr - x) / (next_x - x)
        };
        curve.truncate(low);
        curve.push((max_fpr, y_at_cap));
    }

    if curve.windows(2).any(|pair| pair[1].0 < pair[0].0) {
        return Err(MetricError::new(
            "ROC false-positive rates must be monotonic",
        ));
    }
    let area = curve
        .windows(2)
        .map(|pair| (pair[1].0 - pair[0].0) * (pair[0].1 + pair[1].1) / 2.0)
        .sum::<f64>();
    if max_fpr == 1.0 {
        return Ok(area);
    }
    let baseline = max_fpr * max_fpr / 2.0;
    Ok(0.5 * (1.0 + (area - baseline) / (max_fpr - baseline)))
}

fn validate_auc(samples: usize, weights: Option<&[f64]>, max_fpr: f64) -> Result<()> {
    validate_weights(weights, samples)?;
    if samples == 0 || !(0.0 < max_fpr && max_fpr <= 1.0) {
        return Err(MetricError::new(
            "ROC AUC requires samples and max_fpr in (0, 1]",
        ));
    }
    Ok(())
}

pub fn binary_roc_auc(
    truth: &[i64],
    scores: &[f64],
    weights: Option<&[f64]>,
    max_fpr: f64,
) -> Result<f64> {
    validate_auc(truth.len(), weights, max_fpr)?;
    if truth.len() != scores.len() || scores.iter().any(|score| !score.is_finite()) {
        return Err(MetricError::new(
            "truth and finite scores must have matching lengths",
        ));
    }
    let positive = truth.iter().max();
    let labels: Vec<_> = truth
        .iter()
        .map(|label| i64::from(Some(label) == positive))
        .collect();
    binary(&labels, scores, weights, max_fpr)
}

fn weighted_average(scores: &[(f64, f64)]) -> Result<f64> {
    if scores.is_empty() {
        return Ok(f64::NAN);
    }
    let denominator: f64 = scores.iter().map(|&(_, weight)| weight).sum();
    if denominator == 0.0 {
        return Err(MetricError::new("average weights have zero sum"));
    }
    let numerator: f64 = scores
        .iter()
        .filter(|&&(_, weight)| weight != 0.0)
        .map(|&(score, weight)| score * weight)
        .sum();
    Ok(numerator / denominator)
}

fn validate_matrix(scores: &[Vec<f64>], samples: usize, columns: usize) -> Result<()> {
    if scores.len() != samples
        || columns < 2
        || scores
            .iter()
            .any(|row| row.len() != columns || row.iter().any(|score| !score.is_finite()))
    {
        return Err(MetricError::new(
            "ROC AUC requires a matching rectangular matrix of finite scores",
        ));
    }
    Ok(())
}

pub fn multilabel_roc_auc(
    truth: &[Vec<i64>],
    scores: &[Vec<f64>],
    weights: Option<&[f64]>,
    max_fpr: f64,
    average: RankingAverage,
) -> Result<RankingScore> {
    validate_auc(truth.len(), weights, max_fpr)?;
    let columns = truth.first().map_or(0, Vec::len);
    validate_matrix(scores, truth.len(), columns)?;
    if truth.iter().any(|row| row.len() != columns)
        || truth
            .iter()
            .flatten()
            .copied()
            .collect::<BTreeSet<_>>()
            .len()
            > 2
    {
        return Err(MetricError::new(
            "ROC AUC requires a rectangular label indicator matrix",
        ));
    }
    if average == RankingAverage::Micro {
        let truth: Vec<_> = truth.iter().flatten().copied().collect();
        let scores: Vec<_> = scores.iter().flatten().copied().collect();
        let weights = weights.map(|weights| {
            weights
                .iter()
                .flat_map(|&weight| std::iter::repeat_n(weight, columns))
                .collect::<Vec<_>>()
        });
        return binary(&truth, &scores, weights.as_deref(), max_fpr).map(RankingScore::Scalar);
    }
    if average == RankingAverage::Samples {
        let individual = truth
            .iter()
            .zip(scores)
            .enumerate()
            .map(|(i, (truth, scores))| {
                Ok((binary(truth, scores, None, max_fpr)?, weight_at(weights, i)))
            })
            .collect::<Result<Vec<_>>>()?;
        return weighted_average(&individual).map(RankingScore::Scalar);
    }

    let supports: Vec<f64> = (0..columns)
        .map(|column| {
            truth
                .iter()
                .enumerate()
                .map(|(i, row)| weight_at(weights, i) * row[column] as f64)
                .sum()
        })
        .collect();
    if average == RankingAverage::Weighted && supports.iter().sum::<f64>().abs() <= 1e-8 {
        return Ok(RankingScore::Scalar(0.0));
    }
    let mut target = Vec::with_capacity(truth.len());
    let mut prediction = Vec::with_capacity(truth.len());
    let mut individual = Vec::with_capacity(columns);
    for (column, support) in supports.into_iter().enumerate() {
        target.clear();
        prediction.clear();
        target.extend(truth.iter().map(|row| row[column]));
        prediction.extend(scores.iter().map(|row| row[column]));
        let score = binary(&target, &prediction, weights, max_fpr)?;
        let weight = if average == RankingAverage::Weighted {
            support
        } else {
            1.0
        };
        individual.push((score, weight));
    }
    if average == RankingAverage::PerLabel {
        return Ok(RankingScore::PerLabel(
            individual.into_iter().map(|(score, _)| score).collect(),
        ));
    }
    weighted_average(&individual).map(RankingScore::Scalar)
}

pub fn multiclass_roc_auc(
    truth: &[i64],
    scores: &[Vec<f64>],
    weights: Option<&[f64]>,
    labels: Option<&[i64]>,
    average: RankingAverage,
    one_vs_one: bool,
) -> Result<RankingScore> {
    validate_auc(truth.len(), weights, 1.0)?;
    let observed: Vec<_> = truth
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let labels = labels.unwrap_or(&observed);
    validate_matrix(scores, truth.len(), labels.len())?;
    if labels.windows(2).any(|pair| pair[0] >= pair[1])
        || observed
            .iter()
            .any(|label| labels.binary_search(label).is_err())
    {
        return Err(MetricError::new(
            "labels must be unique, ordered, and include every observed class",
        ));
    }
    if scores.iter().any(|row| {
        let sum: f64 = row.iter().sum();
        (sum - 1.0).abs() > 1e-8 + 1e-5 * sum.abs()
    }) {
        return Err(MetricError::new(
            "multiclass scores must sum to one per sample",
        ));
    }
    if average == RankingAverage::Samples {
        return Err(MetricError::new(
            "multiclass ROC AUC does not support samples averaging",
        ));
    }
    if !one_vs_one {
        let indicator = truth
            .iter()
            .map(|actual| {
                labels
                    .iter()
                    .map(|label| i64::from(label == actual))
                    .collect()
            })
            .collect::<Vec<_>>();
        return multilabel_roc_auc(&indicator, scores, weights, 1.0, average);
    }
    if weights.is_some() || !matches!(average, RankingAverage::Macro | RankingAverage::Weighted) {
        return Err(MetricError::new(
            "one-vs-one ROC AUC requires macro or weighted averaging and no sample_weight",
        ));
    }
    let by_class = observed
        .iter()
        .map(|label| {
            labels
                .binary_search(label)
                .expect("observed labels checked")
        })
        .collect::<Vec<_>>();
    let mut individual = Vec::new();
    for (a_index, (&a, &a_column)) in observed.iter().zip(&by_class).enumerate() {
        for (&b, &b_column) in observed.iter().zip(&by_class).skip(a_index + 1) {
            let mut target_a = Vec::new();
            let mut target_b = Vec::new();
            let mut scores_a = Vec::new();
            let mut scores_b = Vec::new();
            for (&label, row) in truth.iter().zip(scores) {
                if label == a || label == b {
                    target_a.push(i64::from(label == a));
                    target_b.push(i64::from(label == b));
                    scores_a.push(row[a_column]);
                    scores_b.push(row[b_column]);
                }
            }
            let score = (binary(&target_a, &scores_a, None, 1.0)?
                + binary(&target_b, &scores_b, None, 1.0)?)
                / 2.0;
            let weight = if average == RankingAverage::Weighted {
                target_a.len() as f64
            } else {
                1.0
            };
            individual.push((score, weight));
        }
    }
    weighted_average(&individual).map(RankingScore::Scalar)
}
