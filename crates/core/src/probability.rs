//! Probability losses and metrics based on ranked binary decisions.

use crate::classification::validate_weights;
use crate::{MetricError, Result};

/// Area under the ROC curve or non-interpolated average precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankedMetric {
    RocAuc,
    AveragePrecision,
}

/// Aggregation over columns of one-vs-rest or multilabel scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankingAverage {
    Micro,
    Macro,
    Weighted,
    Samples,
    PerLabel,
}

#[derive(Debug, PartialEq)]
pub enum RankingScore {
    Scalar(f64),
    PerLabel(Vec<f64>),
}

/// Full ROC curve, starting at (0, 0) with an infinite threshold.
#[derive(Debug, PartialEq)]
pub struct RocCurve {
    pub false_positive_rate: Vec<f64>,
    pub true_positive_rate: Vec<f64>,
    pub thresholds: Vec<f64>,
}

/// Full precision-recall curve with ascending thresholds and a final (1, 0) point.
#[derive(Debug, PartialEq)]
pub struct PrecisionRecallCurve {
    pub precision: Vec<f64>,
    pub recall: Vec<f64>,
    pub thresholds: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Weights<'a> {
    values: Option<&'a [f64]>,
    total: f64,
}

impl<'a> Weights<'a> {
    fn new(samples: usize, values: Option<&'a [f64]>) -> Result<Self> {
        if samples == 0 {
            return Err(MetricError::new("at least one sample is required"));
        }
        let total = match values {
            Some(weights) => validate_weights(weights, samples)?,
            None => samples as f64,
        };
        Ok(Self { values, total })
    }

    fn at(self, index: usize) -> f64 {
        self.values.map_or(1.0, |values| values[index])
    }
}

/// Weighted mean squared error of binary positive probabilities.
pub fn brier_score_loss(
    y_true: &[bool],
    probabilities: &[f64],
    sample_weights: Option<&[f64]>,
    scale_by_half: bool,
) -> Result<f64> {
    if y_true.len() != probabilities.len() || probabilities.iter().any(|p| !(0.0..=1.0).contains(p))
    {
        return Err(MetricError::new(
            "binary probabilities must match the target length and lie in [0, 1]",
        ));
    }
    let weights = Weights::new(y_true.len(), sample_weights)?;
    let scale = if scale_by_half { 1.0 } else { 2.0 };
    Ok(y_true
        .iter()
        .zip(probabilities)
        .enumerate()
        .map(|(i, (&truth, &probability))| {
            let value = f64::from(u8::from(truth));
            (weights.at(i) / weights.total) * scale * (value - probability).powi(2)
        })
        .sum())
}

/// Weighted mean of row-wise squared distances from the true one-hot vectors.
/// Without an explicit scale, halve the total only for two probability columns.
pub fn multiclass_brier_score_loss(
    y_true: &[usize],
    probabilities: &[Vec<f64>],
    sample_weights: Option<&[f64]>,
    scale_by_half: Option<bool>,
) -> Result<f64> {
    let columns = probabilities.first().map_or(0, Vec::len);
    if columns < 2
        || y_true.len() != probabilities.len()
        || y_true.iter().any(|&label| label >= columns)
        || probabilities.iter().any(|row| {
            row.len() != columns
                || row.iter().any(|p| !(0.0..=1.0).contains(p))
                || (row.iter().sum::<f64>() - 1.0).abs() > 1e-6
        })
    {
        return Err(MetricError::new(
            "probability rows must match the targets, have one column per class, and sum to one",
        ));
    }
    let weights = Weights::new(y_true.len(), sample_weights)?;
    let scale = if scale_by_half.unwrap_or(columns == 2) {
        0.5
    } else {
        1.0
    };
    Ok(y_true
        .iter()
        .zip(probabilities)
        .enumerate()
        .map(|(index, (&label, row))| {
            let loss = row
                .iter()
                .enumerate()
                .map(|(column, &probability)| {
                    (f64::from(u8::from(column == label)) - probability).powi(2)
                })
                .sum::<f64>();
            (weights.at(index) / weights.total) * scale * loss
        })
        .sum())
}

#[derive(Clone, Copy)]
struct Threshold {
    score: f64,
    tp: f64,
    fp: f64,
}

fn thresholds(
    y_true: &[bool],
    scores: &[f64],
    sample_weights: Option<&[f64]>,
) -> Result<Vec<Threshold>> {
    if y_true.len() != scores.len() || scores.iter().any(|score| !score.is_finite()) {
        return Err(MetricError::new(
            "scores must be finite and match the target length",
        ));
    }
    let weights = Weights::new(y_true.len(), sample_weights)?;
    let mut samples: Vec<_> = scores
        .iter()
        .zip(y_true)
        .enumerate()
        .filter_map(|(index, (&score, &truth))| {
            let weight = weights.at(index);
            (weight > 0.0).then_some((score, truth, weight))
        })
        .collect();
    samples.sort_by(|left, right| right.0.partial_cmp(&left.0).expect("scores are finite"));

    let mut points: Vec<Threshold> = Vec::new();
    let (mut tp, mut fp) = (0.0, 0.0);
    for (score, truth, weight) in samples {
        if truth {
            tp += weight;
        } else {
            fp += weight;
        }
        let score = if score == 0.0 { 0.0 } else { score };
        let point = Threshold { score, tp, fp };
        if let Some(previous) = points.last_mut().filter(|previous| previous.score == score) {
            *previous = point;
        } else {
            points.push(point);
        }
    }
    Ok(points)
}

fn final_counts(points: &[Threshold]) -> (f64, f64) {
    let end = points.last().expect("a positive weight exists");
    (end.tp, end.fp)
}

fn roc_counts(points: &[Threshold]) -> Result<(f64, f64)> {
    let (positives, negatives) = final_counts(points);
    if positives == 0.0 || negatives == 0.0 {
        return Err(MetricError::new(
            "ROC requires positive weight for both target classes",
        ));
    }
    Ok((positives, negatives))
}

fn precision(point: Threshold) -> f64 {
    if point.fp > point.tp {
        let ratio = point.tp / point.fp;
        ratio / (1.0 + ratio)
    } else {
        1.0 / (1.0 + point.fp / point.tp)
    }
}

/// Area under the binary ROC curve. Equal scores count as half-concordant.
pub fn roc_auc_score(
    y_true: &[bool],
    scores: &[f64],
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    let points = thresholds(y_true, scores, sample_weights)?;
    let (positives, negatives) = roc_counts(&points)?;
    let (mut previous_tp, mut previous_fp, mut area) = (0.0, 0.0, 0.0);
    for point in points {
        let tpr = point.tp / positives;
        let delta = (point.fp - previous_fp) / negatives;
        area += delta * (previous_tp + tpr) / 2.0;
        previous_tp = tpr;
        previous_fp = point.fp;
    }
    Ok(area.clamp(0.0, 1.0))
}

/// Binary average precision. Each increase in recall is weighted by the new precision.
pub fn average_precision_score(
    y_true: &[bool],
    scores: &[f64],
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    let points = thresholds(y_true, scores, sample_weights)?;
    let (positives, _) = final_counts(&points);
    if positives == 0.0 {
        return Ok(0.0);
    }
    let (mut previous, mut area) = (0.0, 0.0);
    for point in points {
        area += (point.tp - previous) / positives * precision(point);
        previous = point.tp;
    }
    Ok(area.clamp(0.0, 1.0))
}

/// False-positive and true-positive rates at every distinct threshold in descending order.
pub fn roc_curve(
    y_true: &[bool],
    scores: &[f64],
    sample_weights: Option<&[f64]>,
) -> Result<RocCurve> {
    let points = thresholds(y_true, scores, sample_weights)?;
    let (positives, negatives) = roc_counts(&points)?;
    let mut curve = RocCurve {
        false_positive_rate: vec![0.0],
        true_positive_rate: vec![0.0],
        thresholds: vec![f64::INFINITY],
    };
    for point in points {
        curve.false_positive_rate.push(point.fp / negatives);
        curve.true_positive_rate.push(point.tp / positives);
        curve.thresholds.push(point.score);
    }
    Ok(curve)
}

/// Precision and recall at every distinct threshold in ascending order.
pub fn precision_recall_curve(
    y_true: &[bool],
    scores: &[f64],
    sample_weights: Option<&[f64]>,
) -> Result<PrecisionRecallCurve> {
    let points = thresholds(y_true, scores, sample_weights)?;
    let (positives, _) = final_counts(&points);
    let mut curve = PrecisionRecallCurve {
        precision: Vec::new(),
        recall: Vec::new(),
        thresholds: Vec::new(),
    };
    for point in points.into_iter().rev() {
        curve.precision.push(precision(point));
        curve.recall.push(if positives == 0.0 {
            1.0
        } else {
            point.tp / positives
        });
        curve.thresholds.push(point.score);
    }
    curve.precision.push(1.0);
    curve.recall.push(0.0);
    Ok(curve)
}

/// Evaluate one-vs-rest or multilabel ranking scores by column or by sample.
pub fn ranked_score(
    metric: RankedMetric,
    y_true: &[Vec<bool>],
    scores: &[Vec<f64>],
    sample_weights: Option<&[f64]>,
    average: RankingAverage,
) -> Result<RankingScore> {
    let columns = y_true.first().map_or(0, Vec::len);
    if columns == 0
        || y_true.len() != scores.len()
        || y_true.iter().any(|row| row.len() != columns)
        || scores
            .iter()
            .any(|row| row.len() != columns || row.iter().any(|score| !score.is_finite()))
    {
        return Err(MetricError::new(
            "indicator and score matrices must be rectangular and have the same nonempty shape",
        ));
    }
    let weights = Weights::new(y_true.len(), sample_weights)?;
    let evaluate = match metric {
        RankedMetric::RocAuc => roc_auc_score,
        RankedMetric::AveragePrecision => average_precision_score,
    };
    if average == RankingAverage::Micro {
        let targets: Vec<_> = y_true.iter().flatten().copied().collect();
        let scores: Vec<_> = scores.iter().flatten().copied().collect();
        let weights = sample_weights.map(|weights| {
            weights
                .iter()
                .flat_map(|&weight| std::iter::repeat_n(weight / columns as f64, columns))
                .collect::<Vec<_>>()
        });
        return Ok(RankingScore::Scalar(evaluate(
            &targets,
            &scores,
            weights.as_deref(),
        )?));
    }
    if average == RankingAverage::Samples {
        let mut score = 0.0;
        for (index, (truth, prediction)) in y_true.iter().zip(scores).enumerate() {
            let weight = weights.at(index);
            if weight > 0.0 {
                score += (weight / weights.total) * evaluate(truth, prediction, None)?;
            }
        }
        return Ok(RankingScore::Scalar(score));
    }

    let mut by_label = Vec::with_capacity(columns);
    let (mut weighted, mut total_support) = (0.0, 0.0);
    let mut target = Vec::with_capacity(y_true.len());
    let mut prediction = Vec::with_capacity(y_true.len());
    for column in 0..columns {
        target.clear();
        target.extend(y_true.iter().map(|row| row[column]));
        let support: f64 = target
            .iter()
            .enumerate()
            .filter_map(|(index, &present)| present.then_some(weights.at(index) / weights.total))
            .sum();
        if average == RankingAverage::Weighted && support == 0.0 {
            continue;
        }
        prediction.clear();
        prediction.extend(scores.iter().map(|row| row[column]));
        let score = evaluate(&target, &prediction, sample_weights)?;
        by_label.push(score);
        weighted += support * score;
        total_support += support;
    }
    Ok(match average {
        RankingAverage::Macro => {
            RankingScore::Scalar(by_label.iter().map(|score| score / columns as f64).sum())
        }
        RankingAverage::Weighted if total_support > 0.0 => {
            RankingScore::Scalar(weighted / total_support)
        }
        RankingAverage::Weighted if metric == RankedMetric::AveragePrecision => {
            RankingScore::Scalar(0.0)
        }
        RankingAverage::Weighted => {
            return Err(MetricError::new("ROC requires at least one positive label"))
        }
        RankingAverage::PerLabel => RankingScore::PerLabel(by_label),
        _ => unreachable!("micro and samples are handled before per-label evaluation"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn weighted_binary_metrics_group_equal_scores() {
        let truth = [false, true, false, true];
        let scores = [0.5, 0.5, 0.1, 0.9];
        let weights = Some(&[2.0, 1.0, 3.0, 4.0][..]);
        close(
            brier_score_loss(&truth, &scores, weights, true).unwrap(),
            0.082,
        );
        close(
            brier_score_loss(&truth, &scores, weights, false).unwrap(),
            0.164,
        );
        close(roc_auc_score(&truth, &scores, weights).unwrap(), 0.96);
        close(
            average_precision_score(&truth, &scores, weights).unwrap(),
            0.8 + 0.2 * (5.0 / 7.0),
        );
        let roc = roc_curve(&truth, &scores, weights).unwrap();
        assert_eq!(roc.thresholds, vec![f64::INFINITY, 0.9, 0.5, 0.1]);
        assert_eq!(roc.true_positive_rate, vec![0.0, 0.8, 1.0, 1.0]);
        assert_eq!(roc.false_positive_rate, vec![0.0, 0.0, 0.4, 1.0]);
        let pr = precision_recall_curve(&truth, &scores, weights).unwrap();
        assert_eq!(pr.thresholds, vec![0.1, 0.5, 0.9]);
        assert_eq!(pr.recall, vec![1.0, 1.0, 0.8, 0.0]);
        for (actual, expected) in pr.precision.into_iter().zip([0.5, 5.0 / 7.0, 1.0, 1.0]) {
            close(actual, expected);
        }
    }

    #[test]
    fn auc_matches_weighted_pair_concordance() {
        let weights = [1.0, 2.0, 0.0, 6.0];
        for labels in 1..15 {
            let truth: [bool; 4] = std::array::from_fn(|index| labels & (1 << index) != 0);
            for ordering in 0..81 {
                let scores: [f64; 4] =
                    std::array::from_fn(|index| (ordering / 3_i32.pow(index as u32) % 3) as f64);
                let (mut pair_credit, mut pair_mass) = (0.0, 0.0);
                for positive in 0..truth.len() {
                    for negative in 0..truth.len() {
                        if truth[positive] && !truth[negative] {
                            let weight = weights[positive] * weights[negative];
                            pair_mass += weight;
                            if scores[positive] == scores[negative] {
                                pair_credit += 0.5 * weight;
                            } else if scores[positive] > scores[negative] {
                                pair_credit += weight;
                            }
                        }
                    }
                }
                let auc = roc_auc_score(&truth, &scores, Some(&weights));
                if pair_mass == 0.0 {
                    assert!(auc.is_err());
                } else {
                    close(auc.unwrap(), pair_credit / pair_mass);
                }
            }
        }
    }

    #[test]
    fn matrix_rankings_and_brier_use_the_correct_axes() {
        let truth = vec![vec![true, false], vec![false, true], vec![true, false]];
        let scores = vec![vec![0.9, 0.1], vec![0.8, 0.7], vec![0.2, 0.6]];
        let result = ranked_score(
            RankedMetric::RocAuc,
            &truth,
            &scores,
            None,
            RankingAverage::PerLabel,
        )
        .unwrap();
        assert_eq!(result, RankingScore::PerLabel(vec![0.5, 1.0]));
        let result = ranked_score(
            RankedMetric::RocAuc,
            &truth,
            &scores,
            None,
            RankingAverage::Weighted,
        )
        .unwrap();
        assert_eq!(result, RankingScore::Scalar(2.0 / 3.0));
        let result = ranked_score(
            RankedMetric::AveragePrecision,
            &truth,
            &scores,
            None,
            RankingAverage::Samples,
        )
        .unwrap();
        let RankingScore::Scalar(result) = result else {
            panic!("expected scalar")
        };
        close(result, 2.0 / 3.0);
        close(
            multiclass_brier_score_loss(
                &[0, 2],
                &[vec![0.8, 0.1, 0.1], vec![0.2, 0.2, 0.6]],
                None,
                None,
            )
            .unwrap(),
            0.15,
        );
    }

    #[test]
    fn degenerate_and_zero_weight_samples_are_defined() {
        assert!(roc_curve(&[true, false], &[0.5, 0.1], Some(&[1.0, 0.0])).is_err());
        assert!(roc_auc_score(&[true, false], &[f64::NAN, 0.1], None).is_err());
        assert!(average_precision_score(&[true], &[0.1], None).unwrap() == 1.0);
        assert!(average_precision_score(&[false], &[0.1], None).unwrap() == 0.0);
        let roc = roc_curve(
            &[true, false, true],
            &[-0.0, 0.0, 0.7],
            Some(&[1.0, 1.0, 0.0]),
        )
        .unwrap();
        assert_eq!(roc.thresholds, vec![f64::INFINITY, 0.0]);
        assert_eq!(
            roc_auc_score(&[true, false], &[-0.0, 0.0], None).unwrap(),
            0.5
        );
        assert!(brier_score_loss(&[true], &[1.1], None, true).is_err());
    }
}
