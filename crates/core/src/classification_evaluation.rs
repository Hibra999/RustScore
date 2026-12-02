//! Classification losses and dense one-vs-rest confusion counts.

use crate::{classification::Average, MetricError, Result};
use std::collections::{BTreeMap, BTreeSet};

#[path = "classification_sklearn.rs"]
pub mod sklearn;
#[path = "classification_sklearn_accuracy.rs"]
pub mod sklearn_accuracy;

#[derive(Clone, Copy)]
pub enum TargetPairs<'a> {
    Labels(&'a [i64], &'a [i64]),
    Indicators(&'a [Vec<bool>], &'a [Vec<bool>]),
}

impl TargetPairs<'_> {
    fn dimensions(self) -> Result<(usize, usize)> {
        match self {
            Self::Labels(truth, pred) if !truth.is_empty() && truth.len() == pred.len() => {
                Ok((truth.len(), 0))
            }
            Self::Labels(_, _) => Err(MetricError::new(
                "label vectors must have the same positive length",
            )),
            Self::Indicators(truth, pred) => {
                let columns = truth.first().map_or(0, Vec::len);
                if columns == 0
                    || truth.len() != pred.len()
                    || truth.iter().chain(pred).any(|row| row.len() != columns)
                {
                    return Err(MetricError::new(
                        "multilabel indicators must have the same nonempty rectangular shape",
                    ));
                }
                Ok((truth.len(), columns))
            }
        }
    }
}

pub(crate) fn checked_weights(weights: Option<&[f64]>, samples: usize) -> Result<f64> {
    let Some(weights) = weights else {
        return Ok(samples as f64);
    };
    if weights.len() != samples
        || weights.iter().any(|w| !w.is_finite())
        || weights.iter().all(|&w| w == 0.0)
    {
        return Err(MetricError::new(
            "sample weights must match the samples, be finite, and contain a nonzero value",
        ));
    }
    Ok(weights.iter().sum())
}

fn weight_at(weights: Option<&[f64]>, sample: usize) -> f64 {
    weights.map_or(1.0, |weights| weights[sample])
}

fn normalized(sum: f64, denominator: f64) -> Result<f64> {
    if denominator == 0.0 {
        return Err(MetricError::new("sample weights have zero sum"));
    }
    Ok(sum / denominator)
}

fn correct_total_weight(pairs: TargetPairs<'_>, weights: Option<&[f64]>) -> Result<(f64, f64)> {
    let (samples, _) = pairs.dimensions()?;
    let total = checked_weights(weights, samples)?;
    let correct: f64 = (0..samples)
        .filter(|&i| match pairs {
            TargetPairs::Labels(a, b) => a[i] == b[i],
            TargetPairs::Indicators(a, b) => a[i] == b[i],
        })
        .map(|i| weight_at(weights, i))
        .sum();
    Ok((correct, total))
}

/// Zero-one loss compares each complete row in multilabel mode.
pub fn zero_one_loss(
    pairs: TargetPairs<'_>,
    normalize: bool,
    weights: Option<&[f64]>,
) -> Result<f64> {
    let (correct, total) = correct_total_weight(pairs, weights)?;
    if normalize {
        Ok(1.0 - normalized(correct, total)?)
    } else {
        Ok(total - correct)
    }
}

/// Binary or Crammer–Singer hinge loss. Multiclass scores use sorted label columns.
pub fn hinge_loss(
    truth: &[i64],
    decisions: &[Vec<f64>],
    labels: Option<&[i64]>,
    weights: Option<&[f64]>,
) -> Result<f64> {
    if truth.is_empty() || truth.len() != decisions.len() {
        return Err(MetricError::new(
            "targets and decision scores must have the same positive length",
        ));
    }
    let columns: Vec<_> = labels
        .unwrap_or(truth)
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let width = if columns.len() > 2 { columns.len() } else { 1 };
    if decisions
        .iter()
        .any(|row| row.len() != width || row.iter().any(|x| !x.is_finite()))
    {
        return Err(MetricError::new(
            "use one finite binary decision or one finite score per multiclass label",
        ));
    }
    let sum_weights = checked_weights(weights, truth.len())?;
    let actual_labels: BTreeSet<_> = truth.iter().copied().collect();
    if width == 1 && actual_labels.len() > 2 {
        return Err(MetricError::new(
            "binary decision scores require at most two target classes",
        ));
    }
    let mut loss = 0.0;
    for (index, (&label, scores)) in truth.iter().zip(decisions).enumerate() {
        let margin = if width == 1 {
            let event = actual_labels.len() == 2 && actual_labels.last() == Some(&label);
            if event {
                scores[0]
            } else {
                -scores[0]
            }
        } else {
            let actual = columns
                .binary_search(&label)
                .map_err(|_| MetricError::new("labels must include every target class"))?;
            let competitor = scores
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != actual)
                .map(|(_, &score)| score)
                .fold(f64::NEG_INFINITY, f64::max);
            scores[actual] - competitor
        };
        loss += (1.0 - margin).max(0.0) * weight_at(weights, index);
    }
    normalized(loss, sum_weights)
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Confusion {
    pub total: f64,
    pub actual: f64,
    pub predicted: f64,
    pub matched: f64,
}

impl Confusion {
    fn increment(&mut self, actual: bool, predicted: bool, weight: f64) {
        self.total += weight;
        self.actual += weight * f64::from(actual);
        self.predicted += weight * f64::from(predicted);
        self.matched += weight * f64::from(actual && predicted);
    }

    fn matrix(self) -> [[f64; 2]; 2] {
        let fp = self.predicted - self.matched;
        let missed = self.actual - self.matched;
        [
            [self.total - self.matched - fp - missed, fp],
            [missed, self.matched],
        ]
    }
}

fn confusion_counts(
    pairs: TargetPairs<'_>,
    labels: Option<&[i64]>,
    samplewise: bool,
    weights: Option<&[f64]>,
) -> Result<Vec<Confusion>> {
    let (samples, columns) = pairs.dimensions()?;
    let total_weight = checked_weights(weights, samples)?;
    match pairs {
        TargetPairs::Labels(truth, pred) => {
            if samplewise {
                return Err(MetricError::new(
                    "samplewise counts require multilabel indicators",
                ));
            }
            let mut counts: BTreeMap<_, Confusion> = BTreeMap::new();
            for (i, (&actual, &predicted)) in truth.iter().zip(pred).enumerate() {
                let weight = weight_at(weights, i);
                let actual_counts = counts.entry(actual).or_default();
                actual_counts.actual += weight;
                if actual == predicted {
                    actual_counts.matched += weight;
                }
                counts.entry(predicted).or_default().predicted += weight;
            }
            let order: Vec<_> =
                labels.map_or_else(|| counts.keys().copied().collect(), <[i64]>::to_vec);
            Ok(order
                .iter()
                .map(|label| Confusion {
                    total: total_weight,
                    ..counts.get(label).copied().unwrap_or_default()
                })
                .collect())
        }
        TargetPairs::Indicators(truth, pred) => {
            let indices: Vec<_> = match labels {
                None => (0..columns).collect(),
                Some(labels) => labels
                    .iter()
                    .map(|&label| {
                        usize::try_from(label)
                            .ok()
                            .filter(|&label| label < columns)
                            .ok_or_else(|| {
                                MetricError::new(
                                    "multilabel labels must be zero-based column indices",
                                )
                            })
                    })
                    .collect::<Result<_>>()?,
            };
            let mut counts =
                vec![Confusion::default(); if samplewise { samples } else { indices.len() }];
            for (i, (actual, predicted)) in truth.iter().zip(pred).enumerate() {
                let weight = weight_at(weights, i);
                for (position, &column) in indices.iter().enumerate() {
                    counts[if samplewise { i } else { position }].increment(
                        actual[column],
                        predicted[column],
                        weight,
                    );
                }
            }
            Ok(counts)
        }
    }
}

/// Each matrix is ordered as `[[TN, FP], [FN, TP]]`.
pub fn multilabel_confusion_matrix(
    pairs: TargetPairs<'_>,
    labels: Option<&[i64]>,
    samplewise: bool,
    weights: Option<&[f64]>,
) -> Result<Vec<[[f64; 2]; 2]>> {
    Ok(confusion_counts(pairs, labels, samplewise, weights)?
        .into_iter()
        .map(Confusion::matrix)
        .collect())
}

#[derive(Clone, Copy, Debug)]
pub struct PrfScore {
    pub values: [f64; 3],
    pub support: f64,
}

pub enum PrfResult {
    PerLabel(Vec<PrfScore>),
    Averaged([f64; 3]),
}

fn prf_score(counts: Confusion, beta: f64, undefined: f64) -> PrfScore {
    let divide = |numerator: f64, denominator: f64| {
        if denominator == 0.0 {
            undefined
        } else {
            numerator / denominator
        }
    };
    let precision = divide(counts.matched, counts.predicted);
    let recall = divide(counts.matched, counts.actual);
    let f_score = if beta == 0.0 {
        precision
    } else if beta.is_infinite() {
        recall
    } else {
        let (actual, predicted) = if beta > 1.0 {
            (1.0, beta.recip().powi(2))
        } else {
            (beta.powi(2), 1.0)
        };
        divide(
            (actual + predicted) * counts.matched,
            actual * counts.actual + predicted * counts.predicted,
        )
    };
    PrfScore {
        values: [precision, recall, f_score],
        support: counts.actual,
    }
}

fn prf_average(values: &[PrfScore], average: Average, weights: Option<&[f64]>) -> [f64; 3] {
    std::array::from_fn(|index| {
        let (mut sum, mut total, mut plain_sum, mut used) = (0.0, 0.0, 0.0, 0_usize);
        for (sample, score) in values.iter().enumerate() {
            let value = score.values[index];
            if value.is_nan() {
                continue;
            }
            let weight = match average {
                Average::Weighted => score.support,
                Average::Samples => weight_at(weights, sample),
                _ => 1.0,
            };
            sum += value * weight;
            total += weight;
            plain_sum += value;
            used += 1;
        }
        if total == 0.0 {
            plain_sum / used as f64
        } else {
            sum / total
        }
    })
}

fn check_binary_event(pairs: TargetPairs<'_>, event: i64) -> Result<()> {
    let TargetPairs::Labels(truth, pred) = pairs else {
        return Err(MetricError::new(
            "binary averaging requires binary label vectors",
        ));
    };
    let observed: BTreeSet<_> = truth.iter().chain(pred).copied().collect();
    if observed.len() > 2 || (observed.len() == 2 && !observed.contains(&event)) {
        return Err(MetricError::new(
            "binary averaging requires a valid positive label for binary targets",
        ));
    }
    Ok(())
}

/// Per-label or averaged precision, recall, and F-beta, with true-label support.
pub fn precision_recall_fscore_support(
    pairs: TargetPairs<'_>,
    labels: Option<&[i64]>,
    average: Average,
    beta: f64,
    zero_division: f64,
    weights: Option<&[f64]>,
) -> Result<PrfResult> {
    if beta.is_nan() || beta < 0.0 {
        return Err(MetricError::new("beta must be nonnegative"));
    }
    if !zero_division.is_nan() && zero_division != 0.0 && zero_division != 1.0 {
        return Err(MetricError::new(
            "zero_division must be warn, zero, one, or NaN",
        ));
    }
    let event_label;
    let labels = if let Average::Binary(event) = average {
        check_binary_event(pairs, event)?;
        event_label = [event];
        Some(event_label.as_slice())
    } else {
        labels
    };
    let counts = confusion_counts(pairs, labels, average == Average::Samples, weights)?;
    if average == Average::Micro {
        let mut pooled = Confusion::default();
        for count in counts {
            pooled.actual += count.actual;
            pooled.predicted += count.predicted;
            pooled.matched += count.matched;
        }
        return Ok(PrfResult::Averaged(
            prf_score(pooled, beta, zero_division).values,
        ));
    }
    let scores: Vec<_> = counts
        .into_iter()
        .map(|counts| prf_score(counts, beta, zero_division))
        .collect();
    if average == Average::PerClass {
        Ok(PrfResult::PerLabel(scores))
    } else {
        Ok(PrfResult::Averaged(prf_average(&scores, average, weights)))
    }
}

pub struct ClassificationReport {
    pub per_label: Vec<PrfScore>,
    pub micro: PrfScore,
    pub micro_is_accuracy: bool,
    pub macro_average: PrfScore,
    pub weighted: PrfScore,
    pub samples: Option<PrfScore>,
}

/// Tabular classification report with per-label and pooled scores.
pub fn classification_report(
    pairs: TargetPairs<'_>,
    labels: Option<&[i64]>,
    zero_division: f64,
    weights: Option<&[f64]>,
) -> Result<ClassificationReport> {
    let counts = confusion_counts(pairs, labels, false, weights)?;
    if !zero_division.is_nan() && zero_division != 0.0 && zero_division != 1.0 {
        return Err(MetricError::new(
            "zero_division must be warn, zero, one, or NaN",
        ));
    }
    let micro_is_accuracy = match pairs {
        TargetPairs::Labels(truth, prediction) => labels.is_none_or(|labels| {
            let selected: BTreeSet<_> = labels.iter().collect();
            truth
                .iter()
                .chain(prediction)
                .all(|label| selected.contains(label))
        }),
        TargetPairs::Indicators(..) => false,
    };
    let mut pooled = Confusion::default();
    let per_label: Vec<_> = counts
        .into_iter()
        .map(|count| {
            pooled.actual += count.actual;
            pooled.predicted += count.predicted;
            pooled.matched += count.matched;
            prf_score(count, 1.0, zero_division)
        })
        .collect();
    let support = pooled.actual;
    let aggregate = |average, scores: &[PrfScore]| PrfScore {
        values: prf_average(scores, average, weights),
        support,
    };
    let samples = if matches!(pairs, TargetPairs::Indicators(..)) {
        let rows: Vec<_> = confusion_counts(pairs, labels, true, weights)?
            .into_iter()
            .map(|count| prf_score(count, 1.0, zero_division))
            .collect();
        Some(aggregate(Average::Samples, &rows))
    } else {
        None
    };
    Ok(ClassificationReport {
        micro: prf_score(pooled, 1.0, zero_division),
        micro_is_accuracy,
        macro_average: aggregate(Average::Macro, &per_label),
        weighted: aggregate(Average::Weighted, &per_label),
        per_label,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_subset_error_counts_each_mismatched_row_once() {
        let truth = [vec![true, true], vec![false, true], vec![false, true]];
        let pred = [vec![true, true], vec![true, false], vec![true, true]];
        let pairs = TargetPairs::Indicators(&truth, &pred);
        let weights = [1.0, 0.5, 2.0];
        assert_eq!(zero_one_loss(pairs, false, Some(&weights)).unwrap(), 2.5);
        assert!((zero_one_loss(pairs, true, Some(&weights)).unwrap() - 5.0 / 7.0).abs() < 1e-12);
        assert_eq!(
            multilabel_confusion_matrix(pairs, Some(&[1]), true, Some(&weights)).unwrap(),
            [
                [[0.0, 0.0], [0.0, 1.0]],
                [[0.0, 0.0], [0.5, 0.0]],
                [[0.0, 0.0], [0.0, 2.0]],
            ]
        );
    }

    #[test]
    fn multiclass_hinge_uses_largest_wrong_decision_and_sorted_columns() {
        let truth = [2, 0, 1];
        let decisions = [
            vec![-0.3, 0.8, 0.7],
            vec![1.0, 0.1, 0.0],
            vec![0.4, 0.3, 0.7],
        ];
        let loss =
            hinge_loss(&truth, &decisions, Some(&[1, 2, 0]), Some(&[1.0, 2.0, 1.0])).unwrap();
        assert!((loss - 0.675).abs() < 1e-12);
    }
}
