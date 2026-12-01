//! Metrics for class labels and classifier scores.

use crate::{MetricError, Result};
use std::collections::BTreeMap;

mod ranking;

pub use ranking::{
    coverage_error, expected_calibration_error, label_ranking_average_precision_score,
    label_ranking_loss,
};

/// Aggregation of per-class statistics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Average {
    Binary(i64),
    Micro,
    Macro,
    Weighted,
    Samples,
    PerClass,
}

/// A scalar estimate or scores indexed by sorted class label.
#[derive(Debug, PartialEq)]
pub enum Score {
    Scalar(f64),
    PerClass(Vec<(i64, f64)>),
}

/// Disagreement weighting in Cohen's kappa. Ordered weights use sorted labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KappaWeights {
    Unweighted,
    Linear,
    Quadratic,
}

/// Rows are actual labels, columns predicted labels, both in `labels` order.
#[derive(Debug, PartialEq, Eq)]
pub struct ConfusionMatrix {
    pub labels: Vec<i64>,
    pub counts: Vec<Vec<usize>>,
}

#[derive(Clone, Copy, Default)]
struct ClassCounts {
    correct: f64,
    actual: f64,
    predicted: f64,
}

impl ClassCounts {
    fn add(&mut self, other: Self) {
        self.correct += other.correct;
        self.actual += other.actual;
        self.predicted += other.predicted;
    }
}

/// Scores defined by the number of true, predicted, and correctly predicted positives.
#[derive(Clone, Copy, Debug)]
pub enum LabelMetric {
    Precision,
    Recall,
    Fbeta(f64),
    Jaccard,
}

impl LabelMetric {
    fn calculation(self, zero_division: f64) -> Result<impl Fn(ClassCounts) -> f64> {
        if !zero_division.is_finite() {
            return Err(MetricError::new("zero division fallback must be finite"));
        }
        let (recall_weight, precision_weight) = match self {
            Self::Fbeta(beta) if !beta.is_finite() || beta <= 0.0 => {
                return Err(MetricError::new("beta must be finite and positive"));
            }
            Self::Fbeta(beta) if beta > 1.0 => (1.0, beta.recip().powi(2)),
            Self::Fbeta(beta) => (beta.powi(2), 1.0),
            _ => (1.0, 1.0),
        };
        Ok(move |class: ClassCounts| match self {
            Self::Precision => ratio(class.correct, class.predicted, zero_division),
            Self::Recall => ratio(class.correct, class.actual, zero_division),
            Self::Fbeta(_) => ratio(
                (recall_weight + precision_weight) * class.correct,
                recall_weight * class.actual + precision_weight * class.predicted,
                zero_division,
            ),
            Self::Jaccard => ratio(
                class.correct,
                class.actual + class.predicted - class.correct,
                zero_division,
            ),
        })
    }
}

/// Reusable class frequencies for classification metrics with optional sample weights.
pub struct Classification {
    classes: BTreeMap<i64, ClassCounts>,
    total_weight: f64,
    correct_weight: f64,
}

fn validate_pairs(y_true: &[i64], y_pred: &[i64]) -> Result<()> {
    if y_true.is_empty() || y_true.len() != y_pred.len() {
        return Err(MetricError::new(
            "targets and predictions must have the same nonzero length",
        ));
    }
    Ok(())
}

pub(crate) fn validate_weights(weights: &[f64], length: usize) -> Result<f64> {
    if weights.len() != length
        || weights
            .iter()
            .any(|&weight| !weight.is_finite() || weight < 0.0)
    {
        return Err(MetricError::new(
            "sample weights must match the number of samples and be finite and nonnegative",
        ));
    }
    let total = weights.iter().sum::<f64>();
    if total <= 0.0 || !total.is_finite() {
        return Err(MetricError::new(
            "sample weights must have a finite positive sum",
        ));
    }
    Ok(total)
}

fn ratio(numerator: f64, denominator: f64, zero_division: f64) -> f64 {
    if denominator > 0.0 {
        numerator / denominator
    } else {
        zero_division
    }
}

impl Classification {
    /// Count class frequencies and optionally weight observations.
    pub fn new(y_true: &[i64], y_pred: &[i64], sample_weights: Option<&[f64]>) -> Result<Self> {
        validate_pairs(y_true, y_pred)?;
        let total_weight = match sample_weights {
            Some(weights) => validate_weights(weights, y_true.len())?,
            None => y_true.len() as f64,
        };
        let mut classes: BTreeMap<i64, ClassCounts> = BTreeMap::new();
        let mut correct_weight = 0.0;
        for (index, (&actual, &predicted)) in y_true.iter().zip(y_pred).enumerate() {
            let weight = sample_weights.map_or(1.0, |weights| weights[index]);
            let actual_counts = classes.entry(actual).or_default();
            actual_counts.actual += weight;
            if actual == predicted {
                correct_weight += weight;
                actual_counts.correct += weight;
            }
            classes.entry(predicted).or_default().predicted += weight;
        }
        for counts in classes.values_mut() {
            counts.actual /= total_weight;
            counts.predicted /= total_weight;
            counts.correct /= total_weight;
        }
        Ok(Self {
            classes,
            total_weight,
            correct_weight,
        })
    }

    /// Fraction of the total sample weight assigned to correct predictions.
    pub fn accuracy_score(&self) -> f64 {
        self.correct_weight / self.total_weight
    }

    /// Sum of sample weights for correct predictions.
    pub fn accuracy_count(&self) -> f64 {
        self.correct_weight
    }

    /// Mean class recall over labels with positive true support.
    pub fn balanced_accuracy(&self, adjusted: bool) -> f64 {
        let (sum, count) = self
            .classes
            .values()
            .filter(|class| class.actual > 0.0)
            .fold((0.0, 0), |(sum, count), class| {
                (sum + class.correct / class.actual, count + 1)
            });
        let score = sum / count as f64;
        if adjusted {
            if count == 1 {
                return 0.0;
            }
            let chance = 1.0 / count as f64;
            (score - chance) / (1.0 - chance)
        } else {
            score
        }
    }

    /// Fraction of predicted positives that are correct.
    pub fn precision_score(&self, average: Average, zero_division: f64) -> Result<Score> {
        self.score(LabelMetric::Precision, average, zero_division)
    }

    /// Fraction of actual positives identified correctly.
    pub fn recall_score(&self, average: Average, zero_division: f64) -> Result<Score> {
        self.score(LabelMetric::Recall, average, zero_division)
    }

    /// Harmonic mean of precision and recall. Compute the per-class score before averaging.
    pub fn f1_score(&self, average: Average, zero_division: f64) -> Result<Score> {
        self.fbeta_score(1.0, average, zero_division)
    }

    /// Weighted harmonic mean of precision and recall. Higher beta favors recall.
    pub fn fbeta_score(&self, beta: f64, average: Average, zero_division: f64) -> Result<Score> {
        self.score(LabelMetric::Fbeta(beta), average, zero_division)
    }

    /// Ratio of the intersection to the union of actual and predicted positives.
    pub fn jaccard_score(&self, average: Average, zero_division: f64) -> Result<Score> {
        self.score(LabelMetric::Jaccard, average, zero_division)
    }

    /// Score one or more classes using their positive counts.
    pub fn score(
        &self,
        metric: LabelMetric,
        average: Average,
        zero_division: f64,
    ) -> Result<Score> {
        self.aggregate(average, metric.calculation(zero_division)?)
    }

    /// One-versus-rest Matthews correlation per class or a macro or weighted average.
    pub fn matthews_correlation_coefficient_averaged(&self, average: Average) -> Result<Score> {
        if matches!(average, Average::Micro | Average::Samples) {
            return Err(MetricError::new(
                "Matthews correlation supports binary, macro, weighted, or per-class averaging",
            ));
        }
        self.aggregate(average, |class| {
            let numerator = class.correct - class.actual * class.predicted;
            let denominator =
                (class.actual * (1.0 - class.actual) * class.predicted * (1.0 - class.predicted))
                    .sqrt();
            ratio(numerator, denominator, 0.0).clamp(-1.0, 1.0)
        })
    }

    /// Global multiclass Matthews correlation coefficient.
    pub fn matthews_correlation_coefficient(&self) -> f64 {
        let (products, actual_squares, predicted_squares) = self.classes.values().fold(
            (0.0, 0.0, 0.0),
            |(products, actual_squares, predicted_squares), class| {
                (
                    products + class.actual * class.predicted,
                    actual_squares + class.actual.powi(2),
                    predicted_squares + class.predicted.powi(2),
                )
            },
        );
        let denominator =
            ((1.0_f64 - actual_squares).max(0.0) * (1.0_f64 - predicted_squares).max(0.0)).sqrt();
        ratio(self.accuracy_score() - products, denominator, 0.0).clamp(-1.0, 1.0)
    }

    fn aggregate(&self, average: Average, metric: impl Fn(ClassCounts) -> f64) -> Result<Score> {
        if let Average::Binary(label) = average {
            if self.classes.len() > 2
                || (!self.classes.contains_key(&label) && self.classes.len() == 2)
            {
                return Err(MetricError::new(
                    "binary averaging requires at most two classes and a valid positive label",
                ));
            }
            return Ok(Score::Scalar(metric(
                self.classes.get(&label).copied().unwrap_or_default(),
            )));
        }
        aggregate_classes(
            self.classes.iter().map(|(&label, &counts)| (label, counts)),
            average,
            metric,
        )
    }
}

fn aggregate_classes(
    classes: impl ExactSizeIterator<Item = (i64, ClassCounts)> + Clone,
    average: Average,
    metric: impl Fn(ClassCounts) -> f64,
) -> Result<Score> {
    let result = match average {
        Average::Micro => {
            let mut total = ClassCounts::default();
            for (_, counts) in classes {
                total.add(counts);
            }
            metric(total)
        }
        Average::Macro => {
            let labels = classes.len() as f64;
            classes.map(|(_, counts)| metric(counts) / labels).sum()
        }
        Average::Weighted => {
            let support = classes
                .clone()
                .map(|(_, counts)| counts.actual)
                .sum::<f64>();
            if support == 0.0 {
                metric(ClassCounts::default())
            } else {
                classes
                    .map(|(_, counts)| metric(counts) * (counts.actual / support))
                    .sum()
            }
        }
        Average::PerClass => {
            return Ok(Score::PerClass(
                classes
                    .map(|(label, counts)| (label, metric(counts)))
                    .collect(),
            ));
        }
        _ => {
            return Err(MetricError::new(
                "use micro, macro, weighted, or none for per-class aggregation",
            ))
        }
    };
    Ok(Score::Scalar(result))
}

/// Reusable frequencies from multilabel indicator matrices. Columns represent labels.
pub struct MultilabelClassification {
    classes: Vec<ClassCounts>,
    samples: Vec<(ClassCounts, f64)>,
    total_weight: f64,
    exact_weight: f64,
    hamming_fraction: f64,
}

impl MultilabelClassification {
    /// Count positives per class and observation in two rectangular, nonempty matrices.
    pub fn new(
        y_true: &[Vec<bool>],
        y_pred: &[Vec<bool>],
        sample_weights: Option<&[f64]>,
    ) -> Result<Self> {
        let columns = y_true.first().map_or(0, Vec::len);
        if columns == 0
            || y_true.len() != y_pred.len()
            || y_true.iter().chain(y_pred).any(|row| row.len() != columns)
        {
            return Err(MetricError::new(
                "multilabel inputs must be nonempty rectangular matrices of the same shape",
            ));
        }
        let total_weight = match sample_weights {
            Some(weights) => validate_weights(weights, y_true.len())?,
            None => y_true.len() as f64,
        };
        let mut classes = vec![ClassCounts::default(); columns];
        let mut samples = Vec::with_capacity(y_true.len());
        let mut exact_weight = 0.0;
        let mut hamming_fraction = 0.0;

        for (row, (actual, predicted)) in y_true.iter().zip(y_pred).enumerate() {
            let weight = sample_weights.map_or(1.0, |weights| weights[row]);
            let fraction = weight / total_weight;
            let mut counts = ClassCounts::default();
            let mut mismatches = 0;
            for ((&actual, &predicted), class) in actual.iter().zip(predicted).zip(&mut classes) {
                mismatches += usize::from(actual != predicted);
                let correct = f64::from(u8::from(actual && predicted));
                let actual = f64::from(u8::from(actual));
                let predicted = f64::from(u8::from(predicted));
                counts.actual += actual;
                counts.predicted += predicted;
                counts.correct += correct;
                class.actual += actual * fraction;
                class.predicted += predicted * fraction;
                class.correct += correct * fraction;
            }
            if mismatches == 0 {
                exact_weight += weight;
            }
            hamming_fraction += fraction * (mismatches as f64 / columns as f64);
            samples.push((counts, fraction));
        }
        Ok(Self {
            classes,
            samples,
            total_weight,
            exact_weight,
            hamming_fraction,
        })
    }

    /// Fraction of observation weight assigned to rows with every label predicted exactly.
    pub fn accuracy_score(&self) -> f64 {
        self.exact_weight / self.total_weight
    }

    /// Sum of observation weights for rows with every label predicted exactly.
    pub fn accuracy_count(&self) -> f64 {
        self.exact_weight
    }

    /// Mean weighted proportion of differing labels per observation.
    pub fn hamming_loss(&self) -> f64 {
        self.hamming_fraction
    }

    /// Evaluate a metric by class or observation. Per-class scores follow column order.
    pub fn score(
        &self,
        metric: LabelMetric,
        average: Average,
        zero_division: f64,
    ) -> Result<Score> {
        let calculate = metric.calculation(zero_division)?;
        match average {
            Average::Binary(_) => Err(MetricError::new(
                "binary averaging requires class-label vectors",
            )),
            Average::Samples => Ok(Score::Scalar(
                self.samples
                    .iter()
                    .map(|&(counts, fraction)| calculate(counts) * fraction)
                    .sum(),
            )),
            _ => aggregate_classes(
                self.classes
                    .iter()
                    .copied()
                    .enumerate()
                    .map(|(label, counts)| (label as i64, counts)),
                average,
                calculate,
            ),
        }
    }
}

/// Number of correct label predictions.
pub fn accuracy_count(y_true: &[i64], y_pred: &[i64]) -> Result<usize> {
    validate_pairs(y_true, y_pred)?;
    Ok(y_true.iter().zip(y_pred).filter(|(a, b)| a == b).count())
}

/// Fraction of correct label predictions.
pub fn accuracy_score(y_true: &[i64], y_pred: &[i64]) -> Result<f64> {
    Ok(accuracy_count(y_true, y_pred)? as f64 / y_true.len() as f64)
}

/// Fraction of incorrect label predictions.
pub fn hamming_loss(y_true: &[i64], y_pred: &[i64]) -> Result<f64> {
    let incorrect = y_true.len() - accuracy_count(y_true, y_pred)?;
    Ok(incorrect as f64 / y_true.len() as f64)
}

/// Mean recall over observed true classes, optionally corrected for chance.
pub fn balanced_accuracy(y_true: &[i64], y_pred: &[i64], adjusted: bool) -> Result<f64> {
    Ok(Classification::new(y_true, y_pred, None)?.balanced_accuracy(adjusted))
}

/// Fraction of predicted positives that are correct.
pub fn precision_score(
    y_true: &[i64],
    y_pred: &[i64],
    average: Average,
    zero_division: f64,
) -> Result<Score> {
    Classification::new(y_true, y_pred, None)?.precision_score(average, zero_division)
}

/// Fraction of actual positives identified correctly.
pub fn recall_score(
    y_true: &[i64],
    y_pred: &[i64],
    average: Average,
    zero_division: f64,
) -> Result<Score> {
    Classification::new(y_true, y_pred, None)?.recall_score(average, zero_division)
}

/// Harmonic mean of precision and recall.
pub fn f1_score(
    y_true: &[i64],
    y_pred: &[i64],
    average: Average,
    zero_division: f64,
) -> Result<Score> {
    Classification::new(y_true, y_pred, None)?.f1_score(average, zero_division)
}

/// Weighted harmonic mean of precision and recall.
pub fn fbeta_score(
    y_true: &[i64],
    y_pred: &[i64],
    beta: f64,
    average: Average,
    zero_division: f64,
) -> Result<Score> {
    Classification::new(y_true, y_pred, None)?.fbeta_score(beta, average, zero_division)
}

/// Ratio of the intersection to the union of actual and predicted positives.
pub fn jaccard_score(
    y_true: &[i64],
    y_pred: &[i64],
    average: Average,
    zero_division: f64,
) -> Result<Score> {
    Classification::new(y_true, y_pred, None)?.jaccard_score(average, zero_division)
}

/// Global multiclass Matthews correlation coefficient.
pub fn matthews_correlation_coefficient(y_true: &[i64], y_pred: &[i64]) -> Result<f64> {
    Ok(Classification::new(y_true, y_pred, None)?.matthews_correlation_coefficient())
}

/// One-versus-rest Matthews correlation followed by the desired class aggregation.
pub fn matthews_correlation_coefficient_averaged(
    y_true: &[i64],
    y_pred: &[i64],
    average: Average,
) -> Result<Score> {
    Classification::new(y_true, y_pred, None)?.matthews_correlation_coefficient_averaged(average)
}

/// Observed agreement corrected for chance.
pub fn cohens_kappa(y_true: &[i64], y_pred: &[i64], weights: KappaWeights) -> Result<f64> {
    cohens_kappa_with_sample_weights(y_true, y_pred, weights, None)
}

/// Observed agreement corrected for chance, with optional observation weights.
pub fn cohens_kappa_with_sample_weights(
    y_true: &[i64],
    y_pred: &[i64],
    weights: KappaWeights,
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    let statistics = Classification::new(y_true, y_pred, sample_weights)?;
    let classes = statistics.classes;
    if classes.len() == 1 {
        return Ok(1.0);
    }
    if weights == KappaWeights::Unweighted {
        let chance = classes
            .values()
            .map(|class| class.actual * class.predicted)
            .sum::<f64>();
        let observed = statistics.correct_weight / statistics.total_weight;
        return Ok(ratio(observed - chance, 1.0 - chance, 1.0).clamp(-1.0, 1.0));
    }
    let indices: BTreeMap<i64, usize> = classes
        .keys()
        .enumerate()
        .map(|(index, &key)| (key, index))
        .collect();
    let distance = |left: usize, right: usize| {
        let distance = left.abs_diff(right) as f64 / (classes.len() - 1) as f64;
        if weights == KappaWeights::Quadratic {
            distance.powi(2)
        } else {
            distance
        }
    };
    let observed = y_true
        .iter()
        .zip(y_pred)
        .enumerate()
        .map(|(index, (a, b))| {
            let weight = sample_weights.map_or(1.0, |weights| weights[index]);
            weight / statistics.total_weight * distance(indices[a], indices[b])
        })
        .sum::<f64>();
    let expected = classes
        .values()
        .enumerate()
        .map(|(i, actual)| {
            classes
                .values()
                .enumerate()
                .map(|(j, predicted)| actual.actual * predicted.predicted * distance(i, j))
                .sum::<f64>()
        })
        .sum::<f64>();
    Ok((1.0 - ratio(observed, expected, 0.0)).clamp(-1.0, 1.0))
}

/// Cross-tabulate actual and predicted labels in ascending label order.
pub fn confusion_matrix(y_true: &[i64], y_pred: &[i64]) -> Result<ConfusionMatrix> {
    validate_pairs(y_true, y_pred)?;
    let mut labels: Vec<i64> = y_true.iter().chain(y_pred).copied().collect();
    labels.sort_unstable();
    labels.dedup();
    let mut counts = Vec::new();
    counts
        .try_reserve_exact(labels.len())
        .map_err(|_| MetricError::new("confusion matrix exceeds available memory"))?;
    for _ in &labels {
        let mut row = Vec::new();
        row.try_reserve_exact(labels.len())
            .map_err(|_| MetricError::new("confusion matrix exceeds available memory"))?;
        row.resize(labels.len(), 0);
        counts.push(row);
    }
    for (actual, predicted) in y_true.iter().zip(y_pred) {
        let row = labels
            .binary_search(actual)
            .expect("targets are included in labels");
        let column = labels
            .binary_search(predicted)
            .expect("predictions are included in labels");
        counts[row][column] += 1;
    }
    Ok(ConfusionMatrix { labels, counts })
}

fn score_columns(y_true: &[i64], scores: &[Vec<f64>], labels: &[i64]) -> Result<Vec<usize>> {
    if y_true.is_empty() || y_true.len() != scores.len() || labels.len() < 2 {
        return Err(MetricError::new(
            "score rows must match a nonempty target vector and labels must contain at least two classes",
        ));
    }
    let indices: BTreeMap<i64, usize> = labels
        .iter()
        .enumerate()
        .map(|(index, &label)| (label, index))
        .collect();
    if indices.len() != labels.len() {
        return Err(MetricError::new("score column labels must be unique"));
    }
    if scores
        .iter()
        .any(|row| row.len() != labels.len() || row.iter().any(|x| !x.is_finite()))
    {
        return Err(MetricError::new(
            "score rows must contain one finite value per label",
        ));
    }
    y_true
        .iter()
        .map(|label| {
            indices
                .get(label)
                .copied()
                .ok_or_else(|| MetricError::new("each target label must identify a score column"))
        })
        .collect()
}

/// Mean cross-entropy of the true class probabilities.
pub fn log_loss(y_true: &[i64], probabilities: &[Vec<f64>], labels: &[i64]) -> Result<f64> {
    let columns = score_columns(y_true, probabilities, labels)?;
    if probabilities.iter().any(|row| {
        row.iter().any(|value| !(0.0..=1.0).contains(value))
            || (row.iter().sum::<f64>() - 1.0).abs() > 1e-6
    }) {
        return Err(MetricError::new(
            "probabilities must be in [0, 1] and each row must sum to one",
        ));
    }
    Ok(probabilities
        .iter()
        .zip(columns)
        .map(|(row, column)| -row[column].max(f64::EPSILON).ln() / y_true.len() as f64)
        .sum())
}

/// Fraction of rows whose true class ranks among the best `k` scores.
/// Later columns win ties.
pub fn top_k_accuracy(
    y_true: &[i64],
    scores: &[Vec<f64>],
    labels: &[i64],
    k: usize,
) -> Result<f64> {
    if k == 0 || k > labels.len() {
        return Err(MetricError::new(
            "k must be between one and the number of score columns",
        ));
    }
    let columns = score_columns(y_true, scores, labels)?;
    let hits = scores
        .iter()
        .zip(columns)
        .filter(|(row, column)| {
            let target = row[*column];
            let rank = row
                .iter()
                .enumerate()
                .filter(|(index, score)| {
                    **score > target || (**score == target && *index > *column)
                })
                .count();
            rank < k
        })
        .count();
    Ok(hits as f64 / y_true.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(value: f64, expected: f64) {
        assert!((value - expected).abs() < 1e-12, "{value} != {expected}");
    }

    #[test]
    fn averages_use_class_statistics() {
        let truth = [0, 0, 0, 1, 1, 2];
        let prediction = [0, 0, 1, 1, 2, 2];
        assert_eq!(accuracy_count(&truth, &prediction).unwrap(), 4);
        close(accuracy_score(&truth, &prediction).unwrap(), 2.0 / 3.0);
        close(hamming_loss(&truth, &prediction).unwrap(), 1.0 / 3.0);
        close(
            balanced_accuracy(&truth, &prediction, false).unwrap(),
            13.0 / 18.0,
        );
        close(
            balanced_accuracy(&truth, &prediction, true).unwrap(),
            7.0 / 12.0,
        );
        assert_eq!(
            precision_score(&truth, &prediction, Average::PerClass, 0.0).unwrap(),
            Score::PerClass(vec![(0, 1.0), (1, 0.5), (2, 0.5)])
        );
        assert_eq!(
            recall_score(&truth, &prediction, Average::Binary(1), 0.0)
                .unwrap_err()
                .to_string(),
            "binary averaging requires at most two classes and a valid positive label"
        );
        let Score::Scalar(f1) = f1_score(&truth, &prediction, Average::Macro, 0.0).unwrap() else {
            panic!("expected scalar")
        };
        close(f1, (0.8 + 0.5 + 2.0 / 3.0) / 3.0);
        let Score::Scalar(f2) = fbeta_score(&truth, &prediction, 2.0, Average::Micro, 0.0).unwrap()
        else {
            panic!("expected scalar")
        };
        close(f2, 2.0 / 3.0);
        let Score::Scalar(jaccard) =
            jaccard_score(&truth, &prediction, Average::Weighted, 0.0).unwrap()
        else {
            panic!("expected scalar")
        };
        close(jaccard, (3.0 * 2.0 / 3.0 + 2.0 / 3.0 + 0.5) / 6.0);
        assert_eq!(
            confusion_matrix(&truth, &prediction).unwrap().counts,
            vec![vec![2, 1, 0], vec![0, 1, 1], vec![0, 0, 1]]
        );
        close(
            matthews_correlation_coefficient(&truth, &prediction).unwrap(),
            (2.0 / 3.0 - 1.0 / 3.0) / ((1.0_f64 - 14.0 / 36.0) * (2.0 / 3.0)).sqrt(),
        );
        close(
            cohens_kappa(&truth, &prediction, KappaWeights::Unweighted).unwrap(),
            0.5,
        );
        close(
            cohens_kappa(&truth, &prediction, KappaWeights::Quadratic).unwrap(),
            0.75,
        );
    }

    #[test]
    fn sample_weights_and_undefined_scores() {
        let weighted =
            Classification::new(&[0, 0, 1, 1], &[0, 1, 1, 0], Some(&[4.0, 1.0, 1.0, 2.0])).unwrap();
        close(weighted.accuracy_count(), 5.0);
        close(weighted.accuracy_score(), 5.0 / 8.0);
        close(
            weighted.balanced_accuracy(false),
            (4.0 / 5.0 + 1.0 / 3.0) / 2.0,
        );
        assert!(Classification::new(&[1], &[1], Some(&[0.0])).is_err());
        assert_eq!(
            precision_score(&[0], &[0], Average::Binary(1), 0.25).unwrap(),
            Score::Scalar(0.25)
        );
        assert!(accuracy_score(&[], &[]).is_err());
    }

    #[test]
    fn validates_probability_inputs_and_breaks_ties() {
        let probabilities = vec![vec![0.8, 0.1, 0.1], vec![0.25, 0.25, 0.5]];
        close(
            log_loss(&[5, 7], &probabilities, &[5, 2, 7]).unwrap(),
            -(0.8_f64 * 0.5).ln() / 2.0,
        );
        close(
            top_k_accuracy(&[5, 7], &probabilities, &[5, 2, 7], 1).unwrap(),
            1.0,
        );
        close(
            top_k_accuracy(&[5], &[vec![0.5, 0.5]], &[5, 2], 1).unwrap(),
            0.0,
        );
        assert!(log_loss(&[5], &[vec![0.5, 0.7]], &[5, 2]).is_err());
        assert!(top_k_accuracy(&[5], &[vec![0.5, f64::NAN]], &[5, 2], 2).is_err());
        assert!(top_k_accuracy(&[5], &[vec![0.5, 0.5]], &[5, 5], 2).is_err());
    }

    #[test]
    fn multilabel_aggregates_over_rows_and_columns() {
        let truth = vec![
            vec![true, false, true],
            vec![false, true, false],
            vec![false; 3],
        ];
        let prediction = vec![
            vec![true, true, false],
            vec![false, true, false],
            vec![false; 3],
        ];
        let stats =
            MultilabelClassification::new(&truth, &prediction, Some(&[2.0, 1.0, 3.0])).unwrap();
        close(stats.accuracy_score(), 2.0 / 3.0);
        close(stats.accuracy_count(), 4.0);
        close(stats.hamming_loss(), 2.0 / 9.0);

        for (metric, average, expected) in [
            (LabelMetric::Precision, Average::Micro, 3.0 / 5.0),
            (LabelMetric::Recall, Average::Weighted, 3.0 / 5.0),
            (LabelMetric::Recall, Average::Macro, 2.0 / 3.0),
            (LabelMetric::Fbeta(1.0), Average::Samples, 1.0 / 3.0),
            (LabelMetric::Jaccard, Average::Micro, 3.0 / 7.0),
        ] {
            let Score::Scalar(value) = stats.score(metric, average, 0.0).unwrap() else {
                panic!("expected scalar");
            };
            close(value, expected);
        }
        let Score::PerClass(values) = stats
            .score(LabelMetric::Fbeta(2.0), Average::PerClass, 0.0)
            .unwrap()
        else {
            panic!("expected scores by column");
        };
        assert_eq!(
            values.iter().map(|(column, _)| *column).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        close(values[0].1, 1.0);
        close(values[1].1, 5.0 / 7.0);
        close(values[2].1, 0.0);
        assert!(stats
            .score(LabelMetric::Jaccard, Average::Binary(1), 0.0)
            .is_err());
        assert!(MultilabelClassification::new(&truth, &prediction, Some(&[0.0; 3])).is_err());
        assert!(MultilabelClassification::new(
            &truth,
            &[vec![true], vec![false], vec![true]],
            None
        )
        .is_err());
    }
}
