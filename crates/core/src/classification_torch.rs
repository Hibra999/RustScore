//! Dense binary, multiclass, and multilabel metrics with TorchMetrics reductions.

use crate::{MetricError, Result};

#[path = "classification_torch_counts.rs"]
mod counts;
pub use counts::{KappaWeights, MatrixNormalization};

#[derive(Clone, Copy, Debug)]
pub enum Task {
    Binary,
    Multiclass(usize),
    Multilabel(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    Accuracy,
    Fbeta,
    Precision,
    Recall,
    Specificity,
    Hamming,
    Jaccard,
    ExactMatch,
    NegativePredictiveValue,
    StatScores,
    ConfusionMatrix(MatrixNormalization),
    Matthews,
    CohenKappa(KappaWeights),
}

impl Metric {
    fn needs_confusion(self) -> bool {
        matches!(
            self,
            Self::ConfusionMatrix(_) | Self::Matthews | Self::CohenKappa(_)
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Average {
    Micro,
    Macro,
    Weighted,
    PerClass,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub average: Average,
    pub samplewise: bool,
    pub threshold: f64,
    pub beta: f64,
    pub top_k: usize,
    pub ignore_index: Option<i64>,
    pub zero_division: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            average: Average::Macro,
            samplewise: false,
            threshold: 0.5,
            beta: 1.0,
            top_k: 1,
            ignore_index: None,
            zero_division: 0.0,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Tensor<'a, T> {
    pub shape: &'a [usize],
    pub data: &'a [T],
}

#[derive(Clone, Copy)]
pub enum Predictions<'a> {
    Labels(Tensor<'a, i64>),
    Scores(Tensor<'a, f64>),
}

pub enum Value {
    Scalar(f64),
    Vector(Vec<f64>),
    Matrix(Vec<Vec<f64>>),
    Tensor(Vec<Vec<Vec<f64>>>),
}

#[derive(Clone, Copy, Default)]
struct Count {
    total: f64,
    actual: f64,
    predicted: f64,
    matched: f64,
}

impl Count {
    fn binary(&mut self, target: bool, prediction: bool) {
        self.total += 1.0;
        self.actual += f64::from(target);
        self.predicted += f64::from(prediction);
        self.matched += f64::from(target && prediction);
    }

    fn add(&mut self, other: Self) {
        self.total += other.total;
        self.actual += other.actual;
        self.predicted += other.predicted;
        self.matched += other.matched;
    }

    fn false_positive(self) -> f64 {
        self.predicted - self.matched
    }

    fn negative(self) -> f64 {
        self.total - self.actual
    }

    fn union(self) -> f64 {
        self.actual + self.predicted - self.matched
    }
}

fn divide(numerator: f64, denominator: f64, zero: f64) -> f64 {
    if denominator == 0.0 {
        zero
    } else {
        numerator / denominator
    }
}

fn score(counts: Count, metric: Metric, is_multiclass: bool, options: Options) -> f64 {
    let tp = counts.matched;
    let accuracy = || {
        if is_multiclass {
            divide(tp, counts.actual, 0.0)
        } else {
            divide(
                tp + counts.negative() - counts.false_positive(),
                counts.total,
                0.0,
            )
        }
    };
    match metric {
        Metric::Accuracy => accuracy(),
        Metric::Hamming => 1.0 - accuracy(),
        Metric::Precision => divide(tp, counts.predicted, options.zero_division),
        Metric::Recall => divide(tp, counts.actual, options.zero_division),
        Metric::Specificity => divide(
            counts.negative() - counts.false_positive(),
            counts.negative(),
            0.0,
        ),
        Metric::NegativePredictiveValue => divide(
            counts.negative() - counts.false_positive(),
            counts.total - counts.predicted,
            options.zero_division,
        ),
        Metric::Jaccard => divide(tp, counts.union(), options.zero_division),
        Metric::Fbeta => {
            let (actual, predicted) = if options.beta > 1.0 {
                (1.0, options.beta.recip().powi(2))
            } else {
                (options.beta.powi(2), 1.0)
            };
            divide(
                (actual + predicted) * tp,
                actual * counts.actual + predicted * counts.predicted,
                options.zero_division,
            )
        }
        Metric::ExactMatch
        | Metric::StatScores
        | Metric::ConfusionMatrix(_)
        | Metric::Matthews
        | Metric::CohenKappa(_) => unreachable!("this metric does not use scalar count reduction"),
    }
}

fn reduce(counts: &[Count], task: Task, metric: Metric, options: Options) -> Vec<f64> {
    let multiclass = matches!(task, Task::Multiclass(_));
    if matches!(task, Task::Binary) || options.average == Average::PerClass {
        return counts
            .iter()
            .map(|&count| score(count, metric, multiclass, options))
            .collect();
    }
    let ignored = options
        .ignore_index
        .and_then(|label| usize::try_from(label).ok());
    if options.average == Average::Micro {
        let mut total = Count::default();
        for &count in counts {
            total.add(count);
        }
        let value = if metric == Metric::Jaccard {
            let subtract = ignored
                .and_then(|label| counts.get(label))
                .map_or(0.0, |count| count.union());
            divide(
                total.matched,
                total.union() - subtract,
                options.zero_division,
            )
        } else {
            score(total, metric, multiclass, options)
        };
        return vec![value];
    }
    let (mut sum, mut total_weight) = (0.0, 0.0);
    for (class, &count) in counts.iter().enumerate() {
        let eligible = if metric == Metric::Jaccard && ignored == Some(class) {
            false
        } else if multiclass {
            let top_k_excludes_unsupported = options.top_k > 1
                && matches!(
                    metric,
                    Metric::Accuracy
                        | Metric::Precision
                        | Metric::Recall
                        | Metric::NegativePredictiveValue
                );
            if top_k_excludes_unsupported {
                count.actual > 0.0
            } else {
                count.union() > 0.0
            }
        } else {
            true
        };
        let weight = if options.average == Average::Weighted {
            count.actual
        } else {
            f64::from(eligible)
        };
        total_weight += weight;
        sum += score(count, metric, multiclass, options) * weight;
    }
    vec![if metric == Metric::Jaccard {
        sum / total_weight
    } else {
        divide(sum, total_weight, 0.0)
    }]
}

fn tensor_size<T>(tensor: &Tensor<'_, T>) -> Result<usize> {
    let Some(&samples) = tensor.shape.first() else {
        return Err(MetricError::new("provide a batch dimension"));
    };
    let count = tensor
        .shape
        .iter()
        .try_fold(1_usize, |total, &size| total.checked_mul(size));
    if count != Some(tensor.data.len()) || tensor.data.is_empty() {
        return Err(MetricError::new(
            "tensor dimensions must be nonempty and match the data",
        ));
    }
    Ok(samples)
}

fn count_rows(groups: usize, classes: usize) -> Result<Vec<Vec<Count>>> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(groups)
        .map_err(|_| MetricError::new("batch is too large"))?;
    for _ in 0..groups {
        let mut row = Vec::new();
        row.try_reserve_exact(classes)
            .map_err(|_| MetricError::new("class count is too large"))?;
        row.resize(classes, Count::default());
        rows.push(row);
    }
    Ok(rows)
}

fn threshold_predictions(
    prediction: Predictions<'_>,
    shape: &[usize],
    threshold: f64,
    normalize_mask: Option<(&[i64], i64)>,
) -> Result<Vec<bool>> {
    match prediction {
        Predictions::Labels(tensor) => {
            tensor_size(&tensor)?;
            if tensor.shape != shape || tensor.data.iter().any(|&v| v != 0 && v != 1) {
                return Err(MetricError::new(
                    "predicted labels must be zero or one and match the target shape",
                ));
            }
            Ok(tensor.data.iter().map(|&value| value == 1).collect())
        }
        Predictions::Scores(tensor) => {
            tensor_size(&tensor)?;
            if tensor.shape != shape || tensor.data.iter().any(|value| !value.is_finite()) {
                return Err(MetricError::new(
                    "scores must be finite and match the target shape",
                ));
            }
            let logits = tensor.data.iter().enumerate().any(|(i, value)| {
                normalize_mask.is_none_or(|(target, mask)| target[i] != mask)
                    && !(0.0..=1.0).contains(value)
            });
            Ok(tensor
                .data
                .iter()
                .map(|&value| {
                    let probability = if logits {
                        1.0 / (1.0 + (-value).exp())
                    } else {
                        value
                    };
                    probability > threshold
                })
                .collect())
        }
    }
}

fn multiclass_predictions(
    predictions: Predictions<'_>,
    target: Tensor<'_, i64>,
    classes: usize,
    top_k: usize,
    ignore_index: Option<i64>,
) -> Result<Vec<usize>> {
    let samples = target.shape[0];
    let spatial = target.data.len() / samples;
    match predictions {
        Predictions::Labels(labels) => {
            tensor_size(&labels)?;
            if labels.shape != target.shape || top_k != 1 {
                return Err(MetricError::new(
                    "label predictions must match the target shape; top_k needs score columns",
                ));
            }
            labels
                .data
                .iter()
                .zip(target.data)
                .map(|(&value, &truth)| {
                    if Some(truth) == ignore_index {
                        return Ok(0);
                    }
                    usize::try_from(value)
                        .ok()
                        .filter(|&label| label < classes)
                        .ok_or_else(|| {
                            MetricError::new("predicted label is outside the class range")
                        })
                })
                .collect()
        }
        Predictions::Scores(scores) => {
            tensor_size(&scores)?;
            if scores.shape.len() != target.shape.len() + 1
                || scores.shape[0] != samples
                || scores.shape[1] != classes
                || scores.shape[2..] != target.shape[1..]
                || scores.data.iter().any(|x| !x.is_finite())
            {
                return Err(MetricError::new(
                    "multiclass scores must be finite and have shape (N, C, ...)",
                ));
            }
            Ok(target
                .data
                .iter()
                .enumerate()
                .map(|(index, &actual)| {
                    if Some(actual) == ignore_index {
                        return 0;
                    }
                    let offset = (index / spatial) * classes * spatial + index % spatial;
                    let get = |class: usize| scores.data[offset + class * spatial];
                    let mut best = 0;
                    let mut ahead = 0;
                    let actual = actual as usize;
                    let actual_score = get(actual);
                    for class in 0..classes {
                        let value = get(class);
                        if value > get(best) {
                            best = class;
                        }
                        ahead += usize::from(
                            value > actual_score || (value == actual_score && class < actual),
                        );
                    }
                    if ahead < top_k {
                        actual
                    } else {
                        best
                    }
                })
                .collect())
        }
    }
}

/// Score dense class targets with the batch first and label/score channels second.
pub fn evaluate(
    task: Task,
    metric: Metric,
    target: Tensor<'_, i64>,
    predictions: Predictions<'_>,
    options: Options,
) -> Result<Value> {
    let samples = tensor_size(&target)?;
    if !(0.0..=1.0).contains(&options.threshold)
        || (options.zero_division != 0.0 && options.zero_division != 1.0)
        || !options.beta.is_finite()
        || options.beta <= 0.0
    {
        return Err(MetricError::new("threshold must lie in [0, 1], beta must be positive, and zero_division must be zero or one"));
    }
    let (classes, target_classes, min_rank) = match task {
        Task::Binary => (1, 2, 1),
        Task::Multiclass(classes) => (classes, classes, 1),
        Task::Multilabel(labels) => (labels, 2, 2),
    };
    if (!matches!(task, Task::Binary) && classes < 2)
        || target.shape.len() < min_rank + usize::from(options.samplewise)
        || options.top_k == 0
        || options.top_k > classes
        || (!matches!(task, Task::Multiclass(_)) && options.top_k != 1)
    {
        return Err(MetricError::new(
            "invalid class count, top_k, or tensor rank for the requested reduction",
        ));
    }
    if matches!(task, Task::Multilabel(_)) && target.shape[1] != classes {
        return Err(MetricError::new("the second axis must match num_labels"));
    }
    if metric.needs_confusion()
        && (options.samplewise
            || options.top_k != 1
            || (matches!(task, Task::Multilabel(_)) && matches!(metric, Metric::CohenKappa(_))))
    {
        return Err(MetricError::new(
            "confusion metrics are global and Cohen's kappa requires a single label per position",
        ));
    }
    if target.data.iter().any(|&value| {
        Some(value) != options.ignore_index
            && usize::try_from(value).map_or(true, |index| index >= target_classes)
    }) {
        return Err(MetricError::new("target label is outside the class range"));
    }
    let mut rows = count_rows(if options.samplewise { samples } else { 1 }, classes)?;
    let spatial = if matches!(task, Task::Multilabel(_)) {
        target.data.len() / (samples * classes)
    } else {
        target.data.len() / samples
    };
    if matches!(task, Task::Multiclass(_)) {
        let labels = multiclass_predictions(
            predictions,
            target,
            classes,
            options.top_k,
            options.ignore_index,
        )?;
        if metric.needs_confusion() {
            let mut matrix = counts::square(classes)?;
            for (&truth, predicted) in target.data.iter().zip(labels) {
                if Some(truth) != options.ignore_index {
                    matrix[truth as usize][predicted] += 1.0;
                }
            }
            return Ok(counts::from_matrices(task, metric, vec![matrix]));
        }
        if metric == Metric::ExactMatch {
            let values: Vec<_> = target
                .data
                .chunks_exact(spatial)
                .zip(labels.chunks_exact(spatial))
                .map(|(truth, predicted)| {
                    f64::from(
                        truth
                            .iter()
                            .zip(predicted)
                            .all(|(&t, &p)| Some(t) == options.ignore_index || t as usize == p),
                    )
                })
                .collect();
            return Ok(if options.samplewise {
                Value::Vector(values)
            } else {
                Value::Scalar(values.iter().sum::<f64>() / samples as f64)
            });
        }
        for (index, (&truth, predicted)) in target.data.iter().zip(labels).enumerate() {
            if Some(truth) == options.ignore_index {
                continue;
            }
            let row = &mut rows[if options.samplewise {
                index / spatial
            } else {
                0
            }];
            row[0].total += 1.0;
            let truth = truth as usize;
            row[truth].actual += 1.0;
            row[predicted].predicted += 1.0;
            row[truth].matched += f64::from(truth == predicted);
        }
        for row in &mut rows {
            let total = row[0].total;
            for count in row {
                count.total = total;
            }
        }
    } else {
        let normalize_mask = options
            .ignore_index
            .filter(|_| matches!(task, Task::Binary) && metric.needs_confusion())
            .map(|ignore| (target.data, ignore));
        let labels =
            threshold_predictions(predictions, target.shape, options.threshold, normalize_mask)?;
        if metric == Metric::ExactMatch {
            let mut correct = vec![true; samples * spatial];
            for (index, (&truth, predicted)) in target.data.iter().zip(labels).enumerate() {
                if Some(truth) != options.ignore_index && (truth == 1) != predicted {
                    let sample = index / (classes * spatial);
                    correct[sample * spatial + index % spatial] = false;
                }
            }
            let values: Vec<_> = correct
                .chunks_exact(spatial)
                .map(|sample| {
                    sample.iter().filter(|&&matched| matched).count() as f64 / spatial as f64
                })
                .collect();
            return Ok(if options.samplewise {
                Value::Vector(values)
            } else {
                Value::Scalar(values.iter().sum::<f64>() / samples as f64)
            });
        }
        for (index, (&truth, predicted)) in target.data.iter().zip(labels).enumerate() {
            if Some(truth) == options.ignore_index {
                continue;
            }
            let row = if options.samplewise {
                index / (classes * spatial)
            } else {
                0
            };
            let column = (index / spatial) % classes;
            rows[row][column].binary(truth == 1, predicted);
        }
    }
    if metric == Metric::StatScores {
        return Ok(counts::statistics(rows, task, options));
    }
    if metric.needs_confusion() {
        let matrices = rows[0].iter().copied().map(counts::binary_matrix).collect();
        return Ok(counts::from_matrices(task, metric, matrices));
    }
    let values = rows.iter().map(|row| reduce(row, task, metric, options));
    let per_class = options.average == Average::PerClass && !matches!(task, Task::Binary);
    Ok(match (options.samplewise, per_class) {
        (false, false) => Value::Scalar(values.into_iter().next().unwrap()[0]),
        (false, true) => Value::Vector(values.into_iter().next().unwrap()),
        (true, false) => Value::Vector(values.map(|row| row[0]).collect()),
        (true, true) => Value::Matrix(values.collect()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn binary_logits_threshold_strictly_and_remove_ignored_positions() {
        let truth = Tensor {
            shape: &[2, 3],
            data: &[1, 0, -1, 0, 1, 0],
        };
        let prediction = Predictions::Scores(Tensor {
            shape: &[2, 3],
            data: &[2.0, 0.0, 0.0, -0.4, 0.4, 1.0],
        });
        let options = Options {
            samplewise: true,
            ignore_index: Some(-1),
            ..Default::default()
        };
        let Value::Vector(scores) =
            evaluate(Task::Binary, Metric::Accuracy, truth, prediction, options).unwrap()
        else {
            panic!("samplewise scores must be a vector");
        };
        assert_eq!(scores, [1.0, 2.0 / 3.0]);
    }

    #[test]
    fn top_k_replaces_top_one_only_if_target_is_in_the_window() {
        let truth = Tensor {
            shape: &[3],
            data: &[0, 1, 2],
        };
        let prediction = Predictions::Scores(Tensor {
            shape: &[3, 3],
            data: &[0.2, 0.5, 0.1, 0.8, 0.1, 0.3, 0.1, 0.2, 0.8],
        });
        let options = Options {
            top_k: 2,
            average: Average::Micro,
            ..Default::default()
        };
        let Value::Scalar(score) = evaluate(
            Task::Multiclass(3),
            Metric::Accuracy,
            truth,
            prediction,
            options,
        )
        .unwrap() else {
            panic!("micro should return a scalar");
        };
        close(score, 2.0 / 3.0);
    }

    #[test]
    fn multilabel_exact_match_reduces_positions_across_labels() {
        let truth = Tensor {
            shape: &[2, 2, 2],
            data: &[1, 1, 0, 1, 0, 0, 1, 1],
        };
        let prediction = Predictions::Labels(Tensor {
            shape: &[2, 2, 2],
            data: &[1, 0, 0, 1, 0, 0, 1, 1],
        });
        let options = Options {
            samplewise: true,
            ..Default::default()
        };
        let Value::Vector(scores) = evaluate(
            Task::Multilabel(2),
            Metric::ExactMatch,
            truth,
            prediction,
            options,
        )
        .unwrap() else {
            panic!("samplewise exact match must be a vector");
        };
        assert_eq!(scores, [0.5, 1.0]);
    }
}
