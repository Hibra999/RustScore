//! Dense TorchMetrics probability curves, areas, and calibration errors.

use crate::{
    classification_torch::{Task, Tensor},
    probability, MetricError, Result,
};
use std::cmp::Ordering;

#[path = "classification_torch_hinge.rs"]
pub mod hinge;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    Auroc,
    AveragePrecision,
    Roc,
    PrecisionRecall,
    Calibration,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Average {
    Micro,
    Macro,
    Weighted,
    PerClass,
}

#[derive(Clone, Copy, Debug, Default)]
pub enum Thresholds<'a> {
    #[default]
    Exact,
    Linear(usize),
    Values(&'a [f64]),
}

#[derive(Clone, Copy, Debug, Default)]
pub enum CalibrationNorm {
    #[default]
    L1,
    L2,
    Max,
}

#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    pub thresholds: Thresholds<'a>,
    pub average: Average,
    pub ignore_index: Option<i64>,
    pub max_fpr: Option<f64>,
    pub n_bins: usize,
    pub norm: CalibrationNorm,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Self {
            thresholds: Thresholds::Exact,
            average: Average::Macro,
            ignore_index: None,
            max_fpr: None,
            n_bins: 15,
            norm: CalibrationNorm::L1,
        }
    }
}

#[derive(Debug)]
pub struct Curve {
    pub first: Vec<f64>,
    pub second: Vec<f64>,
    pub thresholds: Vec<f64>,
}

#[derive(Debug)]
pub enum Output {
    Scalar(f64),
    PerClass(Vec<f64>),
    Curve(Curve),
    Curves {
        individual: Vec<Curve>,
        shared_thresholds: bool,
    },
}

#[derive(Default)]
struct Column {
    truth: Vec<bool>,
    scores: Vec<f64>,
}

impl Column {
    fn push(&mut self, truth: bool, score: f64) {
        self.truth.push(truth);
        self.scores.push(score);
    }

    fn support(&self) -> usize {
        self.truth.iter().filter(|&&truth| truth).count()
    }
}

struct Input {
    targets: Vec<i64>,
    scores: Vec<f64>,
    classes: usize,
}

fn shape_matches<T>(tensor: &Tensor<'_, T>) -> bool {
    !tensor.shape.is_empty()
        && !tensor.data.is_empty()
        && tensor
            .shape
            .iter()
            .try_fold(1_usize, |total, &size| total.checked_mul(size))
            == Some(tensor.data.len())
}

fn prepare(
    task: Task,
    target: Tensor<'_, i64>,
    scores: Tensor<'_, f64>,
    ignore: Option<i64>,
) -> Result<Input> {
    if scores.data.iter().any(|value| !value.is_finite()) {
        return Err(MetricError::new(
            "score and target tensors must be nonempty and scores finite",
        ));
    }
    prepare_scores(task, target, scores, ignore)
}

fn prepare_scores(
    task: Task,
    target: Tensor<'_, i64>,
    scores: Tensor<'_, f64>,
    ignore: Option<i64>,
) -> Result<Input> {
    if !shape_matches(&target) || !shape_matches(&scores) {
        return Err(MetricError::new(
            "score and target tensors must be nonempty and scores finite",
        ));
    }
    let classes = match task {
        Task::Binary => 1,
        Task::Multiclass(classes) | Task::Multilabel(classes) if classes >= 2 => classes,
        _ => {
            return Err(MetricError::new(
                "probability metrics need at least two classes or labels",
            ))
        }
    };
    let multiclass = matches!(task, Task::Multiclass(_));
    let multilabel = matches!(task, Task::Multilabel(_));
    let class_bound = if multiclass { classes } else { 2 };
    if target.data.iter().any(|&label| {
        Some(label) != ignore && usize::try_from(label).map_or(true, |index| index >= class_bound)
    }) {
        return Err(MetricError::new(
            "target labels are outside the class range",
        ));
    }
    if multiclass {
        if scores.shape.len() != target.shape.len() + 1
            || scores.shape[0] != target.shape[0]
            || scores.shape[1] != classes
            || scores.shape[2..] != target.shape[1..]
        {
            return Err(MetricError::new(
                "multiclass scores must have shape (N, C, ...) for targets (N, ...)",
            ));
        }
    } else if scores.shape != target.shape
        || (multilabel && (scores.shape.len() < 2 || scores.shape[1] != classes))
    {
        return Err(MetricError::new(
            "prediction and target shapes must match, with label axis second in multilabel mode",
        ));
    }
    let spatial = scores.data.len() / (scores.shape[0] * classes);
    let mut normalized = Vec::with_capacity(scores.data.len());
    let mut targets = Vec::with_capacity(target.data.len());
    for row in 0..(scores.shape[0] * spatial) {
        if !multilabel {
            let label = target.data[row];
            if Some(label) == ignore {
                continue;
            }
            targets.push(label);
        }
        let offset = (row / spatial) * classes * spatial + row % spatial;
        for channel in 0..classes {
            let position = offset + channel * spatial;
            normalized.push(scores.data[position]);
            if multilabel {
                targets.push(target.data[position]);
            }
        }
    }
    if normalized.iter().any(|score| !(0.0..=1.0).contains(score)) {
        if multiclass {
            for row in normalized.chunks_exact_mut(classes) {
                let peak = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut sum = 0.0;
                for score in &mut *row {
                    *score = (*score - peak).exp();
                    sum += *score;
                }
                for score in row {
                    *score /= sum;
                }
            }
        } else {
            for score in &mut normalized {
                *score = 1.0 / (1.0 + (-*score).exp());
            }
        }
    }
    Ok(Input {
        targets,
        scores: normalized,
        classes,
    })
}

fn columns(input: &Input, task: Task, ignore: Option<i64>) -> Vec<Column> {
    let mut results: Vec<_> = (0..input.classes).map(|_| Column::default()).collect();
    for (position, row) in input.scores.chunks_exact(input.classes).enumerate() {
        for (class, &score) in row.iter().enumerate() {
            let truth = match task {
                Task::Binary => input.targets[position] == 1,
                Task::Multiclass(_) => input.targets[position] as usize == class,
                Task::Multilabel(_) => {
                    let label = input.targets[position * input.classes + class];
                    if Some(label) == ignore {
                        continue;
                    }
                    label == 1
                }
            };
            results[class].push(truth, score);
        }
    }
    results
}

fn threshold_values(thresholds: Thresholds<'_>) -> Result<Option<Vec<f64>>> {
    Ok(Some(match thresholds {
        Thresholds::Exact => return Ok(None),
        Thresholds::Linear(n) if n >= 2 => {
            let mut values = Vec::new();
            values
                .try_reserve_exact(n)
                .map_err(|_| MetricError::new("threshold count is too large"))?;
            let step = 1.0_f32 / (n - 1) as f32;
            values.extend((0..n).map(|index| {
                let threshold = if index < n / 2 {
                    step * index as f32
                } else {
                    1.0 - step * (n - 1 - index) as f32
                };
                f64::from(threshold)
            }));
            values
        }
        Thresholds::Values(values)
            if !values.is_empty() && values.iter().all(|t| (0.0..=1.0).contains(t)) =>
        {
            values
                .iter()
                .map(|&value| f64::from(value as f32))
                .collect()
        }
        _ => {
            return Err(MetricError::new(
                "thresholds must be a count of at least two or a nonempty list in [0, 1]",
            ))
        }
    }))
}

fn sorted_scores(column: &Column) -> (Vec<f64>, Vec<f64>) {
    let mut positive = Vec::new();
    let mut negative = Vec::new();
    for (&truth, &score) in column.truth.iter().zip(&column.scores) {
        if truth {
            positive.push(score);
        } else {
            negative.push(score);
        }
    }
    let sort = |scores: &mut Vec<f64>| scores.sort_unstable_by(f64::total_cmp);
    sort(&mut positive);
    sort(&mut negative);
    (positive, negative)
}

fn binned_curve(column: &Column, thresholds: &[f64], roc: bool) -> Curve {
    let (positive, negative) = sorted_scores(column);
    let mut first = Vec::with_capacity(thresholds.len() + 1);
    let mut second = Vec::with_capacity(thresholds.len() + 1);
    let count = |scores: &[f64], threshold| {
        (scores.len() - scores.partition_point(|&score| score < threshold)) as f64
    };
    for &threshold in thresholds {
        let tp = count(&positive, threshold);
        let fp = count(&negative, threshold);
        first.push(if roc {
            safe_ratio(fp, negative.len() as f64)
        } else {
            tp / (tp + fp)
        });
        second.push(if roc {
            safe_ratio(tp, positive.len() as f64)
        } else {
            tp / positive.len() as f64
        });
    }
    let mut thresholds = thresholds.to_vec();
    if roc {
        first.reverse();
        second.reverse();
        thresholds.reverse();
    } else {
        first.push(1.0);
        second.push(0.0);
    }
    Curve {
        first,
        second,
        thresholds,
    }
}

fn safe_ratio(value: f64, total: f64) -> f64 {
    if total == 0.0 {
        0.0
    } else {
        value / total
    }
}

fn exact_curve(column: &Column, roc: bool, multiclass: Option<bool>) -> Result<Curve> {
    let support = column.support();
    if roc && support > 0 && support < column.truth.len() {
        let curve = probability::roc_curve(&column.truth, &column.scores, None)?;
        let mut thresholds = curve.thresholds;
        thresholds[0] = 1.0;
        return Ok(Curve {
            first: curve.false_positive_rate,
            second: curve.true_positive_rate,
            thresholds,
        });
    }
    let curve = probability::precision_recall_curve(&column.truth, &column.scores, None)?;
    if roc {
        let (positive, negative) = sorted_scores(column);
        let mut first = vec![0.0];
        let mut second = vec![0.0];
        let mut thresholds = vec![1.0];
        for &threshold in curve.thresholds.iter().rev() {
            let count = |scores: &[f64]| {
                safe_ratio(
                    (scores.len() - scores.partition_point(|&x| x < threshold)) as f64,
                    scores.len() as f64,
                )
            };
            thresholds.push(threshold);
            first.push(count(&negative));
            second.push(count(&positive));
        }
        return Ok(Curve {
            first,
            second,
            thresholds,
        });
    }
    let mut recall = curve.recall;
    if let Some(all_zero_targets) = multiclass {
        if all_zero_targets || support == 0 {
            recall[..curve.thresholds.len()].fill(if all_zero_targets { 1.0 } else { f64::NAN });
        }
    }
    Ok(Curve {
        first: curve.precision,
        second: recall,
        thresholds: curve.thresholds,
    })
}

fn raw_curve(
    column: &Column,
    grid: Option<&[f64]>,
    roc: bool,
    multiclass: Option<bool>,
) -> Result<Curve> {
    match grid {
        Some(grid) => Ok(binned_curve(column, grid, roc)),
        None => exact_curve(column, roc, multiclass),
    }
}

fn auc(x: &[f64], y: &[f64]) -> f64 {
    x.windows(2)
        .zip(y.windows(2))
        .map(|(x, y)| (x[1] - x[0]) * (y[0] + y[1]) / 2.0)
        .sum()
}

fn partial_auc(curve: &Curve, cutoff: Option<f64>) -> Result<f64> {
    let x = &curve.first;
    let y = &curve.second;
    let Some(cutoff) = cutoff.filter(|&cutoff| cutoff < 1.0) else {
        return Ok(auc(x, y));
    };
    if x.iter().all(|&value| value == 0.0) || y.iter().all(|&value| value == 0.0) {
        return Ok(auc(x, y));
    }
    if x.windows(2).any(|row| row[0] > row[1]) {
        return Err(MetricError::new(
            "partial AUROC needs increasing false-positive rates",
        ));
    }
    let stop = x.partition_point(|&value| value <= cutoff);
    if stop == 0 || stop == x.len() {
        return Err(MetricError::new("thresholds must bracket max_fpr"));
    }
    let tpr =
        y[stop - 1] + (cutoff - x[stop - 1]) * (y[stop] - y[stop - 1]) / (x[stop] - x[stop - 1]);
    let area = auc(&x[..stop], &y[..stop]) + (cutoff - x[stop - 1]) * (y[stop - 1] + tpr) / 2.0;
    let minimum = 0.5 * cutoff.powi(2);
    Ok(0.5 * (1.0 + (area - minimum) / (cutoff - minimum)))
}

fn area_score(
    metric: Metric,
    column: &Column,
    grid: Option<&[f64]>,
    multiclass: Option<bool>,
    max_fpr: Option<f64>,
) -> Result<f64> {
    if metric == Metric::Auroc {
        let support = column.support();
        if grid.is_none() && max_fpr.is_none() && support > 0 && support < column.truth.len() {
            return probability::roc_auc_score(&column.truth, &column.scores, None);
        }
        return partial_auc(&raw_curve(column, grid, true, None)?, max_fpr);
    }
    if grid.is_none() && multiclass.is_none() {
        return probability::average_precision_score(&column.truth, &column.scores, None);
    }
    let curve = raw_curve(column, grid, false, multiclass)?;
    let clean = |number: f64| {
        if grid.is_some() && number.is_nan() {
            0.0
        } else {
            number
        }
    };
    Ok(curve
        .second
        .windows(2)
        .zip(curve.first)
        .map(|(recall, precision)| (clean(recall[0]) - clean(recall[1])) * clean(precision))
        .sum())
}

fn ordered(left: &f64, right: &f64) -> Ordering {
    match (left.is_nan(), right.is_nan()) {
        (false, false) => left.total_cmp(right),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (true, true) => Ordering::Equal,
    }
}

fn macro_curve(curves: &[Curve], roc: bool) -> Result<Curve> {
    let mut first: Vec<_> = curves
        .iter()
        .flat_map(|curve| curve.first.iter().copied())
        .collect();
    let mut thresholds: Vec<_> = curves
        .iter()
        .flat_map(|curve| curve.thresholds.iter().copied())
        .collect();
    first.sort_by(ordered);
    thresholds.sort_by(ordered);
    if roc {
        thresholds.reverse();
    }
    let mut second = vec![0.0; first.len()];
    for curve in curves {
        if curve.first.len() < 2 {
            return Err(MetricError::new(
                "macro curves need at least two points per class",
            ));
        }
        let mut sorted: Vec<_> = curve
            .first
            .iter()
            .copied()
            .filter(|value| !value.is_nan())
            .collect();
        sorted.sort_by(ordered);
        let width = curve.first.len();
        for (&x, result) in first.iter().zip(&mut second) {
            let index = sorted
                .partition_point(|&value| value <= x)
                .saturating_sub(1)
                .min(width - 2);
            let (left, right) = (curve.first[index], curve.first[index + 1]);
            let (low_y, high_y) = (curve.second[index], curve.second[index + 1]);
            let slope = safe_ratio(high_y - low_y, right - left);
            *result += slope * x + (low_y - slope * left);
        }
    }
    for result in &mut second {
        *result /= curves.len() as f64;
    }
    Ok(Curve {
        first,
        second,
        thresholds,
    })
}

fn calibration(input: &Input, task: Task, bins: usize, norm: CalibrationNorm) -> Result<f64> {
    if matches!(task, Task::Multilabel(_)) || bins == 0 {
        return Err(MetricError::new(
            "calibration needs binary or multiclass input and a positive bin count",
        ));
    }
    let bin_count = bins
        .checked_add(1)
        .ok_or_else(|| MetricError::new("bin count is too large"))?;
    let mut aggregates = Vec::new();
    aggregates
        .try_reserve_exact(bin_count)
        .map_err(|_| MetricError::new("bin count is too large"))?;
    aggregates.resize(bin_count, (0.0, 0.0, 0.0));
    let multiclass = matches!(task, Task::Multiclass(_));
    let confidence_precision = |value: f64| {
        if multiclass {
            f64::from(value as f32)
        } else {
            value
        }
    };
    let boundaries: Vec<_> = (0..=bins)
        .map(|index| confidence_precision(index as f64 / bins as f64))
        .collect();
    for (&label, row) in input
        .targets
        .iter()
        .zip(input.scores.chunks_exact(input.classes))
    {
        let mut predicted = 0;
        for i in 1..row.len() {
            if row[i] > row[predicted] {
                predicted = i;
            }
        }
        let probability = confidence_precision(row[predicted]);
        let correct = if multiclass {
            predicted as i64 == label
        } else {
            label == 1
        };
        let bin = boundaries.partition_point(|&boundary| boundary <= probability) - 1;
        let (count, confidence, accuracy) = &mut aggregates[bin];
        *count += 1.0;
        *confidence += probability;
        *accuracy += f64::from(correct);
    }
    let total = input.targets.len() as f64;
    let mut loss = 0.0_f64;
    for (count, confidence, accuracy) in aggregates {
        if count == 0.0 {
            continue;
        }
        let gap = ((confidence - accuracy) / count).abs();
        match norm {
            CalibrationNorm::L1 => loss += gap * count / total,
            CalibrationNorm::L2 => loss += gap.powi(2) * count / total,
            CalibrationNorm::Max => loss = loss.max(gap),
        }
    }
    Ok(match norm {
        CalibrationNorm::Max => loss,
        CalibrationNorm::L2 => loss.sqrt(),
        CalibrationNorm::L1 if total == 0.0 => f64::NAN,
        CalibrationNorm::L1 => loss,
    })
}

/// Evaluate one scoring task on dense tensors with batch and class axes first.
pub fn evaluate(
    task: Task,
    metric: Metric,
    target: Tensor<'_, i64>,
    scores: Tensor<'_, f64>,
    options: Options<'_>,
) -> Result<Output> {
    if options
        .max_fpr
        .is_some_and(|cutoff| !(cutoff > 0.0 && cutoff <= 1.0))
    {
        return Err(MetricError::new("max_fpr must be in (0, 1]"));
    }
    let input = prepare(task, target, scores, options.ignore_index)?;
    if metric == Metric::Calibration {
        return calibration(&input, task, options.n_bins, options.norm).map(Output::Scalar);
    }
    let columns = columns(&input, task, options.ignore_index);
    let grid = threshold_values(options.thresholds)?;
    let grid = grid.as_deref();
    let multiclass =
        matches!(task, Task::Multiclass(_)).then(|| input.targets.iter().all(|&label| label == 0));
    let roc = matches!(metric, Metric::Roc | Metric::Auroc);
    let curve = matches!(metric, Metric::Roc | Metric::PrecisionRecall);
    if matches!(task, Task::Binary) || options.average == Average::Micro {
        let column = if columns.len() == 1 {
            columns.into_iter().next().expect("binary has one column")
        } else {
            let mut pooled = Column::default();
            for column in columns {
                pooled.truth.extend(column.truth);
                pooled.scores.extend(column.scores);
            }
            pooled
        };
        return if curve {
            raw_curve(&column, grid, roc, None).map(Output::Curve)
        } else {
            area_score(metric, &column, grid, None, options.max_fpr).map(Output::Scalar)
        };
    }
    if curve {
        let curves = columns
            .iter()
            .map(|column| raw_curve(column, grid, roc, multiclass))
            .collect::<Result<Vec<_>>>()?;
        return match options.average {
            Average::Macro => macro_curve(&curves, roc).map(Output::Curve),
            _ => Ok(Output::Curves {
                individual: curves,
                shared_thresholds: grid.is_some(),
            }),
        };
    }
    let mut values = Vec::with_capacity(columns.len());
    let (mut sum, mut total) = (0.0, 0.0);
    for column in columns {
        let score = area_score(metric, &column, grid, multiclass, None)?;
        values.push(score);
        if score.is_nan() {
            continue;
        }
        let weight = if options.average == Average::Weighted {
            column.support() as f64
        } else {
            1.0
        };
        sum += weight * score;
        total += weight;
    }
    Ok(match options.average {
        Average::PerClass => Output::PerClass(values),
        Average::Weighted => Output::Scalar(safe_ratio(sum, total)),
        _ => Output::Scalar(sum / total),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fully_masked_calibration_preserves_norm_specific_results() {
        let target = Tensor {
            shape: &[2],
            data: &[-1, -1],
        };
        let prediction = Tensor {
            shape: &[2],
            data: &[0.3, 0.8],
        };
        let settings = Options {
            ignore_index: Some(-1),
            norm: CalibrationNorm::L2,
            ..Default::default()
        };
        let Output::Scalar(value) = evaluate(
            Task::Binary,
            Metric::Calibration,
            target,
            prediction,
            settings,
        )
        .unwrap() else {
            panic!("binary calibration returns one score");
        };
        assert_eq!(value, 0.0);
        let settings = Options {
            norm: CalibrationNorm::L1,
            ..settings
        };
        let Output::Scalar(value) = evaluate(
            Task::Binary,
            Metric::Calibration,
            target,
            prediction,
            settings,
        )
        .unwrap() else {
            panic!("binary calibration returns one score");
        };
        assert!(value.is_nan());
    }

    fn close(value: f64, expected: f64) {
        assert!((value - expected).abs() < 1e-12, "{value} != {expected}");
    }

    #[test]
    fn fixed_precision_recall_preserves_undefined_precision() {
        let target = Tensor {
            shape: &[4],
            data: &[0, 0, 1, 1],
        };
        let predictions = Tensor {
            shape: &[4],
            data: &[0.1, 0.4, 0.35, 0.8],
        };
        let options = Options {
            thresholds: Thresholds::Linear(3),
            ..Default::default()
        };
        let Output::Curve(curve) = evaluate(
            Task::Binary,
            Metric::PrecisionRecall,
            target,
            predictions,
            options,
        )
        .unwrap() else {
            panic!("binary precision-recall must return one curve");
        };
        assert_eq!(curve.thresholds, [0.0, 0.5, 1.0]);
        assert_eq!(curve.second, [1.0, 0.5, 0.0, 0.0]);
        assert!(curve.first[2].is_nan());
        let Output::Scalar(ap) = evaluate(
            Task::Binary,
            Metric::AveragePrecision,
            target,
            predictions,
            options,
        )
        .unwrap() else {
            panic!("binary average precision must return a scalar");
        };
        close(ap, 0.75);
    }

    #[test]
    fn partial_auroc_applies_standardized_correction() {
        let target = Tensor {
            shape: &[4],
            data: &[0, 0, 1, 1],
        };
        let predictions = Tensor {
            shape: &[4],
            data: &[0.1, 0.4, 0.35, 0.8],
        };
        let options = Options {
            max_fpr: Some(0.5),
            ..Default::default()
        };
        let Output::Scalar(value) =
            evaluate(Task::Binary, Metric::Auroc, target, predictions, options).unwrap()
        else {
            panic!("binary AUROC must return a scalar");
        };
        close(value, 2.0 / 3.0);
    }

    #[test]
    fn binary_masks_ignored_logits_before_normalizing() {
        let target = Tensor {
            shape: &[3],
            data: &[-1, 0, 1],
        };
        let predictions = Tensor {
            shape: &[3],
            data: &[-2.0, 0.1, 0.4],
        };
        let options = Options {
            ignore_index: Some(-1),
            n_bins: 2,
            ..Default::default()
        };
        let Output::Scalar(value) = evaluate(
            Task::Binary,
            Metric::Calibration,
            target,
            predictions,
            options,
        )
        .unwrap() else {
            panic!("calibration must return a scalar");
        };
        close(value, 0.25);
    }

    #[test]
    fn fixed_thresholds_use_torchmetrics_default_precision() {
        let target = Tensor {
            shape: &[4],
            data: &[0, 1, 0, 1],
        };
        let predictions = Tensor {
            shape: &[4],
            data: &[0.1, 0.2, 0.5, 0.7],
        };
        let options = Options {
            thresholds: Thresholds::Linear(6),
            ..Default::default()
        };
        let Output::Scalar(value) = evaluate(
            Task::Binary,
            Metric::AveragePrecision,
            target,
            predictions,
            options,
        )
        .unwrap() else {
            panic!("average precision must return a scalar");
        };
        close(value, 0.75);
    }
}
