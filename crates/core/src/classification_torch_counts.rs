//! Count-based outputs and agreement metrics shared by TorchMetrics tasks.

use super::{divide, Average, Count, Metric, Options, Task, Value};
use crate::{MetricError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixNormalization {
    None,
    True,
    Predicted,
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KappaWeights {
    None,
    Linear,
    Quadratic,
}

pub(super) fn statistics(rows: Vec<Vec<Count>>, task: Task, options: Options) -> Value {
    let one = |count: Count| {
        let tp = count.matched;
        let fp = count.false_positive();
        let tn = count.negative() - fp;
        let fn_count = count.actual - tp;
        vec![tp, fp, tn, fn_count, count.actual]
    };
    if matches!(task, Task::Binary) {
        let scores: Vec<_> = rows.into_iter().map(|row| one(row[0])).collect();
        return if options.samplewise {
            Value::Matrix(scores)
        } else {
            Value::Vector(scores.into_iter().next().expect("one global row"))
        };
    }
    if options.average == Average::PerClass {
        let scores: Vec<_> = rows
            .into_iter()
            .map(|row| row.into_iter().map(one).collect())
            .collect();
        return if options.samplewise {
            Value::Tensor(scores)
        } else {
            Value::Matrix(scores.into_iter().next().expect("one global row"))
        };
    }
    let whole_support: f64 = rows.iter().flatten().map(|count| count.actual).sum();
    let scores: Vec<_> = rows
        .into_iter()
        .map(|row| {
            let mut totals = vec![0.0; 5];
            let support: f64 = if matches!(task, Task::Multilabel(_)) {
                whole_support
            } else {
                row.iter().map(|count| count.actual).sum()
            };
            let width = row.len() as f64;
            for count in row {
                let weight = match options.average {
                    Average::Micro => 1.0,
                    Average::Macro => 1.0 / width,
                    Average::Weighted => count.actual / support,
                    Average::PerClass => unreachable!("per-class counts do not aggregate"),
                };
                for (sum, value) in totals.iter_mut().zip(one(count)) {
                    *sum += weight * value;
                }
            }
            totals
        })
        .collect();
    if options.samplewise {
        Value::Matrix(scores)
    } else {
        Value::Vector(scores.into_iter().next().expect("one global row"))
    }
}

pub(super) fn binary_matrix(count: Count) -> Vec<Vec<f64>> {
    let tp = count.matched;
    let fp = count.false_positive();
    vec![vec![count.negative() - fp, fp], vec![count.actual - tp, tp]]
}

pub(super) fn square(classes: usize) -> Result<Vec<Vec<f64>>> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(classes)
        .map_err(|_| MetricError::new("confusion matrix is too large"))?;
    for _ in 0..classes {
        let mut row = Vec::new();
        row.try_reserve_exact(classes)
            .map_err(|_| MetricError::new("confusion matrix is too large"))?;
        row.resize(classes, 0.0);
        rows.push(row);
    }
    Ok(rows)
}

fn marginals(matrix: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let mut truth = vec![0.0; matrix.len()];
    let mut predicted = truth.clone();
    for (i, row) in matrix.iter().enumerate() {
        for (column, &count) in predicted.iter_mut().zip(row) {
            truth[i] += count;
            *column += count;
        }
    }
    (truth, predicted)
}

fn normalize(matrix: &mut [Vec<f64>], normalization: MatrixNormalization) {
    if normalization == MatrixNormalization::None {
        return;
    }
    let (truth, prediction) = marginals(matrix);
    let total = truth.iter().sum();
    for (i, row) in matrix.iter_mut().enumerate() {
        for (j, count) in row.iter_mut().enumerate() {
            let denominator = match normalization {
                MatrixNormalization::True => truth[i],
                MatrixNormalization::Predicted => prediction[j],
                MatrixNormalization::All => total,
                MatrixNormalization::None => {
                    unreachable!("raw counts are returned before normalization")
                }
            };
            *count = divide(*count, denominator, 0.0);
        }
    }
}

fn matthews(matrix: &[Vec<f64>]) -> f64 {
    let binary = if matrix.len() == 2 {
        let (tn, fp, fn_count, tp) = (matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1]);
        if tp + tn > 0.0 && fp + fn_count == 0.0 {
            return 1.0;
        }
        if tp + tn == 0.0 && fp + fn_count > 0.0 {
            return -1.0;
        }
        Some((tn, fp, fn_count, tp))
    } else {
        None
    };
    let (truth, prediction) = marginals(matrix);
    let total: f64 = truth.iter().sum();
    let diagonal: f64 = matrix.iter().enumerate().map(|(i, row)| row[i]).sum();
    let products: f64 = truth.iter().zip(&prediction).map(|(&a, &b)| a * b).sum();
    let variance = |values: &[f64]| total * total - values.iter().map(|x| x * x).sum::<f64>();
    let denominator = variance(&truth) * variance(&prediction);
    if denominator > 0.0 {
        return (diagonal * total - products) / denominator.sqrt();
    }
    let Some((tn, fp, fn_count, tp)) = binary else {
        return 0.0;
    };
    let epsilon = f64::from(f32::EPSILON);
    let numerator = if fn_count == 0.0 && tn == 0.0 {
        epsilon.sqrt() * (tp - fp)
    } else if fp == 0.0 && tn == 0.0 {
        epsilon.sqrt() * (tp - fn_count)
    } else if tp == 0.0 && fn_count == 0.0 {
        epsilon.sqrt() * (tn - fp)
    } else if tp == 0.0 && fp == 0.0 {
        epsilon.sqrt() * (tn - fn_count)
    } else if tp == 0.0 {
        tn - fp * fn_count
    } else if tn == 0.0 {
        tp - fp * fn_count
    } else if fp == 0.0 || fn_count == 0.0 {
        tp * tn
    } else {
        return 0.0;
    };
    let denominator = (tp + fp + epsilon)
        * (tp + fn_count + epsilon)
        * (tn + fp + epsilon)
        * (tn + fn_count + epsilon);
    numerator / denominator.sqrt()
}

fn kappa(matrix: &[Vec<f64>], weights: KappaWeights) -> f64 {
    let (truth, prediction) = marginals(matrix);
    let total: f64 = truth.iter().sum();
    let (mut observed, mut expected) = (0.0, 0.0);
    for (i, row) in matrix.iter().enumerate() {
        for (j, &count) in row.iter().enumerate() {
            let distance = i.abs_diff(j) as f64;
            let weight = match weights {
                KappaWeights::None => f64::from(i != j),
                KappaWeights::Linear => distance,
                KappaWeights::Quadratic => distance * distance,
            };
            observed += count * weight;
            expected += truth[i] * prediction[j] / total * weight;
        }
    }
    1.0 - observed / expected
}

pub(super) fn from_matrices(task: Task, metric: Metric, mut matrices: Vec<Vec<Vec<f64>>>) -> Value {
    match metric {
        Metric::ConfusionMatrix(normalization) => {
            for matrix in &mut matrices {
                normalize(matrix, normalization);
            }
            if matches!(task, Task::Multilabel(_)) {
                Value::Tensor(matrices)
            } else {
                Value::Matrix(matrices.pop().expect("one confusion matrix"))
            }
        }
        Metric::Matthews => {
            let matrix = if matches!(task, Task::Multilabel(_)) {
                let mut pooled = vec![vec![0.0; 2]; 2];
                for matrix in matrices {
                    for (pooled, row) in pooled.iter_mut().zip(matrix) {
                        for (sum, count) in pooled.iter_mut().zip(row) {
                            *sum += count;
                        }
                    }
                }
                pooled
            } else {
                matrices.pop().expect("one confusion matrix")
            };
            Value::Scalar(matthews(&matrix))
        }
        Metric::CohenKappa(weights) => Value::Scalar(kappa(&matrices[0], weights)),
        _ => unreachable!("this metric does not reduce a confusion matrix"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classification_torch::{evaluate, Predictions, Tensor};

    #[test]
    fn binary_confusions_mask_ignored_scores_before_inferring_logits() {
        let truth = Tensor {
            shape: &[3],
            data: &[-1, 0, 1],
        };
        let scores = Predictions::Scores(Tensor {
            shape: &[3],
            data: &[-2.0, 0.3, 0.4],
        });
        let settings = Options {
            ignore_index: Some(-1),
            ..Default::default()
        };
        let Value::Matrix(matrix) = evaluate(
            Task::Binary,
            Metric::ConfusionMatrix(MatrixNormalization::None),
            truth,
            scores,
            settings,
        )
        .unwrap() else {
            panic!("binary confusion must return a matrix");
        };
        assert_eq!(matrix, [vec![1.0, 0.0], vec![1.0, 0.0]]);
        let Value::Vector(counts) =
            evaluate(Task::Binary, Metric::StatScores, truth, scores, settings).unwrap()
        else {
            panic!("binary stat scores must return one vector");
        };
        assert_eq!(counts, [1.0, 1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn multiclass_kappa_and_matthews_share_marginal_counts() {
        let matrix = [
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 1.0],
            vec![1.0, 0.0, 1.0],
        ];
        assert!((kappa(&matrix, KappaWeights::Quadratic) - 2.0 / 7.0).abs() < 1e-12);
        assert_eq!(matthews(&matrix), 7.0 / 16.0);
        assert_eq!(matthews(&[vec![0.0, 0.0], vec![0.0, 4.0]]), 1.0);
    }
}
