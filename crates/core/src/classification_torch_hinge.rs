//! TorchMetrics hinge losses on dense binary and multiclass observations.

use super::{prepare_scores, Task, Tensor};
use crate::{MetricError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MulticlassMode {
    CrammerSinger,
    OneVsAll,
}

pub enum Loss {
    Scalar(f64),
    PerClass(Vec<f64>),
}

fn hinge(margin: f64, squared: bool) -> f64 {
    let loss = 1.0 - margin;
    if loss.is_nan() {
        return loss;
    }
    let loss = loss.max(0.0);
    if squared {
        loss.powi(2)
    } else {
        loss
    }
}

/// Binary hinge loss. Score values outside [0, 1] trigger sigmoid after filtering ignored targets.
pub fn binary_hinge_loss(
    target: Tensor<'_, i64>,
    scores: Tensor<'_, f64>,
    squared: bool,
    ignore_index: Option<i64>,
) -> Result<f64> {
    let input = prepare_scores(Task::Binary, target, scores, ignore_index)?;
    let total = input.targets.len() as f64;
    let sum = input
        .targets
        .into_iter()
        .zip(input.scores)
        .map(|(truth, score)| hinge(if truth == 1 { score } else { -score }, squared))
        .sum::<f64>();
    Ok(sum / total)
}

/// Multiclass hinge loss. Score values outside [0, 1] trigger per-row softmax after filtering.
pub fn multiclass_hinge_loss(
    target: Tensor<'_, i64>,
    scores: Tensor<'_, f64>,
    num_classes: usize,
    mode: MulticlassMode,
    squared: bool,
    ignore_index: Option<i64>,
) -> Result<Loss> {
    let input = prepare_scores(Task::Multiclass(num_classes), target, scores, ignore_index)?;
    let total = input.targets.len() as f64;
    let rows = input
        .targets
        .iter()
        .zip(input.scores.chunks_exact(num_classes));
    if mode == MulticlassMode::OneVsAll {
        let mut totals = vec![0.0; num_classes];
        for (&truth, scores) in rows {
            for (class, (&score, sum)) in scores.iter().zip(&mut totals).enumerate() {
                *sum += hinge(
                    if class == truth as usize {
                        score
                    } else {
                        -score
                    },
                    squared,
                );
            }
        }
        totals.iter_mut().for_each(|sum| *sum /= total);
        return Ok(Loss::PerClass(totals));
    }
    if input.targets.is_empty() {
        return Err(MetricError::new(
            "Crammer–Singer hinge needs at least one non-ignored observation",
        ));
    }
    let sum = rows
        .map(|(&truth, scores)| {
            let truth = truth as usize;
            let competing = scores
                .iter()
                .enumerate()
                .filter(|(class, _)| *class != truth)
                .map(|(_, &value)| value)
                .fold(f64::NEG_INFINITY, f64::max);
            hinge(scores[truth] - competing, squared)
        })
        .sum::<f64>();
    Ok(Loss::Scalar(sum / total))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignored_logits_do_not_trigger_binary_normalization() {
        let truth = Tensor {
            shape: &[3],
            data: &[0, 9, 1],
        };
        let scores = Tensor {
            shape: &[3],
            data: &[0.25, 5.0, 0.75],
        };
        assert_eq!(
            binary_hinge_loss(truth, scores, false, Some(9)).unwrap(),
            0.75
        );
    }

    #[test]
    fn binary_hinge_preserves_nan_and_normalizes_infinite_logits() {
        let target = Tensor {
            shape: &[2],
            data: &[1, 0],
        };
        let infinite = Tensor {
            shape: &[2],
            data: &[f64::INFINITY, f64::NEG_INFINITY],
        };
        assert_eq!(
            binary_hinge_loss(target, infinite, false, None).unwrap(),
            0.5
        );
        let nan = Tensor {
            shape: &[2],
            data: &[f64::NAN, 0.5],
        };
        assert!(binary_hinge_loss(target, nan, false, None)
            .unwrap()
            .is_nan());
    }

    #[test]
    fn multiclass_hinge_supports_class_axis_first_after_batch() {
        let truth = Tensor {
            shape: &[1, 2],
            data: &[0, 1],
        };
        let scores = Tensor {
            shape: &[1, 2, 2],
            data: &[0.75, 0.25, 0.25, 0.75],
        };
        let loss =
            multiclass_hinge_loss(truth, scores, 2, MulticlassMode::OneVsAll, true, None).unwrap();
        let Loss::PerClass(values) = loss else {
            panic!("expected one loss per class");
        };
        assert_eq!(values, [0.8125, 0.8125]);
    }
}
