//! Group confusion rates and TorchMetrics fairness ratios.

use crate::{
    classification_torch::{self, Metric, Options, Predictions, Task, Tensor, Value},
    MetricError, Result,
};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FairnessTask {
    DemographicParity,
    EqualOpportunity,
    Both,
}

#[derive(Clone, Copy, Debug)]
pub enum GroupMetric {
    StatRates(usize),
    Fairness(FairnessTask),
}

#[derive(Debug)]
pub enum GroupResult {
    StatRates(Vec<[f64; 4]>),
    Ratios(Vec<(String, f64)>),
}

fn zero_safe_divide(numerator: f64, denominator: f64) -> f64 {
    if denominator == 0.0 {
        0.0
    } else {
        numerator / denominator
    }
}

fn disparity(groups: &[[f64; 4]], name: &str, rate: impl Fn([f64; 4]) -> f64) -> (String, f64) {
    let (mut low, mut high) = ((0, f64::INFINITY), (0, f64::NEG_INFINITY));
    for (index, &counts) in groups.iter().enumerate() {
        let rate = rate(counts);
        if rate < low.1 {
            low = (index, rate);
        }
        if rate > high.1 {
            high = (index, rate);
        }
    }
    (
        format!("{name}_{}_{}", low.0, high.0),
        zero_safe_divide(low.1, high.1),
    )
}

/// Evaluate groups identified by one integer per batch element.
pub fn evaluate(
    metric: GroupMetric,
    target: Option<Tensor<'_, i64>>,
    predictions: Predictions<'_>,
    groups: &[i64],
    threshold: f64,
    ignore_index: Option<i64>,
) -> Result<GroupResult> {
    let (shape, count) = match predictions {
        Predictions::Labels(tensor) => (tensor.shape, tensor.data.len()),
        Predictions::Scores(tensor) => (tensor.shape, tensor.data.len()),
    };
    let Some(&samples) = shape.first() else {
        return Err(MetricError::new("group metrics require a batch axis"));
    };
    if groups.len() != samples
        || count == 0
        || shape
            .iter()
            .try_fold(1_usize, |total, &size| total.checked_mul(size))
            != Some(count)
    {
        return Err(MetricError::new(
            "provide one group ID per batch element and nonempty prediction data",
        ));
    }
    let mut grouped = BTreeMap::<_, [f64; 4]>::new();
    for &group in groups {
        grouped.entry(group).or_default();
    }
    let expected_count = match metric {
        GroupMetric::StatRates(count) => count,
        GroupMetric::Fairness(_) => grouped.len(),
    };
    if grouped
        .last_key_value()
        .is_some_and(|(&group, _)| usize::try_from(group).is_ok_and(|group| group > expected_count))
    {
        return Err(MetricError::new(
            "the largest group ID exceeds the group count",
        ));
    }
    let flattened = [samples, count / samples];
    let zero_targets;
    let truth = if matches!(
        metric,
        GroupMetric::Fairness(FairnessTask::DemographicParity)
    ) {
        zero_targets = vec![0; count];
        zero_targets.as_slice()
    } else {
        let target = target
            .ok_or_else(|| MetricError::new("target labels are required for this group metric"))?;
        if target.shape != shape || target.data.len() != count {
            return Err(MetricError::new("target and prediction shapes must match"));
        }
        target.data
    };
    let predictions = match predictions {
        Predictions::Labels(tensor) => Predictions::Labels(Tensor {
            shape: &flattened,
            data: tensor.data,
        }),
        Predictions::Scores(tensor) => Predictions::Scores(Tensor {
            shape: &flattened,
            data: tensor.data,
        }),
    };
    let settings = Options {
        threshold,
        ignore_index,
        samplewise: true,
        ..Default::default()
    };
    let Value::Matrix(stats) = classification_torch::evaluate(
        Task::Binary,
        Metric::StatScores,
        Tensor {
            shape: &flattened,
            data: truth,
        },
        predictions,
        settings,
    )?
    else {
        unreachable!("binary samplewise stat scores return a matrix");
    };
    for (&group, row) in groups.iter().zip(stats) {
        for (total, count) in grouped
            .get_mut(&group)
            .expect("known group")
            .iter_mut()
            .zip(row)
        {
            *total += count;
        }
    }
    let groups: Vec<_> = grouped.into_values().collect();
    Ok(match metric {
        GroupMetric::StatRates(_) => GroupResult::StatRates(
            groups
                .into_iter()
                .map(|counts| {
                    let total: f64 = counts.iter().sum();
                    counts.map(|count| count / total)
                })
                .collect(),
        ),
        GroupMetric::Fairness(task) => {
            let mut ratios = Vec::new();
            if task != FairnessTask::EqualOpportunity {
                ratios.push(disparity(&groups, "DP", |[tp, fp, tn, fn_count]| {
                    zero_safe_divide(tp + fp, tp + fp + tn + fn_count)
                }));
            }
            if task != FairnessTask::DemographicParity {
                ratios.push(disparity(&groups, "EO", |[tp, _, _, fn_count]| {
                    zero_safe_divide(tp, tp + fn_count)
                }));
            }
            GroupResult::Ratios(ratios)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_ratios_use_sorted_observed_groups() {
        let labels = Tensor {
            shape: &[4],
            data: &[1, 1, 0, 1],
        };
        let preds = Predictions::Labels(Tensor {
            shape: &[4],
            data: &[0, 1, 1, 1],
        });
        let GroupResult::Ratios(ratios) = evaluate(
            GroupMetric::Fairness(FairnessTask::Both),
            Some(labels),
            preds,
            &[2, 0, 2, 0],
            0.5,
            None,
        )
        .unwrap() else {
            panic!("ratios required");
        };
        assert_eq!(ratios, [("DP_1_0".into(), 0.5), ("EO_1_0".into(), 0.0)]);
    }
}
