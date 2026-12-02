use super::{average_method, labels};
use crate::{Options, Value};
use rustscore_core::clustering::{
    self,
    torch::{self, PartitionScore},
};
use rustscore_core::{MetricError, Result};

pub(super) fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "torchmetrics_adjusted_rand_score"
            | "torchmetrics_rand_score"
            | "torchmetrics_fowlkes_mallows_index"
            | "torchmetrics_mutual_info_score"
            | "torchmetrics_adjusted_mutual_info_score"
            | "torchmetrics_normalized_mutual_info_score"
            | "torchmetrics_homogeneity_score"
            | "torchmetrics_completeness_score"
            | "torchmetrics_v_measure_score"
            | "torchmetrics_calinski_harabasz_score"
            | "torchmetrics_davies_bouldin_score"
    )
}

pub(super) fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    if matches!(
        name,
        "torchmetrics_calinski_harabasz_score" | "torchmetrics_davies_bouldin_score"
    ) {
        let features = y_true.matrix()?;
        let labels = labels(y_pred)?;
        return if name == "torchmetrics_calinski_harabasz_score" {
            clustering::calinski_harabasz_index(&features, &labels)
        } else {
            clustering::sklearn::davies_bouldin_score(&features, &labels)
        }
        .map(Value::from);
    }
    let target = labels(y_true)?;
    let prediction = labels(y_pred)?;
    let empty = target.is_empty() && prediction.is_empty();
    match name {
        "torchmetrics_adjusted_rand_score" if empty => return Ok(1.0.into()),
        "torchmetrics_rand_score" if empty => return Ok(1.0.into()),
        "torchmetrics_fowlkes_mallows_index" | "torchmetrics_mutual_info_score" if empty => {
            return Ok(0.0.into())
        }
        "torchmetrics_adjusted_rand_score" => {
            return clustering::adjusted_rand_index(&target, &prediction).map(Value::from)
        }
        "torchmetrics_rand_score" => {
            return clustering::rand_score(&target, &prediction).map(Value::from)
        }
        "torchmetrics_fowlkes_mallows_index" => {
            return clustering::fowlkes_mallows_score(&target, &prediction).map(Value::from)
        }
        "torchmetrics_mutual_info_score" => {
            return clustering::mutual_information(&target, &prediction).map(Value::from)
        }
        _ => {}
    }
    let metric = match name {
        "torchmetrics_homogeneity_score" => PartitionScore::Homogeneity,
        "torchmetrics_completeness_score" => PartitionScore::Completeness,
        "torchmetrics_v_measure_score" => PartitionScore::VMeasure {
            beta: options.number("beta", 1.0)?,
        },
        "torchmetrics_adjusted_mutual_info_score" | "torchmetrics_normalized_mutual_info_score" => {
            PartitionScore::Information {
                average: average_method(options, "arithmetic")?,
                adjusted: name == "torchmetrics_adjusted_mutual_info_score",
            }
        }
        _ => return Err(MetricError::new("unknown TorchMetrics partition score")),
    };
    torch::score(&target, &prediction, metric).map(Value::from)
}
