use super::{indicator_matrix, sample_weights};
use crate::{Options, Value};
use rustscore_core::{classification, MetricError, Result};

pub(super) fn evaluate_multilabel_ranking(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let truth = indicator_matrix(y_true.array()?)?;
    let scores = y_pred.matrix()?;
    let weights = sample_weights(options)?;
    let metric = match name {
        "coverage_error" => classification::coverage_error,
        "label_ranking_average_precision_score" => {
            classification::label_ranking_average_precision_score
        }
        "label_ranking_loss" => classification::label_ranking_loss,
        _ => {
            return Err(MetricError::new(format!(
                "unknown multilabel ranking metric: {name}"
            )))
        }
    };
    metric(&truth, &scores, weights.as_deref()).map(Value::from)
}
