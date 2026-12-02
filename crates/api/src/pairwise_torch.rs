use crate::{Options, Value};
use rustscore_core::pairwise::torch::{self, Metric, Output, Reduction};
use rustscore_core::{MetricError, Result};

pub fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "pairwise_cosine_similarity"
            | "pairwise_euclidean_distance"
            | "pairwise_linear_similarity"
            | "pairwise_manhattan_distance"
            | "pairwise_minkowski_distance"
    )
}

pub fn evaluate(name: &str, x: &Value, y: &Value, options: &Options<'_>) -> Result<Value> {
    let metric = match name {
        "pairwise_cosine_similarity" => Metric::Cosine,
        "pairwise_euclidean_distance" => Metric::Euclidean,
        "pairwise_linear_similarity" => Metric::Linear,
        "pairwise_manhattan_distance" => Metric::Manhattan,
        "pairwise_minkowski_distance" => Metric::Minkowski {
            exponent: options.number("exponent", 2.0)?,
        },
        _ => {
            return Err(MetricError::new(format!(
                "unknown TorchMetrics pairwise metric: {name}"
            )))
        }
    };
    let reduction = match options.text("reduction", "none")? {
        "none" => Reduction::None,
        "sum" => Reduction::Sum,
        "mean" => Reduction::Mean,
        _ => {
            return Err(MetricError::new(
                "pairwise reduction must be none, sum, or mean",
            ))
        }
    };
    let zero_diagonal = match options.get("zero_diagonal") {
        Value::Null => None,
        value => Some(value.boolean()?),
    };
    let x = x.matrix()?;
    let y = match y {
        Value::Null => None,
        y => Some(y.matrix()?),
    };
    Ok(
        match torch::evaluate(&x, y.as_deref(), metric, reduction, zero_diagonal)? {
            Output::Matrix(rows) => rows.into(),
            Output::Reduced(rows) => rows.into(),
        },
    )
}
