use crate::{Options, Value};
use rustscore_core::directional::{self, DirectionalScore};
use rustscore_core::{MetricError, Result};

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let score = match name {
        "mean_directional_accuracy" => DirectionalScore::Accuracy {
            reward: options.number("reward", 1.0)?,
            penalty: options.number("penalty", 0.0)?,
        },
        "mean_directional_value" => DirectionalScore::Value,
        "mean_directional_percentage_value" => DirectionalScore::PercentageValue,
        _ => {
            return Err(MetricError::new(format!(
                "unknown directional forecast metric: {name}"
            )))
        }
    };
    Ok(directional::directional_score(&y_true.numbers()?, &y_pred.numbers()?, score)?.into())
}
