use crate::{Options, Value};
use rustscore_core::torch_regression::{self, Divergence, Normalization};
use rustscore_core::{MetricError, Result};

pub fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "continuous_ranked_probability_score"
            | "crps"
            | "critical_success_index"
            | "csi"
            | "jensen_shannon_divergence"
            | "jsd"
            | "kl_divergence"
            | "kld"
            | "minkowski_distance"
            | "normalized_root_mean_squared_error"
            | "nrmse"
            | "torchmetrics_relative_squared_error"
            | "weighted_mean_absolute_percentage_error"
            | "wmape"
    )
}

fn number_or_infinity(value: &Value) -> Result<f64> {
    match value {
        Value::Float(value) if value.is_infinite() => Ok(*value),
        value => value.number(),
    }
}

fn log_probabilities(value: &Value) -> Result<Vec<Vec<f64>>> {
    value
        .array()?
        .iter()
        .map(|row| row.array()?.iter().map(number_or_infinity).collect())
        .collect()
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    match name {
        "continuous_ranked_probability_score" | "crps" => {
            return Ok(torch_regression::continuous_ranked_probability_score(
                &y_true.numbers()?,
                &y_pred.matrix()?,
            )?
            .into());
        }
        "jensen_shannon_divergence" | "jsd" | "kl_divergence" | "kld" => {
            let kind = if matches!(name, "kl_divergence" | "kld") {
                Divergence::KullbackLeibler
            } else {
                Divergence::JensenShannon
            };
            let log_prob = options.boolean("log_prob", false)?;
            let read = if log_prob {
                log_probabilities
            } else {
                Value::matrix
            };
            let scores = torch_regression::distribution_divergence(
                kind,
                &read(y_true)?,
                &read(y_pred)?,
                log_prob,
            )?;
            return match options.text("reduction", "mean")? {
                "mean" => Ok((scores.iter().sum::<f64>() / scores.len() as f64).into()),
                "sum" => Ok(scores.iter().sum::<f64>().into()),
                "none" => Ok(scores.into()),
                _ => Err(MetricError::new("reduction must be mean, sum, or none")),
            };
        }
        _ => {}
    }
    let (shape, truth) = y_true.numeric_array()?;
    let (predicted_shape, pred) = y_pred.numeric_array()?;
    if shape != predicted_shape {
        return Err(MetricError::new("inputs must have the same shape"));
    }
    match name {
        "critical_success_index" | "csi" => {
            let threshold = number_or_infinity(options.get("threshold"))?;
            let axis = match options.get("keep_sequence_dim") {
                Value::Null => None,
                value => Some(value.usize()?),
            };
            let scores =
                torch_regression::critical_success_index(&truth, &pred, &shape, threshold, axis)?;
            if axis.is_some() && shape.len() > 1 {
                Ok(scores.into())
            } else {
                Ok(scores[0].into())
            }
        }
        "minkowski_distance" => {
            let p = number_or_infinity(options.get("p"))?;
            Ok(torch_regression::minkowski_distance(&truth, &pred, p)?.into())
        }
        "normalized_root_mean_squared_error" | "nrmse" => {
            let normalization = match options.text("normalization", "mean")? {
                "mean" => Normalization::Mean,
                "range" => Normalization::Range,
                "std" => Normalization::Std,
                "l2" => Normalization::L2,
                _ => {
                    return Err(MetricError::new(
                        "normalization must be mean, range, std, or l2",
                    ))
                }
            };
            let outputs = options.usize("num_outputs", 1)?;
            if outputs == 0 || (outputs > 1 && (shape.len() != 2 || shape.get(1) != Some(&outputs)))
            {
                return Err(MetricError::new(
                    "num_outputs must be one or match the matrix column count",
                ));
            }
            let scores = torch_regression::normalized_root_mean_squared_error(
                &truth,
                &pred,
                outputs,
                normalization,
            )?;
            if outputs == 1 {
                Ok(scores[0].into())
            } else {
                Ok(scores.into())
            }
        }
        "torchmetrics_relative_squared_error" => {
            if shape.len() > 2 {
                return Err(MetricError::new(
                    "relative squared error requires vectors or matrices",
                ));
            }
            let columns = shape.get(1).copied().unwrap_or(1);
            Ok(torch_regression::relative_squared_error(
                &truth,
                &pred,
                columns,
                options.boolean("squared", true)?,
            )?
            .into())
        }
        "weighted_mean_absolute_percentage_error" | "wmape" => {
            Ok(torch_regression::weighted_mean_absolute_percentage_error(&truth, &pred)?.into())
        }
        _ => Err(MetricError::new(format!(
            "unknown TorchMetrics regression metric: {name}"
        ))),
    }
}
