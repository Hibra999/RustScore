use crate::{Options, Value};
use rustscore_core::regression_extra::{self, SmapeVariant};
use rustscore_core::{MetricError, Result};

fn dimensions(shape: &[usize]) -> Result<(usize, usize)> {
    match *shape {
        [rows] => Ok((rows, 1)),
        [rows, columns] => Ok((rows, columns)),
        _ => Err(MetricError::new(
            "targets and predictions must be vectors or matrices",
        )),
    }
}

fn reduce(scores: Vec<f64>, options: &Options<'_>) -> Result<Value> {
    let multioutput = options.get("multioutput");
    match multioutput {
        Value::Text(value) if value == "raw_values" => Ok(scores.into()),
        Value::Null => Ok((scores.iter().sum::<f64>() / scores.len() as f64).into()),
        Value::Text(value) if value == "uniform_average" => {
            Ok((scores.iter().sum::<f64>() / scores.len() as f64).into())
        }
        weights @ Value::Array(_) => {
            let weights = weights.numbers()?;
            let total = weights.iter().sum::<f64>();
            if weights.len() != scores.len()
                || !total.is_finite()
                || total <= 0.0
                || weights.iter().any(|weight| *weight < 0.0)
            {
                return Err(MetricError::new(
                    "multioutput weights must be nonnegative and have a positive finite sum",
                ));
            }
            Ok(scores
                .iter()
                .zip(weights)
                .map(|(score, weight)| score * (weight / total))
                .sum::<f64>()
                .into())
        }
        _ => Err(MetricError::new(
            "multioutput must be raw_values, uniform_average, or per-output weights",
        )),
    }
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let (truth_shape, truth) = y_true.numeric_array()?;
    let (prediction_shape, prediction) = y_pred.numeric_array()?;
    let (rows, columns) = dimensions(&truth_shape)?;
    if dimensions(&prediction_shape)? != (rows, columns) {
        return Err(MetricError::new(
            "targets and predictions must have the same shape",
        ));
    }
    let weights = match options.get("sample_weights") {
        Value::Null => None,
        values => Some(values.numbers()?),
    };
    let weights = weights.as_deref();
    match name {
        "smape" => {
            let variant =
                match options.text("variant", "yardstick")? {
                    "yardstick" => SmapeVariant::Yardstick,
                    "evaluate" => SmapeVariant::Evaluate,
                    "torchmetrics" => SmapeVariant::TorchMetrics,
                    "allmetrics" => SmapeVariant::AllMetrics,
                    _ => return Err(MetricError::new(
                        "SMAPE variant must be yardstick, evaluate, torchmetrics, or allmetrics",
                    )),
                };
            return reduce(
                regression_extra::smape(&truth, &prediction, columns, weights, variant)?,
                options,
            );
        }
        "d2_pinball_score" | "d2_absolute_error_score" => {
            let alpha = if name == "d2_pinball_score" {
                options.number("alpha", 0.5)?
            } else {
                0.5
            };
            let scores =
                regression_extra::d2_pinball_score(&truth, &prediction, columns, alpha, weights)?;
            return if rows == 1 {
                Ok(f64::NAN.into())
            } else {
                reduce(scores, options)
            };
        }
        _ => {}
    }
    if columns != 1 {
        return Err(MetricError::new(
            "this regression metric accepts one output per observation",
        ));
    }
    let value = match name.strip_suffix("_vec").unwrap_or(name) {
        "rpd" => regression_extra::rpd(&truth, &prediction, weights)?,
        "rpiq" => regression_extra::rpiq(&truth, &prediction, weights)?,
        "rmse_relative" => regression_extra::rmse_relative(&truth, &prediction, weights)?,
        "relative_absolute_error" => {
            regression_extra::relative_absolute_error(&truth, &prediction, weights)?
        }
        "mean_poisson_deviance" => regression_extra::deviance(&truth, &prediction, 1.0, weights)?,
        "mean_gamma_deviance" => regression_extra::deviance(&truth, &prediction, 2.0, weights)?,
        "d2_tweedie_score" => regression_extra::d2_tweedie_score(
            &truth,
            &prediction,
            options.number("power", 0.0)?,
            weights,
        )?,
        _ => {
            return Err(MetricError::new(format!(
                "unknown regression metric: {name}"
            )))
        }
    };
    Ok(value.into())
}
