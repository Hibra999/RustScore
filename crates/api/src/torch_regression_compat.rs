use crate::{Options, Value};
use rustscore_core::regression::{
    self, Multioutput, RegressionMetric, RegressionOptions, RegressionValue,
};
use rustscore_core::torch_regression_compat::{self, VarianceScore};
use rustscore_core::{MetricError, Result};

pub fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "torchmetrics_mean_absolute_error"
            | "torchmetrics_mean_squared_error"
            | "torchmetrics_mean_squared_log_error"
            | "log_cosh_error"
            | "torchmetrics_mean_absolute_percentage_error"
            | "torchmetrics_cosine_similarity"
            | "torchmetrics_r2_score"
            | "torchmetrics_explained_variance"
            | "tweedie_deviance_score"
    )
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let (shape, truth) = y_true.numeric_array()?;
    let (pred_shape, pred) = y_pred.numeric_array()?;
    if shape != pred_shape {
        return Err(MetricError::new("inputs must have the same numeric shape"));
    }
    let columns = shape.get(1).copied().unwrap_or(1);
    let mut squeeze = shape.len() < 2;
    let score = match name {
        "torchmetrics_mean_absolute_error" | "torchmetrics_mean_squared_error" => {
            let outputs = options.usize("num_outputs", 1)?;
            if outputs == 0 || (outputs > 1 && (shape.len() != 2 || columns != outputs)) {
                return Err(MetricError::new(
                    "num_outputs must be one or match the matrix column count",
                ));
            }
            let metric = if name == "torchmetrics_mean_absolute_error" {
                RegressionMetric::Mae
            } else {
                RegressionMetric::Mse {
                    squared: options.boolean("squared", true)?,
                }
            };
            squeeze = outputs == 1;
            regression::evaluate(
                metric,
                &truth,
                &pred,
                outputs,
                RegressionOptions {
                    multioutput: Multioutput::RawValues,
                    ..RegressionOptions::default()
                },
            )?
        }
        "torchmetrics_mean_squared_log_error" => {
            torch_regression_compat::mean_squared_log_error(&truth, &pred)?
        }
        "log_cosh_error" => {
            if !matches!(shape.len(), 1 | 2) {
                return Err(MetricError::new(
                    "log cosh error requires vectors or matrices",
                ));
            }
            squeeze = columns == 1;
            torch_regression_compat::log_cosh_error(&truth, &pred, columns)?
        }
        "torchmetrics_mean_absolute_percentage_error" => {
            return Ok(
                torch_regression_compat::mean_absolute_percentage_error(&truth, &pred)?.into(),
            );
        }
        "torchmetrics_cosine_similarity" => {
            if shape.len() != 2 {
                return Err(MetricError::new(
                    "paired cosine similarity requires two matrices",
                ));
            }
            let scores = torch_regression_compat::cosine_similarity(&truth, &pred, columns)?;
            return match options.text("reduction", "sum")? {
                "sum" => Ok(f64::from(scores.iter().sum::<f32>()).into()),
                "mean" => Ok(f64::from(scores.iter().sum::<f32>() / scores.len() as f32).into()),
                "none" => Ok(scores
                    .into_iter()
                    .map(f64::from)
                    .collect::<Vec<f64>>()
                    .into()),
                _ => Err(MetricError::new("reduction must be sum, mean, or none")),
            };
        }
        "torchmetrics_r2_score" | "torchmetrics_explained_variance" => {
            if !matches!(shape.len(), 1 | 2) {
                return Err(MetricError::new(
                    "variance scores require vectors or matrices",
                ));
            }
            let metric = if name == "torchmetrics_r2_score" {
                VarianceScore::RSquared {
                    adjusted: options.usize("adjusted", 0)?,
                }
            } else {
                VarianceScore::ExplainedVariance
            };
            let multioutput = match options.text("multioutput", "uniform_average")? {
                "uniform_average" => Multioutput::UniformAverage,
                "raw_values" => Multioutput::RawValues,
                "variance_weighted" => Multioutput::VarianceWeighted,
                _ => {
                    return Err(MetricError::new(
                        "multioutput must be uniform_average, raw_values, or variance_weighted",
                    ))
                }
            };
            torch_regression_compat::variance_score(metric, &truth, &pred, columns, multioutput)?
        }
        "tweedie_deviance_score" => regression::evaluate(
            RegressionMetric::Tweedie {
                power: options.number("power", 0.0)?,
                epsilon: 0.0,
                safe_log: false,
            },
            &truth,
            &pred,
            1,
            RegressionOptions::default(),
        )?,
        _ => {
            return Err(MetricError::new(format!(
                "unknown TorchMetrics regression variant: {name}"
            )))
        }
    };
    match score {
        RegressionValue::Scalar(value) => Ok(value.into()),
        RegressionValue::PerOutput(values) if squeeze => Ok(values[0].into()),
        RegressionValue::PerOutput(values) => Ok(values.into()),
        _ => Err(MetricError::new("unexpected regression output shape")),
    }
}
