use crate::{Options, Value};
use rustscore_core::regression::{
    Multioutput, Quantiles, Reduction, RegressionBaseline, RegressionMetric, RegressionOptions,
    RegressionValue,
};
use rustscore_core::{regression, MetricError, Result};

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let (shape, truth) = y_true.numeric_array()?;
    let (predicted_shape, prediction) = y_pred.numeric_array()?;
    if shape != predicted_shape || !matches!(shape.len(), 1 | 2) {
        return Err(MetricError::new(
            "regression inputs must be vectors or matrices of the same shape",
        ));
    }
    let columns = shape.get(1).copied().unwrap_or(1);
    let sample_weights = match options.get("sample_weights") {
        Value::Null => None,
        value => Some(value.numbers()?),
    };
    let multioutput = match options.text("multioutput", "uniform_average")? {
        "uniform_average" => Multioutput::UniformAverage,
        "raw_values" => Multioutput::RawValues,
        "variance_weighted" => Multioutput::VarianceWeighted,
        _ => return Err(MetricError::new("unknown multioutput reduction")),
    };
    let reduction = if matches!(
        name,
        "r_squared" | "adjusted_r_squared" | "explained_variance"
    ) {
        Reduction::Mean
    } else {
        match options.text("method", "mean")? {
            "mean" => Reduction::Mean,
            "sum" => Reduction::Sum,
            "none" => Reduction::None,
            _ => return Err(MetricError::new("method must be mean, sum, or none")),
        }
    };

    use RegressionMetric::*;
    let taus;
    let epsilon = |default| options.number("epsilon", default);
    let metric = match name {
        "mean_absolute_error" => Mae,
        "mean_squared_error" => Mse {
            squared: options.boolean("squared", true)?,
        },
        "root_mean_squared_error" => Mse { squared: false },
        "mean_absolute_percentage_error" => Mape {
            epsilon: epsilon(1e-10)?,
        },
        "mean_squared_log_error" | "root_mean_squared_log_error" => Msle {
            squared: name == "mean_squared_log_error" && options.boolean("squared", true)?,
            epsilon: epsilon(1e-15)?,
        },
        "mean_bias_deviation" => MeanBias {
            relative: options.boolean("relative", false)?,
        },
        "median_absolute_error" => MedianAbsoluteError {
            normal_scale: match options.text("scale", "mad")? {
                "mad" => false,
                "normal" => true,
                _ => return Err(MetricError::new("scale must be mad or normal")),
            },
        },
        "symmetric_mean_absolute_percentage_error" => Smape {
            epsilon: epsilon(1e-10)?,
        },
        "relative_squared_error" => RelativeSquaredError {
            baseline: match options.text("baseline", "mean")? {
                "mean" => RegressionBaseline::Mean,
                "median" => RegressionBaseline::Median,
                "constant" | "zero" => RegressionBaseline::Zero,
                _ => {
                    return Err(MetricError::new(
                        "baseline must be mean, median, or constant",
                    ));
                }
            },
            epsilon: epsilon(1e-10)?,
        },
        "r_squared" | "adjusted_r_squared" => {
            let adjusted = name == "adjusted_r_squared" || options.boolean("adjusted", false)?;
            let predictors = if adjusted {
                let value = options.get("n_features");
                if matches!(value, Value::Null) {
                    return Err(MetricError::new(
                        "n_features is required for adjusted R-squared",
                    ));
                }
                Some(value.usize()?)
            } else {
                None
            };
            RSquared {
                variance_ratio: match options.text("method", "standard")? {
                    "standard" => false,
                    "variance" => true,
                    _ => return Err(MetricError::new("method must be standard or variance")),
                },
                predictors,
                epsilon: epsilon(1e-10)?,
            }
        }
        "explained_variance" => ExplainedVariance {
            variance_ratio: match options.text("method", "standard")? {
                "standard" => false,
                "ratio" => true,
                _ => return Err(MetricError::new("method must be standard or ratio")),
            },
            epsilon: epsilon(1e-10)?,
        },
        "huber_loss" => Huber {
            delta: options.number("delta", 1.0)?,
        },
        "log_cosh_loss" => LogCosh {
            approximate: options.boolean("approximate", false)?,
        },
        "max_error" => MaxError {
            return_index: options.boolean("return_index", false)?,
        },
        "mean_tweedie_deviance" => Tweedie {
            power: options.number("p", 0.0)?,
            epsilon: epsilon(1e-10)?,
            safe_log: options.boolean("safe_log", true)?,
        },
        "mean_pinball_loss" => Pinball {
            quantiles: match options.get("tau") {
                value @ Value::Array(_) => {
                    let (tau_shape, values) = value.numeric_array()?;
                    if tau_shape != shape {
                        return Err(MetricError::new(
                            "tau array must match the shape of the regression inputs",
                        ));
                    }
                    taus = values;
                    Quantiles::Elementwise(&taus)
                }
                _ => Quantiles::Scalar(options.number("tau", 0.5)?),
            },
        },
        _ => {
            return Err(MetricError::new(format!(
                "unknown regression metric: {name}"
            )));
        }
    };

    let result = regression::evaluate(
        metric,
        &truth,
        &prediction,
        columns,
        RegressionOptions {
            sample_weights: sample_weights.as_deref(),
            reduction,
            multioutput,
        },
    )?;
    Ok(match result {
        RegressionValue::Scalar(value) => value.into(),
        RegressionValue::PerOutput(values) if shape.len() == 1 => values[0].into(),
        RegressionValue::PerOutput(values) => values.into(),
        RegressionValue::Elementwise(values) if shape.len() == 2 => values
            .chunks_exact(columns)
            .map(<[f64]>::to_vec)
            .collect::<Vec<_>>()
            .into(),
        RegressionValue::Elementwise(values) => values.into(),
        RegressionValue::Indexed { value, index } => {
            vec![Value::from(value), Value::from(index)].into()
        }
    })
}
