use crate::{Options, Value};
use rustscore_core::forecasting::{
    self, IntervalScoreOptions, MaseMultioutput, MaseOptions, MissingQuantiles,
};
use rustscore_core::regression::RegressionValue;
use rustscore_core::{MetricError, Result};

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    match name {
        "mase" | "mean_absolute_scaled_error" => mase(y_true, y_pred, options),
        "weighted_interval_score" => weighted_interval_score(y_true, y_pred, options),
        _ => Err(MetricError::new(format!(
            "unknown forecasting metric: {name}"
        ))),
    }
}

fn mase(y_true: &Value, y_pred: &Value, options: &Options<'_>) -> Result<Value> {
    let (shape, truth) = y_true.numeric_array()?;
    let (prediction_shape, prediction) = y_pred.numeric_array()?;
    let training_value = options.get("training");
    if matches!(training_value, Value::Null) {
        return Err(MetricError::new("training is required for MASE"));
    }
    let (training_shape, training) = training_value.numeric_array()?;
    let width = |shape: &[usize]| match shape {
        [_] => Some(1),
        [_, columns] => Some(*columns),
        _ => None,
    };
    let columns = width(&shape)
        .filter(|&columns| {
            width(&prediction_shape) == Some(columns)
                && width(&training_shape) == Some(columns)
                && truth.len() == prediction.len()
        })
        .ok_or_else(|| {
            MetricError::new(
                "forecast and truth must match, and training must have the same output columns",
            )
        })?;
    let sample_weights = match options.get("sample_weights") {
        Value::Null => None,
        value => Some(value.numbers()?),
    };
    let output_weights;
    let multioutput = match options.get("multioutput") {
        value @ Value::Array(_) => {
            output_weights = value.numbers()?;
            MaseMultioutput::Weighted(&output_weights)
        }
        _ => match options.text("multioutput", "uniform_average")? {
            "uniform_average" => MaseMultioutput::UniformAverage,
            "raw_values" => MaseMultioutput::RawValues,
            _ => {
                return Err(MetricError::new(
                    "multioutput must be uniform_average, raw_values, or weights",
                ))
            }
        },
    };
    match forecasting::mase(
        &truth,
        &prediction,
        &training,
        columns,
        MaseOptions {
            periodicity: options.usize("periodicity", 1)?,
            sample_weights: sample_weights.as_deref(),
            multioutput,
        },
    )? {
        RegressionValue::Scalar(score) => Ok(score.into()),
        RegressionValue::PerOutput(scores) => Ok(scores.into()),
        _ => unreachable!("MASE returns a scalar or one score per output"),
    }
}

fn missing_numbers(value: &Value) -> Result<Vec<f64>> {
    value
        .array()?
        .iter()
        .map(|item| match item {
            Value::Null => Ok(f64::NAN),
            Value::Float(value) if value.is_nan() => Ok(*value),
            value => value.number(),
        })
        .collect()
}

fn weighted_interval_score(y_true: &Value, y_pred: &Value, options: &Options<'_>) -> Result<Value> {
    let truth = missing_numbers(y_true)?;
    let estimates = y_pred
        .array()?
        .iter()
        .map(missing_numbers)
        .collect::<Result<Vec<_>>>()?;
    let requested = match options.get("quantile_levels") {
        Value::Null => None,
        levels => Some(levels.numbers()?),
    };
    let (estimate_levels, requested_levels) = match options.get("estimate_quantile_levels") {
        Value::Null => (
            requested.ok_or_else(|| {
                MetricError::new(
            "quantile_levels or estimate_quantile_levels must identify the estimate columns",
        )
            })?,
            None,
        ),
        levels => (levels.numbers()?, requested),
    };
    let case_weights = match options.get("case_weights") {
        Value::Null => None,
        value => Some(missing_numbers(value)?),
    };
    let missing = match options.text("quantile_estimate_nas", "impute")? {
        "impute" => MissingQuantiles::Impute,
        "drop" => MissingQuantiles::Drop,
        "propagate" => MissingQuantiles::Propagate,
        _ => {
            return Err(MetricError::new(
                "quantile_estimate_nas must be impute, drop, or propagate",
            ))
        }
    };
    forecasting::weighted_interval_score(
        &truth,
        &estimates,
        &estimate_levels,
        IntervalScoreOptions {
            missing,
            quantile_levels: requested_levels.as_deref(),
            na_rm: options.boolean("na_rm", false)?,
            case_weights: case_weights.as_deref(),
        },
    )
    .map(Value::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_both_missing_representations() {
        let truth = vec![2.5, 2.5].into();
        let estimates = |missing| {
            Value::Array(vec![
                vec![1_i64, 2, 3, 4].into(),
                Value::Array(vec![1_i64.into(), 2_i64.into(), missing, 4_i64.into()]),
            ])
        };
        let arguments = [
            ("quantile_levels".to_owned(), vec![0.4, 0.6].into()),
            (
                "estimate_quantile_levels".to_owned(),
                vec![0.2, 0.4, 0.6, 0.8].into(),
            ),
            (
                "quantile_estimate_nas".to_owned(),
                Value::Text("drop".to_owned()),
            ),
        ];
        for missing in [Value::Null, Value::Float(f64::NAN)] {
            let score = evaluate(
                "weighted_interval_score",
                &truth,
                &estimates(missing),
                &Options(&arguments),
            )
            .unwrap();
            assert!((score.number().unwrap() - 0.4).abs() < 1e-12);
        }
    }
}
