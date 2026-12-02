use crate::{Options, Value};
use rustscore_core::regression::RegressionValue;
use rustscore_core::sklearn_regression::{self, Metric, Outputs};
use rustscore_core::{MetricError, Result};

pub fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "sklearn_mean_absolute_error"
            | "sklearn_max_error"
            | "sklearn_mean_squared_error"
            | "sklearn_root_mean_squared_error"
            | "sklearn_mean_absolute_percentage_error"
            | "sklearn_mean_squared_log_error"
            | "sklearn_root_mean_squared_log_error"
            | "sklearn_median_absolute_error"
            | "sklearn_mean_pinball_loss"
            | "sklearn_r2_score"
            | "sklearn_explained_variance_score"
            | "sklearn_mean_tweedie_deviance"
    )
}

fn dimensions(shape: &[usize]) -> Result<(usize, usize)> {
    match *shape {
        [rows] => Ok((rows, 1)),
        [rows, outputs] => Ok((rows, outputs)),
        _ => Err(MetricError::new("regression requires a vector or matrix")),
    }
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let metric = match name {
        "sklearn_mean_absolute_error" => Metric::Absolute,
        "sklearn_max_error" => Metric::Maximum,
        "sklearn_mean_squared_error" => Metric::Squared { root: false },
        "sklearn_root_mean_squared_error" => Metric::Squared { root: true },
        "sklearn_mean_absolute_percentage_error" => Metric::Percentage,
        "sklearn_mean_squared_log_error" => Metric::SquaredLog { root: false },
        "sklearn_root_mean_squared_log_error" => Metric::SquaredLog { root: true },
        "sklearn_median_absolute_error" => Metric::Median,
        "sklearn_mean_pinball_loss" => Metric::Pinball {
            alpha: options.number("alpha", 0.5)?,
        },
        "sklearn_r2_score" => Metric::RSquared {
            force_finite: options.boolean("force_finite", true)?,
        },
        "sklearn_explained_variance_score" => Metric::ExplainedVariance {
            force_finite: options.boolean("force_finite", true)?,
        },
        "sklearn_mean_tweedie_deviance" => Metric::Tweedie {
            power: options.number("power", 0.0)?,
        },
        _ => {
            return Err(MetricError::new(format!(
                "unknown scikit-learn regression metric: {name}"
            )))
        }
    };
    let (shape, truth) = y_true.numeric_array()?;
    let (prediction_shape, prediction) = y_pred.numeric_array()?;
    let dimensions_true = dimensions(&shape)?;
    if dimensions_true != dimensions(&prediction_shape)? {
        return Err(MetricError::new(
            "targets and predictions must have matching row and output counts",
        ));
    }
    let weights = match options.get("sample_weight") {
        Value::Null => None,
        value => Some(value.numbers()?),
    };
    let output_weights;
    let outputs = match options.get("multioutput") {
        Value::Null => Outputs::Uniform,
        Value::Array(value) => {
            output_weights = value
                .iter()
                .map(Value::number)
                .collect::<Result<Vec<_>>>()?;
            Outputs::Weighted(&output_weights)
        }
        value => match value.text()? {
            "raw_values" => Outputs::Raw,
            "uniform_average" => Outputs::Uniform,
            "variance_weighted" => Outputs::Variance,
            _ => return Err(MetricError::new("invalid multioutput aggregation")),
        },
    };
    match sklearn_regression::evaluate(
        metric,
        &truth,
        &prediction,
        dimensions_true.1,
        weights.as_deref(),
        outputs,
    )? {
        RegressionValue::Scalar(value) => Ok(value.into()),
        RegressionValue::PerOutput(values) => Ok(values.into()),
        _ => Err(MetricError::new("invalid regression output shape")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sklearn_options_preserve_shape_and_output_weights() {
        let truth = vec![
            vec![0.0, 4.0],
            vec![1.0, -0.5],
            vec![3.0, 2.0],
            vec![5.0, 8.0],
        ]
        .into();
        let prediction = vec![
            vec![1.0, 2.0],
            vec![2.0, -0.25],
            vec![7.0, 0.0],
            vec![9.0, 7.0],
        ]
        .into();
        let weighted_options = [
            ("sample_weight".into(), vec![0.0, 2.0, 1.0, 4.0].into()),
            ("multioutput".into(), vec![1.0, 3.0].into()),
        ];
        let rmsle = evaluate(
            "sklearn_root_mean_squared_log_error",
            &truth,
            &prediction,
            &Options(&weighted_options),
        )
        .unwrap()
        .number()
        .unwrap();
        assert!((rmsle - 0.4862130897757074).abs() < 1e-12);
        let raw_options = [("multioutput".into(), Value::Text("raw_values".to_owned()))];
        assert_eq!(
            evaluate(
                "sklearn_mean_absolute_error",
                &vec![1.0, 2.0].into(),
                &vec![vec![3.0], vec![4.0]].into(),
                &Options(&raw_options)
            )
            .unwrap()
            .numbers()
            .unwrap(),
            [2.0]
        );
        assert!(
            matches!(evaluate("sklearn_r2_score", &vec![vec![1.0,2.0]].into(), &vec![vec![2.0,3.0]].into(), &Options(&raw_options)).unwrap(), Value::Float(value) if value.is_nan())
        );
    }
}
