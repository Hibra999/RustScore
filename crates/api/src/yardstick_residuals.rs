use crate::{Options, Value};
use rustscore_core::{
    yardstick_residuals::{self, ResidualMetric},
    MetricError, Result,
};

pub fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "yardstick_mae"
            | "yardstick_mse"
            | "yardstick_rmse"
            | "yardstick_mape"
            | "yardstick_msd"
            | "yardstick_huber_loss"
            | "yardstick_mase"
            | "yardstick_rsq_trad"
    )
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let remove = options.boolean("na_rm", true)?;
    let t = y_true.array()?;
    let p = y_pred.array()?;
    let weights = match options.get("case_weights") {
        Value::Null => None,
        value => Some(value.array()?),
    };
    if t.len() != p.len() || weights.is_some_and(|w| w.len() != t.len()) {
        return Err(MetricError::new(
            "truth, estimate, and case_weights must have equal lengths",
        ));
    }
    let metric = match name {
        "yardstick_mae" => ResidualMetric::Mae,
        "yardstick_mse" => ResidualMetric::Mse,
        "yardstick_rmse" => ResidualMetric::Rmse,
        "yardstick_mape" => ResidualMetric::Mape,
        "yardstick_msd" => ResidualMetric::Msd,
        "yardstick_huber_loss" => {
            let delta = options.number("delta", 1.0)?;
            if !delta.is_finite() || delta < 0.0 {
                return Err(MetricError::new("delta must be finite and nonnegative"));
            }
            ResidualMetric::Huber { delta }
        }
        "yardstick_mase" => ResidualMetric::Mase {
            lag: options.usize("m", 1)?,
            mae_train: match options.get("mae_train") {
                Value::Null => None,
                value => Some(value.number()?),
            },
        },
        "yardstick_rsq_trad" => ResidualMetric::R2,
        _ => {
            return Err(MetricError::new(format!(
                "unknown yardstick regression metric: {name}"
            )))
        }
    };
    let mut truth = Vec::with_capacity(t.len());
    let mut prediction = Vec::with_capacity(p.len());
    let mut retained = weights.map(|_| Vec::with_capacity(t.len()));
    for (i, (actual, estimate)) in t.iter().zip(p).enumerate() {
        let is_missing =
            |v: &Value| matches!(v, Value::Null) || matches!(v, Value::Float(x) if x.is_nan());
        let weight = weights.map(|w| &w[i]);
        if is_missing(actual) || is_missing(estimate) || weight.is_some_and(is_missing) {
            if !remove {
                return Ok(f64::NAN.into());
            }
            continue;
        }
        let number = |value: &Value| match value {
            Value::Float(value) => Ok(*value),
            _ => value.number(),
        };
        truth.push(number(actual)?);
        prediction.push(number(estimate)?);
        if let (Some(output), Some(weight)) = (&mut retained, weight) {
            output.push(weight.number()?);
        }
    }
    yardstick_residuals::evaluate(metric, &truth, &prediction, retained.as_deref()).map(Value::from)
}
