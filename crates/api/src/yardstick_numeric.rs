use crate::{Options, Value};
use rustscore_core::yardstick_numeric::{self, NumericMetric};
use rustscore_core::{MetricError, Result};

pub fn supports_name(name: &str) -> bool {
    matches!(
        name.strip_suffix("_vec").unwrap_or(name),
        "mpe" | "huber_loss_pseudo" | "poisson_log_loss" | "ccc" | "iic" | "rsq" | "gini_coef"
    )
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let metric = match name.strip_suffix("_vec").unwrap_or(name) {
        "mpe" => NumericMetric::Mpe,
        "huber_loss_pseudo" => NumericMetric::PseudoHuber {
            delta: options.number("delta", 1.0)?,
        },
        "poisson_log_loss" => NumericMetric::PoissonLogLoss,
        "ccc" => NumericMetric::Ccc {
            bias: options.boolean("bias", false)?,
        },
        "iic" => NumericMetric::Iic,
        "rsq" => NumericMetric::Rsq,
        "gini_coef" => NumericMetric::Gini,
        _ => {
            return Err(MetricError::new(format!(
                "unknown yardstick numeric metric: {name}"
            )));
        }
    };
    let truth = y_true.array()?;
    let prediction = y_pred.array()?;
    let weights = match options.get("sample_weights") {
        Value::Null => None,
        value => Some(value.array()?),
    };
    if truth.is_empty()
        || truth.len() != prediction.len()
        || weights.is_some_and(|w| w.len() != truth.len())
    {
        return Err(MetricError::new(
            "truth, predictions, and any weights must have the same nonzero length",
        ));
    }
    let missing = |value: &Value| {
        matches!(value, Value::Null) || matches!(value, Value::Float(value) if value.is_nan())
    };
    let remove = options.boolean("na_rm", true)?;
    let mut actual = Vec::with_capacity(truth.len());
    let mut predicted = Vec::with_capacity(truth.len());
    let mut keep_weights = weights.map(|_| Vec::with_capacity(truth.len()));
    for (i, (a, b)) in truth.iter().zip(prediction).enumerate() {
        let weight = weights.map(|w| &w[i]);
        if missing(a) || missing(b) || weight.is_some_and(missing) {
            if !remove {
                return Ok(f64::NAN.into());
            }
            continue;
        }
        actual.push(a.number()?);
        predicted.push(b.number()?);
        if let (Some(output), Some(weight)) = (&mut keep_weights, weight) {
            output.push(weight.number()?);
        }
    }
    if actual.is_empty() {
        return Ok(f64::NAN.into());
    }
    yardstick_numeric::evaluate(metric, &actual, &predicted, keep_weights.as_deref())
        .map(Value::from)
}
