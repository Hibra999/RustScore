use crate::{Options, Value};
use rustscore_core::correlation::scipy::{correlation_test, Method};
use rustscore_core::{MetricError, Result};

fn float32_vector(value: &Value) -> Result<Vec<f64>> {
    value
        .array()?
        .iter()
        .map(|value| {
            let value = match value {
                Value::Float(value) => *value,
                Value::Bool(value) => f64::from(*value),
                value => value.number()?,
            };
            Ok(f64::from(value as f32))
        })
        .collect()
}

pub(super) fn evaluate(
    name: &str,
    actual: &Value,
    prediction: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let method = match name {
        "evaluate_pearsonr" => Method::Pearson,
        "evaluate_spearmanr" => Method::Spearman,
        _ => {
            return Err(MetricError::new(format!(
                "unknown Evaluate correlation: {name}"
            )))
        }
    };
    let score = correlation_test(
        &float32_vector(actual)?,
        &float32_vector(prediction)?,
        method,
    )?;
    Ok(if options.boolean("return_pvalue", false)? {
        vec![score.statistic, score.pvalue].into()
    } else {
        score.statistic.into()
    })
}
