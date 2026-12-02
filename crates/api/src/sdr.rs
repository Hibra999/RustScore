use crate::{Options, Value};
use rustscore_core::sdr;
use rustscore_core::{MetricError, Result};

fn shaped_values(shape: &[usize], values: &mut impl Iterator<Item = f64>) -> Value {
    match shape.split_first() {
        Some((&length, rest)) => {
            Value::Array((0..length).map(|_| shaped_values(rest, values)).collect())
        }
        None => values
            .next()
            .expect("score count matches the batch dimensions")
            .into(),
    }
}

pub fn evaluate(y_true: &Value, y_pred: &Value, options: &Options<'_>) -> Result<Value> {
    let (dimensions, target) = y_true.numeric_array()?;
    let (prediction_dimensions, predictions) = y_pred.numeric_array()?;
    if dimensions != prediction_dimensions || dimensions.is_empty() {
        return Err(MetricError::new(
            "reference and estimated audio arrays must have equal shapes and a time axis",
        ));
    }
    let (&width, batch) = dimensions
        .split_last()
        .expect("valid shape has a time axis");
    let filter_length = options.usize("filter_length", 512)?;
    let zero_mean = options.boolean("zero_mean", false)?;
    let load_diag = match options.get("load_diag") {
        Value::Null => None,
        value => Some(value.number()?),
    };
    let scores = target
        .chunks_exact(width)
        .zip(predictions.chunks_exact(width))
        .map(|(actual, estimate)| {
            sdr::signal_distortion_ratio(actual, estimate, filter_length, zero_mean, load_diag)
        })
        .collect::<Result<Vec<_>>>()?;
    match options.text("reduction", "none")? {
        "none" => Ok(shaped_values(batch, &mut scores.into_iter())),
        "mean" => Ok((scores.iter().sum::<f64>() / scores.len() as f64).into()),
        _ => Err(MetricError::new("audio reduction must be 'none' or 'mean'")),
    }
}
