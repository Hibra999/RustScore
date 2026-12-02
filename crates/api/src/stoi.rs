use crate::{Options, Value};
use rustscore_core::stoi;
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
    evaluate_mode(y_true, y_pred, options, false)
}

pub fn evaluate_extended(y_true: &Value, y_pred: &Value, options: &Options<'_>) -> Result<Value> {
    evaluate_mode(y_true, y_pred, options, true)
}

fn evaluate_mode(
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
    extended: bool,
) -> Result<Value> {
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
    let fs = options.usize("fs", 0)?;
    if fs == 0 {
        return Err(MetricError::new("STOI requires a positive sample rate fs"));
    }
    let scores = target
        .chunks_exact(width)
        .zip(predictions.chunks_exact(width))
        .map(|(actual, estimated)| {
            if extended {
                stoi::extended_short_time_objective_intelligibility(actual, estimated, fs)
            } else {
                stoi::short_time_objective_intelligibility(actual, estimated, fs)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    match options.text("reduction", "none")? {
        "none" => Ok(shaped_values(batch, &mut scores.into_iter())),
        "mean" => Ok((scores.iter().sum::<f64>() / scores.len() as f64).into()),
        _ => Err(MetricError::new("audio reduction must be 'none' or 'mean'")),
    }
}
