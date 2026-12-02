use crate::{Options, Value};
use rustscore_core::vision::DataRange;
use rustscore_core::{image_psnr, MetricError, Result};

pub fn evaluate(y_true: &Value, y_pred: &Value, options: &Options<'_>) -> Result<Value> {
    let (shape, reference) = y_true.numeric_array()?;
    let (prediction_shape, prediction) = y_pred.numeric_array()?;
    if shape != prediction_shape {
        return Err(MetricError::new(
            "PSNR input tensors must have matching shapes",
        ));
    }
    let axis = |value: &Value| {
        let dim = value.integer()?;
        let ndim = shape.len() as i64;
        let index = if dim < 0 { dim + ndim } else { dim };
        if !(0..ndim).contains(&index) {
            return Err(MetricError::new("invalid tensor axis"));
        }
        Ok(index as usize)
    };
    let axes = match options.get("dim") {
        Value::Null => Vec::new(),
        Value::Array(dims) => dims.iter().map(axis).collect::<Result<Vec<_>>>()?,
        value => vec![axis(value)?],
    };
    let (scores, shape) = image_psnr::psnr_by_axes(
        &reference,
        &prediction,
        &shape,
        &axes,
        data_range(options.get("data_range"))?,
        options.number("base", 10.0)?,
    )?;
    match options.get("reduction") {
        Value::Text(text) if text == "sum" => Ok(scores.iter().sum::<f64>().into()),
        Value::Text(text) if text == "elementwise_mean" || text == "mean" => Ok(scores
            .iter()
            .map(|score| score / scores.len() as f64)
            .sum::<f64>()
            .into()),
        Value::Null => Ok(shaped_result(&scores, &shape)),
        Value::Text(text) if text == "none" => Ok(shaped_result(&scores, &shape)),
        _ => Err(MetricError::new(
            "reduction must be 'elementwise_mean', 'sum', or 'none'",
        )),
    }
}

pub(super) fn data_range(value: &Value) -> Result<DataRange> {
    if let Value::Array(values) = value {
        let [lo, hi] = values.as_slice() else {
            return Err(MetricError::new(
                "clipping data_range must contain two bounds",
            ));
        };
        Ok(DataRange::Clamp([lo.number()?, hi.number()?]))
    } else {
        Ok(DataRange::Fixed(value.number()?))
    }
}

pub(super) fn shaped_result(values: &[f64], dimensions: &[usize]) -> Value {
    match dimensions {
        [] => values[0].into(),
        [_] => values.to_vec().into(),
        [first, rest @ ..] => Value::Array(
            values
                .chunks_exact(values.len() / first)
                .map(|chunk| shaped_result(chunk, rest))
                .collect(),
        ),
    }
}
