use crate::{Options, Value};
use rustscore_core::{shape, MetricError, Result};

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    _options: &Options<'_>,
) -> Result<Value> {
    if name != "procrustes_disparity" {
        return Err(MetricError::new(format!("unknown shape metric: {name}")));
    }
    let (dimensions, actual) = y_true.numeric_array()?;
    let (predicted_dimensions, predicted) = y_pred.numeric_array()?;
    if dimensions != predicted_dimensions {
        return Err(MetricError::new("point clouds must have the same shape"));
    }
    match dimensions.as_slice() {
        [_, coordinates] => {
            shape::procrustes_disparity(&actual, &predicted, *coordinates).map(Value::from)
        }
        [_, points, coordinates] => {
            let count = points * coordinates;
            actual
                .chunks_exact(count)
                .zip(predicted.chunks_exact(count))
                .map(|(a, b)| shape::procrustes_disparity(a, b, *coordinates))
                .collect::<Result<Vec<_>>>()
                .map(Value::from)
        }
        _ => Err(MetricError::new(
            "provide a matrix of points or a batch of point matrices",
        )),
    }
}
