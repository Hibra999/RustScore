use crate::{LabelEncoding, Options, Value};
use rustscore_core::classification_likelihood::class_likelihood_ratios;
use rustscore_core::{MetricError, Result};
use std::collections::BTreeSet;

fn labels(value: &Value) -> Result<Vec<Value>> {
    let values = value.array()?;
    if !matches!(values.first(), Some(Value::Array(_))) {
        return Ok(values.to_vec());
    }
    values
        .iter()
        .map(|value| {
            let [label] = value.array()? else {
                return Err(MetricError::new(
                    "class likelihood ratios require one label per row",
                ));
            };
            Ok(label.clone())
        })
        .collect()
}

fn replacement(value: &Value) -> Result<[f64; 2]> {
    match value {
        Value::Null => Ok([f64::NAN; 2]),
        Value::Float(x) if x.is_nan() => Ok([f64::NAN; 2]),
        Value::Array(values) if values.len() == 2 => {
            let read = |value: &Value| match value {
                Value::Null => Ok(f64::NAN),
                Value::Float(x) => Ok(*x),
                value => value.number(),
            };
            Ok([read(&values[0])?, read(&values[1])?])
        }
        value if value.number().ok() == Some(1.0) => Ok([1.0; 2]),
        _ => Err(MetricError::new(
            "replace_undefined_by must be NaN, 1, or a pair [LR+, LR-]",
        )),
    }
}

pub fn evaluate(y_true: &Value, y_pred: &Value, options: &Options<'_>) -> Result<Value> {
    let truth = labels(y_true)?;
    let prediction = labels(y_pred)?;
    let supplied_labels = options.get("labels");
    let supplied = if matches!(supplied_labels, Value::Null) {
        &[][..]
    } else {
        supplied_labels.array()?
    };
    let encoding = LabelEncoding::new(&[&truth, &prediction, supplied])?;
    let truth: Vec<_> = truth
        .iter()
        .map(|label| encoding.encode(label))
        .collect::<Result<_>>()?;
    let prediction: Vec<_> = prediction
        .iter()
        .map(|label| encoding.encode(label))
        .collect::<Result<_>>()?;
    let label_order = if matches!(supplied_labels, Value::Null) {
        truth
            .iter()
            .chain(&prediction)
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    } else {
        encoding.vector(supplied_labels)?
    };
    let [negative, positive] = label_order.as_slice() else {
        return Err(MetricError::new(
            "supply exactly two labels [negative, positive]",
        ));
    };
    let weights = match options.get("sample_weight") {
        Value::Null => None,
        value @ Value::Array(_) => Some(value.numbers()?),
        value => Some(vec![value.number()?]),
    };
    let result = class_likelihood_ratios(
        &truth,
        &prediction,
        [*negative, *positive],
        weights.as_deref(),
        replacement(options.get("replace_undefined_by"))?,
    )?;
    Ok(result.to_vec().into())
}
