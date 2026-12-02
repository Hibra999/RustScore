use super::{columns, labels, pairs};
use crate::{LabelEncoding, Options, Value};
use rustscore_core::{
    classification_evaluation::{self, sklearn_accuracy},
    MetricError, Result,
};
use std::collections::BTreeSet;

pub(super) fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "sklearn_accuracy_score" | "sklearn_zero_one_loss" | "sklearn_top_k_accuracy_score"
    )
}

fn dense_number(value: &Value) -> Result<f64> {
    match value {
        Value::Bool(flag) => Ok(f64::from(u8::from(*flag))),
        other => other.number(),
    }
}

fn weights(options: &Options<'_>, allow_nonfinite: bool) -> Result<Option<Vec<f64>>> {
    match options.get("sample_weight") {
        Value::Null => Ok(None),
        value => value
            .array()?
            .iter()
            .map(|weight| match weight {
                Value::Float(number) if allow_nonfinite => Ok(*number),
                _ => dense_number(weight),
            })
            .collect::<Result<Vec<_>>>()
            .map(Some),
    }
}

fn top_k(
    y_true: &Value,
    y_score: &Value,
    options: &Options<'_>,
    normalize: bool,
    weights: Option<&[f64]>,
) -> Result<f64> {
    let truth = columns(y_true)?;
    let selected = labels(options)?;
    let encoding = LabelEncoding::new(&[&truth, selected.unwrap_or_default()])?;
    let truth = truth
        .iter()
        .map(|value| encoding.encode(value))
        .collect::<Result<Vec<_>>>()?;
    let classes: Vec<_> = match selected {
        None => truth
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect(),
        Some(values) => values
            .iter()
            .map(|value| encoding.encode(value))
            .collect::<Result<_>>()?,
    };
    let k = options.usize("k", 2)?;
    if classes.len() == 2 {
        let scores = columns(y_score)?
            .iter()
            .map(dense_number)
            .collect::<Result<Vec<_>>>()?;
        return sklearn_accuracy::top_k_binary(&truth, &scores, &classes, k, normalize, weights);
    }
    if classes.len() < 2 {
        return Err(MetricError::new("top-k requires at least two class labels"));
    }
    let scores = y_score
        .array()?
        .iter()
        .map(|row| row.array()?.iter().map(dense_number).collect())
        .collect::<Result<Vec<Vec<_>>>>()?;
    sklearn_accuracy::top_k_multiclass(&truth, &scores, &classes, k, normalize, weights)
}

pub(super) fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let normalize = options.boolean("normalize", true)?;
    let top_k_metric = name == "sklearn_top_k_accuracy_score";
    let boolean_count = !normalize
        && matches!(options.get("sample_weight"), Value::Array(values)
        if !values.is_empty() && values.iter().all(|value| matches!(value, Value::Bool(_))));
    let weights = weights(options, top_k_metric)?;
    let weights = weights.as_deref();
    // NumPy's dot product of two Boolean vectors returns whether any weighted hit is true.
    let count = |value: f64| if boolean_count { value.min(1.0) } else { value };
    if top_k_metric {
        return top_k(y_true, y_pred, options, normalize, weights)
            .map(count)
            .map(Value::from);
    }
    let (targets, _) = pairs(y_true, y_pred, None)?;
    let data = targets.as_targets();
    match name {
        "sklearn_accuracy_score" => {
            sklearn_accuracy::accuracy_score(data, normalize, weights).map(count)
        }
        "sklearn_zero_one_loss" if boolean_count => {
            let active = weights.unwrap_or_default().iter().sum::<f64>();
            sklearn_accuracy::accuracy_score(data, false, weights)
                .map(|correct| active - count(correct))
        }
        "sklearn_zero_one_loss" => {
            classification_evaluation::zero_one_loss(data, normalize, weights)
        }
        _ => Err(MetricError::new(format!(
            "unknown scikit-learn accuracy metric: {name}"
        ))),
    }
    .map(Value::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unnormalized_boolean_weights_follow_numpy_dot() {
        let y_true = vec![0_i64, 1, 0].into();
        let y_pred = vec![0_i64, 1, 1].into();
        let options = [
            ("normalize".to_owned(), Value::Bool(false)),
            (
                "sample_weight".to_owned(),
                Value::Array(vec![Value::Bool(true); 3]),
            ),
        ];
        let options = Options(&options);
        assert_eq!(
            evaluate("sklearn_accuracy_score", &y_true, &y_pred, &options).unwrap(),
            Value::Float(1.0),
        );
        assert_eq!(
            evaluate("sklearn_zero_one_loss", &y_true, &y_pred, &options).unwrap(),
            Value::Float(2.0),
        );
    }
}
