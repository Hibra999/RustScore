use super::{documents, references};
use crate::{Options, Value};
use rustscore_core::text::evaluate_13;
use rustscore_core::{MetricError, Result};
use std::collections::HashMap;

fn optional_documents(value: &Value) -> Result<Vec<Option<&str>>> {
    match value {
        Value::Text(text) => Ok(vec![Some(text)]),
        Value::Null => Ok(vec![None]),
        value => value
            .array()?
            .iter()
            .map(|value| match value {
                Value::Null => Ok(None),
                value => value.text().map(Some),
            })
            .collect(),
    }
}

fn named_report(entries: &[(&str, f64)]) -> Value {
    Value::Array(vec![
        Value::Array(
            entries
                .iter()
                .map(|&(key, _)| Value::Text(key.to_owned()))
                .collect(),
        ),
        entries
            .iter()
            .map(|&(_, value)| value)
            .collect::<Vec<_>>()
            .into(),
    ])
}

pub(super) fn evaluate(
    name: &str,
    truth: &Value,
    prediction: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    if name == "competition_math" {
        return evaluate_13::competition_math(
            &optional_documents(truth)?,
            &optional_documents(prediction)?,
        )
        .map(Value::from);
    }
    let truth = references(truth)?;
    if name == "wiki_split" {
        let scores = evaluate_13::wiki_split(
            &documents(options.get("sources"))?,
            &truth,
            &documents(prediction)?,
        )?;
        return Ok(named_report(&[
            ("sari", scores.sari),
            ("sacrebleu", scores.sacrebleu),
            ("exact", scores.exact),
        ]));
    }
    if name == "evaluate_squad" {
        let prediction = optional_documents(prediction)?;
        let prediction = match (options.get("reference_ids"), options.get("prediction_ids")) {
            (Value::Null, Value::Null) => prediction,
            (Value::Null, _) | (_, Value::Null) => {
                return Err(MetricError::new(
                    "pass both reference_ids and prediction_ids for ID alignment",
                ))
            }
            (left, right) => {
                let references = documents(left)?;
                let predictions = documents(right)?;
                if references.len() != truth.len() || predictions.len() != prediction.len() {
                    return Err(MetricError::new(
                        "ID counts must match their reference and prediction rows",
                    ));
                }
                let by_id: HashMap<_, _> = predictions.into_iter().zip(prediction).collect();
                references
                    .into_iter()
                    .map(|id| by_id.get(id).copied().flatten())
                    .collect()
            }
        };
        let score = evaluate_13::squad_v1(&truth, &prediction)?;
        return Ok(named_report(&[
            ("exact_match", score.exact),
            ("f1", score.f1),
        ]));
    }
    Err(MetricError::new(format!("unknown text benchmark: {name}")))
}
