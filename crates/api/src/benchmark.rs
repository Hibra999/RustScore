use crate::{Options, Value};
use rustscore_core::classification::{self, Average, Score};
use rustscore_core::{correlation, text_overlap, MetricError, Result};
use std::collections::BTreeMap;

mod task_extensions;

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let task = options.get("task").text()?;
    match (name, task) {
        ("indic_glue_score", "cvit-mkb-clsr") => return task_extensions::indic(y_true, y_pred),
        ("xtreme_s_score", "fleurs-asr" | "mls" | "voxpopuli" | "babel" | "covost2") => {
            return task_extensions::speech(task, y_true, y_pred, options);
        }
        ("glue_score", "stsb") => {
            let truth = y_true.numbers()?;
            let predictions = y_pred.numbers()?;
            return Ok(report(&[
                ("pearson", correlation::pearson(&truth, &predictions)?),
                ("spearmanr", correlation::spearman(&truth, &predictions)?),
            ]));
        }
        ("super_glue_score", "multirc") => {
            return multirc(y_true, y_pred, options.get("question_ids"))
        }
        ("super_glue_score", "record") => {
            let truth = y_true
                .array()?
                .iter()
                .map(|row| {
                    row.array()?
                        .iter()
                        .map(Value::text)
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?;
            let predictions = y_pred
                .array()?
                .iter()
                .map(|value| match value {
                    Value::Null => Ok(None),
                    value => value.text().map(Some),
                })
                .collect::<Result<Vec<_>>>()?;
            let scores = text_overlap::squad(&truth, &predictions)?;
            return Ok(report(&[("exact_match", scores.exact), ("f1", scores.f1)]));
        }
        (
            "glue_score",
            "cola" | "mrpc" | "qqp" | "hans" | "mnli" | "mnli_matched" | "mnli_mismatched" | "qnli"
            | "rte" | "sst2" | "wnli",
        )
        | (
            "super_glue_score",
            "axb" | "axg" | "boolq" | "cb" | "copa" | "rte" | "wic" | "wsc" | "wsc.fixed",
        )
        | (
            "indic_glue_score",
            "actsa-sc" | "bbca" | "copa" | "csqa" | "iitp-mr" | "iitp-pr" | "inltkh" | "md" | "sna"
            | "wiki-ner" | "wnli" | "wstp",
        )
        | ("xtreme_s_score", "fleurs-lang_id" | "minds14") => {}
        _ => {
            return Err(MetricError::new(format!(
                "unsupported task {task} for {name}"
            )))
        }
    }

    let truth = integer_labels(y_true)?;
    let predicted = integer_labels(y_pred)?;
    let scores = classification::Classification::new(&truth, &predicted, None)?;
    Ok(match task {
        "cola" | "axb" => report(&[(
            "matthews_correlation",
            scores.matthews_correlation_coefficient(),
        )]),
        "mrpc" | "qqp" | "wiki-ner" => report(&[
            ("accuracy", scores.accuracy_score()),
            ("f1", scalar_f1(&scores, Average::Binary(1))?),
        ]),
        "cb" => report(&[
            ("accuracy", scores.accuracy_score()),
            ("f1", scalar_f1(&scores, Average::Macro)?),
        ]),
        "minds14" => report(&[
            ("f1", scalar_f1(&scores, Average::Macro)?),
            ("accuracy", scores.accuracy_score()),
        ]),
        _ => report(&[("accuracy", scores.accuracy_score())]),
    })
}

fn integer_labels(values: &Value) -> Result<Vec<i64>> {
    values.array()?.iter().map(Value::integer).collect()
}

fn scalar_f1(score: &classification::Classification, average: Average) -> Result<f64> {
    let Score::Scalar(value) = score.f1_score(average, 0.0)? else {
        return Err(MetricError::new(
            "benchmark averaging must return a scalar F1",
        ));
    };
    Ok(value)
}

fn report(values: &[(&str, f64)]) -> Value {
    Value::Array(vec![
        Value::Array(
            values
                .iter()
                .map(|&(key, _)| Value::Text(key.to_owned()))
                .collect(),
        ),
        values
            .iter()
            .map(|&(_, value)| value)
            .collect::<Vec<_>>()
            .into(),
    ])
}

fn multirc(y_true: &Value, y_pred: &Value, question_ids: &Value) -> Result<Value> {
    let truth = integer_labels(y_true)?;
    let predicted = integer_labels(y_pred)?;
    let question_ids = question_ids.array()?;
    if truth.len() != question_ids.len()
        || truth.is_empty()
        || truth.len() != predicted.len()
        || truth
            .iter()
            .chain(&predicted)
            .any(|label| !matches!(label, 0 | 1))
    {
        return Err(MetricError::new(
            "MultiRC requires one question ID and paired binary labels per answer",
        ));
    }
    let mut groups = BTreeMap::<Vec<i64>, (Vec<i64>, Vec<i64>)>::new();
    for ((&actual, &prediction), question) in truth.iter().zip(&predicted).zip(question_ids) {
        let id = match question {
            Value::Array(_) => {
                let key = integer_labels(question)?;
                if key.len() != 2 {
                    return Err(MetricError::new(
                        "question pairs must be paragraph ID and question ID",
                    ));
                }
                key
            }
            value => vec![value.integer()?],
        };
        let rows = groups.entry(id).or_default();
        rows.0.push(actual);
        rows.1.push(prediction);
    }
    let mut exact = 0usize;
    let mut macro_f1 = 0.0;
    for (actual, prediction) in groups.values() {
        exact += usize::from(actual == prediction);
        let scores = classification::Classification::new(actual, prediction, None)?;
        macro_f1 += scalar_f1(&scores, Average::Macro)?;
    }
    let overall = classification::Classification::new(&truth, &predicted, None)?;
    Ok(report(&[
        ("exact_match", exact as f64 / groups.len() as f64),
        ("f1_m", macro_f1 / groups.len() as f64),
        ("f1_a", scalar_f1(&overall, Average::Binary(1))?),
    ]))
}
