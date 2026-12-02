use crate::{Options, Value};
use rustscore_core::text::sequence::{self, Scheme};
use rustscore_core::{MetricError, Result};

fn tags(value: &Value) -> Result<Vec<Vec<&str>>> {
    value
        .array()?
        .iter()
        .map(|row| row.array()?.iter().map(Value::text).collect())
        .collect()
}

pub(super) fn evaluate(truth: &Value, prediction: &Value, options: &Options<'_>) -> Result<Value> {
    let scheme = match options.get("scheme") {
        Value::Null => None,
        name => Some(match name.text()? {
            "IOB1" => Scheme::Iob1,
            "IOB2" => Scheme::Iob2,
            "IOE1" => Scheme::Ioe1,
            "IOE2" => Scheme::Ioe2,
            "IOBES" => Scheme::Iobes,
            "BILOU" => Scheme::Bilou,
            _ => {
                return Err(MetricError::new(
                    "scheme must be IOB1, IOB2, IOE1, IOE2, IOBES, or BILOU",
                ))
            }
        }),
    };
    let zero_division = match options.get("zero_division") {
        Value::Null => 0.0,
        Value::Text(value) if value == "warn" => 0.0,
        value => value.number()?,
    };
    let report = sequence::seqeval(
        &tags(truth)?,
        &tags(prediction)?,
        sequence::Options {
            suffix: options.boolean("suffix", false)?,
            strict: options.text("mode", "default")? == "strict",
            scheme,
            zero_division,
        },
    )?;
    let mut names = Vec::with_capacity(report.by_entity.len() + 4);
    let mut values = Vec::with_capacity(report.by_entity.len() + 4);
    for (label, score) in report.by_entity {
        if matches!(
            label,
            "micro avg"
                | "macro avg"
                | "weighted avg"
                | "overall_precision"
                | "overall_recall"
                | "overall_f1"
                | "overall_accuracy"
        ) {
            continue;
        }
        names.push(Value::Text(label.to_owned()));
        values.push(
            vec![
                Value::from(score.precision),
                score.recall.into(),
                score.f1.into(),
                score.support.into(),
            ]
            .into(),
        );
    }
    let overall = [
        ("overall_precision", report.overall.precision),
        ("overall_recall", report.overall.recall),
        ("overall_f1", report.overall.f1),
        ("overall_accuracy", report.accuracy),
    ];
    for (name, value) in overall {
        names.push(Value::Text(name.to_owned()));
        values.push(value.into());
    }
    Ok(Value::Array(vec![
        Value::Array(names),
        Value::Array(values),
    ]))
}
