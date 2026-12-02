use crate::{Options, Value};
use rustscore_core::{text::evaluate_16 as core, MetricError, Result};

pub(super) fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "evaluate_wer" | "evaluate_cer" | "evaluate_chrf" | "evaluate_exact_agreement"
    )
}

fn integers(value: &Value) -> Result<Vec<i64>> {
    match value {
        Value::Array(values) => values.iter().map(Value::integer).collect(),
        value => Ok(vec![value.integer()?]),
    }
}

pub(super) fn evaluate(
    name: &str,
    truth: &Value,
    prediction: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    if name == "evaluate_exact_agreement" {
        return core::exact_agreement(&integers(truth)?, &integers(prediction)?).map(Value::from);
    }
    let prediction = super::documents(prediction)?;
    if name == "evaluate_chrf" {
        return core::chrf_score(
            &super::references(truth)?,
            &prediction,
            core::ChrfOptions {
                char_order: options.usize("char_order", 6)?,
                word_order: options.usize("word_order", 0)?,
                beta: options.number("beta", 2.0)?,
                lowercase: options.boolean("lowercase", false)?,
                whitespace: options.boolean("whitespace", false)?,
                eps_smoothing: options.boolean("eps_smoothing", false)?,
            },
        )
        .map(Value::from);
    }
    let unit = match name {
        "evaluate_wer" => core::SpeechUnit::Word,
        "evaluate_cer" => core::SpeechUnit::Character,
        _ => return Err(MetricError::new("unknown Evaluate text metric")),
    };
    core::speech_error_rate(
        &super::documents(truth)?,
        &prediction,
        unit,
        options.boolean("concatenate_texts", false)?,
    )
    .map(Value::from)
}
