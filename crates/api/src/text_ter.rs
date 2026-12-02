use crate::{Options, Value};
use rustscore_core::text_ter::{translation_edit_rate, TerOptions};
use rustscore_core::Result;

fn documents(value: &Value) -> Result<Vec<&str>> {
    match value {
        Value::Text(text) => Ok(vec![text.as_str()]),
        _ => value.array()?.iter().map(Value::text).collect(),
    }
}

pub fn evaluate(y_true: &Value, y_pred: &Value, options: &Options<'_>) -> Result<Value> {
    let predictions = documents(y_pred)?;
    let references = match y_true {
        Value::Text(text) => vec![vec![text.as_str()]],
        Value::Array(values)
            if predictions.len() == 1
                && values.iter().all(|value| matches!(value, Value::Text(_))) =>
        {
            vec![documents(y_true)?]
        }
        _ => y_true
            .array()?
            .iter()
            .map(documents)
            .collect::<Result<_>>()?,
    };
    let (corpus, sentences) = translation_edit_rate(
        &references,
        &predictions,
        TerOptions {
            lowercase: options.boolean("lowercase", true)?,
            no_punctuation: options.boolean("no_punctuation", false)?,
        },
    )?;
    if options.boolean("return_sentence_level_score", false)? && !sentences.is_empty() {
        Ok(Value::Array(vec![corpus.into(), sentences.into()]))
    } else {
        Ok(corpus.into())
    }
}
