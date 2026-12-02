use super::{documents, references};
use crate::{Options, Value};
use rustscore_core::text::translation::{self, Tokenization};
use rustscore_core::text::BleuOptions;
use rustscore_core::{MetricError, Result};

pub(super) fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "google_bleu" | "sacre_bleu_score" | "sari" | "nist_mt"
    )
}

fn tokenization(options: &Options<'_>) -> Result<Tokenization> {
    match options.text("tokenize", "13a")? {
        "13a" => Ok(Tokenization::ThirteenA),
        "none" => Ok(Tokenization::Whitespace),
        "char" => Ok(Tokenization::Character),
        _ => Err(MetricError::new("tokenize must be 13a, none, or char")),
    }
}

pub(super) fn evaluate(
    name: &str,
    truth: &Value,
    prediction: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let references = references(truth)?;
    let predictions = documents(prediction)?;
    let score = match name {
        "google_bleu" => translation::google_bleu(
            &references,
            &predictions,
            options.usize("min_len", 1)?,
            options.usize("max_len", 4)?,
            tokenization(options)?,
        )?,
        "sari" => translation::sari(
            &documents(options.get("sources"))?,
            &references,
            &predictions,
        )?,
        "nist_mt" => translation::nist_mt(
            &references,
            &predictions,
            options.usize("n", 5)?,
            options.boolean("lowercase", false)?,
            options.boolean("western_lang", true)?,
        )?,
        "sacre_bleu_score" => {
            let weights = match options.get("weights") {
                Value::Null => None,
                value @ Value::Array(_) => Some(value.numbers()?),
                value => Some(vec![value.number()?]),
            };
            translation::sacre_bleu_score(
                &references,
                &predictions,
                tokenization(options)?,
                options.boolean("lowercase", false)?,
                BleuOptions {
                    n_gram: options.usize("n_gram", 4)?,
                    smooth: options.boolean("smooth", false)?,
                    weights: weights.as_deref(),
                },
            )?
        }
        _ => {
            return Err(MetricError::new(format!(
                "unknown translation metric: {name}"
            )))
        }
    };
    Ok(score.into())
}
