use crate::{Options, Value};
use rustscore_core::text::{self, BleuOptions, ChrfOptions, ExactMatchOptions, SpeechMetric};
use rustscore_core::{MetricError, Result};

mod evaluate_13;
mod evaluate_16;
mod meteor;
mod sequence;
mod translation;

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    if matches!(name, "competition_math" | "wiki_split" | "evaluate_squad") {
        return evaluate_13::evaluate(name, y_true, y_pred, options);
    }
    if name == "meteor" {
        return meteor::evaluate(y_true, y_pred, options);
    }
    if name == "seqeval" {
        return sequence::evaluate(y_true, y_pred, options);
    }
    if evaluate_16::supports_name(name) {
        return evaluate_16::evaluate(name, y_true, y_pred, options);
    }
    if translation::supports_name(name) {
        return translation::evaluate(name, y_true, y_pred, options);
    }
    let prediction = documents(y_pred)?;
    if matches!(name, "bleu_score" | "chrf_score") {
        let truth = references(y_true)?;
        return if name == "bleu_score" {
            let weights = match options.get("weights") {
                Value::Null => None,
                value @ Value::Array(_) => Some(value.numbers()?),
                value => Some(vec![value.number()?]),
            };
            text::bleu_score(
                &truth,
                &prediction,
                BleuOptions {
                    n_gram: options.usize("n_gram", 4)?,
                    smooth: options.boolean("smooth", false)?,
                    weights: weights.as_deref(),
                },
            )
            .map(Value::from)
        } else {
            let result = text::chrf_score(
                &truth,
                &prediction,
                ChrfOptions {
                    n_char_order: options.usize("n_char_order", 6)?,
                    n_word_order: options.usize("n_word_order", 2)?,
                    beta: options.number("beta", 2.0)?,
                    lowercase: options.boolean("lowercase", false)?,
                    whitespace: options.boolean("whitespace", false)?,
                },
            )?;
            if options.boolean("return_sentence_level_score", false)?
                && !result.sentences.is_empty()
            {
                Ok(Value::Array(vec![
                    result.corpus.into(),
                    result.sentences.into(),
                ]))
            } else {
                Ok(result.corpus.into())
            }
        };
    }
    let truth = documents(y_true)?;
    match name {
        "edit_distance" => {
            let scores =
                text::edit_distance(&truth, &prediction, options.usize("substitution_cost", 1)?)?;
            let reduction = options.text("reduction", "mean")?;
            if scores.is_empty() {
                return Ok(0_i64.into());
            }
            match reduction {
                "mean" | "elementwise_mean" => Ok((scores.iter().map(|&x| x as f64).sum::<f64>()
                    / scores.len() as f64)
                    .into()),
                "sum" => Ok(scores.into_iter().sum::<usize>().into()),
                "none" => Ok(scores.into()),
                _ => Err(MetricError::new("reduction must be mean, sum, or none")),
            }
        }
        "exact_match" => {
            match options.get("regexes_to_ignore") {
                Value::Null => {}
                Value::Array(values) if values.is_empty() => {}
                _ => {
                    return Err(MetricError::new(
                        "exact_match does not support Python regex filters",
                    ))
                }
            }
            text::exact_match(
                &truth,
                &prediction,
                ExactMatchOptions {
                    ignore_case: options.boolean("ignore_case", false)?,
                    ignore_punctuation: options.boolean("ignore_punctuation", false)?,
                    ignore_numbers: options.boolean("ignore_numbers", false)?,
                },
            )
            .map(Value::from)
        }
        name => {
            let metric = match name {
                "word_error_rate" => SpeechMetric::WordErrorRate,
                "char_error_rate" => SpeechMetric::CharErrorRate,
                "match_error_rate" => SpeechMetric::MatchErrorRate,
                "word_information_preserved" => SpeechMetric::WordInformationPreserved,
                "word_information_lost" => SpeechMetric::WordInformationLost,
                _ => return Err(MetricError::new(format!("unknown text metric: {name}"))),
            };
            text::speech_score(&truth, &prediction, metric).map(Value::from)
        }
    }
}

fn documents(value: &Value) -> Result<Vec<&str>> {
    match value {
        Value::Text(text) => Ok(vec![text.as_str()]),
        _ => value.array()?.iter().map(Value::text).collect(),
    }
}

fn references(value: &Value) -> Result<Vec<Vec<&str>>> {
    match value {
        Value::Text(text) => Ok(vec![vec![text.as_str()]]),
        _ => value.array()?.iter().map(documents).collect(),
    }
}
