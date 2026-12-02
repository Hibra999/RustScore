use super::report;
use crate::{Options, Value};
use rustscore_core::text::benchmark_tasks::{self, BleuSmoothing};
use rustscore_core::text::translation::Tokenization;
use rustscore_core::{MetricError, Result};

pub(super) fn indic(reference: &Value, prediction: &Value) -> Result<Value> {
    let result =
        benchmark_tasks::indic_precision_at_10(&reference.matrix()?, &prediction.matrix()?)?;
    Ok(report(&[("precision@10", result)]))
}

pub(super) fn speech(
    task: &str,
    reference: &Value,
    prediction: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let reference = reference
        .array()?
        .iter()
        .map(Value::text)
        .collect::<Result<Vec<_>>>()?;
    let prediction = prediction
        .array()?
        .iter()
        .map(Value::text)
        .collect::<Result<Vec<_>>>()?;
    if task != "covost2" {
        let (wer, cer) = benchmark_tasks::xtreme_s_asr(
            &reference,
            &prediction,
            options.boolean("concatenate_texts", false)?,
        )?;
        return Ok(report(&[("wer", wer), ("cer", cer)]));
    }
    let tokenization = match options.text("tokenize", "13a")? {
        "13a" | "" => Tokenization::ThirteenA,
        "none" => Tokenization::Whitespace,
        "char" => Tokenization::Character,
        _ => {
            return Err(MetricError::new(
                "CoVoST2 tokenize must be 13a, none, or char",
            ))
        }
    };
    let smoothing = match options.text("smooth_method", "exp")? {
        "exp" => BleuSmoothing::Exp,
        "none" => BleuSmoothing::None,
        "floor" => BleuSmoothing::Floor(options.number("smooth_value", 0.1)?),
        "add-k" => BleuSmoothing::AddK(options.number("smooth_value", 1.0)?),
        _ => {
            return Err(MetricError::new(
                "CoVoST2 smooth_method must be exp, none, floor, or add-k",
            ))
        }
    };
    options.boolean("force", false)?;
    let bleu = benchmark_tasks::covost2_bleu(
        &reference,
        &prediction,
        tokenization,
        options.boolean("lowercase", false)?,
        smoothing,
        options.boolean("use_effective_order", false)?,
    )?;
    Ok(report(&[("bleu", bleu)]))
}
