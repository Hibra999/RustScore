use std::collections::BTreeSet;

use crate::{classification_evaluation::columns, LabelEncoding, Options, Value};
use rustscore_core::{
    evaluate_classification_15::{self as core, ConfusionMatrix, ConfusionWeights, Normalization},
    probability::{RankingAverage, RankingScore},
    MetricError, Result,
};

pub fn supports_name(name: &str) -> bool {
    matches!(name, "evaluate_confusion_matrix" | "evaluate_roc_auc")
}

fn encode(encoding: &LabelEncoding, labels: &[Value]) -> Result<Vec<i64>> {
    labels.iter().map(|label| encoding.encode(label)).collect()
}

fn optional_columns(value: &Value) -> Result<Option<Vec<Value>>> {
    match value {
        Value::Null => Ok(None),
        _ => columns(value).map(Some),
    }
}

fn confusion_matrix(truth: &Value, predictions: &Value, options: &Options<'_>) -> Result<Value> {
    let truth = columns(truth)?;
    let predictions = columns(predictions)?;
    let labels = optional_columns(options.get("labels"))?;
    let encoding =
        LabelEncoding::new(&[&truth, &predictions, labels.as_deref().unwrap_or_default()])?;
    let truth = encode(&encoding, &truth)?;
    let predictions = encode(&encoding, &predictions)?;
    let labels = labels
        .as_deref()
        .map(|labels| encode(&encoding, labels))
        .transpose()?;
    let normalization = match options.get("normalize") {
        Value::Null => Normalization::None,
        value => match value.text()? {
            "true" => Normalization::True,
            "pred" => Normalization::Pred,
            "all" => Normalization::All,
            _ => {
                return Err(MetricError::new(
                    "normalize must be null, true, pred, or all",
                ))
            }
        },
    };

    let raw_weights = options.get("sample_weight");
    let integer;
    let floating;
    let weights = if matches!(raw_weights, Value::Null) {
        ConfusionWeights::Unit
    } else if raw_weights
        .array()?
        .iter()
        .all(|value| matches!(value, Value::Integer(_) | Value::Bool(_)))
    {
        integer = raw_weights
            .array()?
            .iter()
            .map(Value::integer)
            .collect::<Result<Vec<_>>>()?;
        ConfusionWeights::Counts(&integer)
    } else {
        floating = raw_weights
            .array()?
            .iter()
            .map(weight)
            .collect::<Result<Vec<_>>>()?;
        ConfusionWeights::Floating(&floating)
    };

    let matrix = core::confusion_matrix(
        &truth,
        &predictions,
        labels.as_deref(),
        weights,
        normalization,
    )?;
    Ok(match matrix {
        ConfusionMatrix::Counts(matrix) => matrix.into(),
        ConfusionMatrix::Floating(matrix) => matrix.into(),
    })
}

fn score(value: &Value) -> Result<f64> {
    Ok(f64::from(weight(value)? as f32))
}

fn weight(value: &Value) -> Result<f64> {
    match value {
        Value::Bool(value) => Ok(f64::from(i32::from(*value))),
        value => value.number(),
    }
}

fn score_matrix(values: &[Value]) -> Result<Vec<Vec<f64>>> {
    values
        .iter()
        .map(|value| value.array()?.iter().map(score).collect())
        .collect()
}

fn width(value: &Value) -> Result<usize> {
    match value.array()?.first() {
        Some(Value::Array(row)) => Ok(row.len()),
        _ => Ok(1),
    }
}

fn auc_output(score: RankingScore) -> Value {
    match score {
        RankingScore::Scalar(value) => value.into(),
        RankingScore::PerLabel(values) => values.into(),
    }
}

fn roc_auc(truth: &Value, predictions: &Value, options: &Options<'_>) -> Result<Value> {
    let average = match options
        .0
        .iter()
        .find(|(key, _)| key == "average")
        .map(|(_, value)| value)
    {
        None => RankingAverage::Macro,
        Some(Value::Null) => RankingAverage::PerLabel,
        Some(value) => match value.text()? {
            "micro" => RankingAverage::Micro,
            "macro" => RankingAverage::Macro,
            "weighted" => RankingAverage::Weighted,
            "samples" => RankingAverage::Samples,
            _ => {
                return Err(MetricError::new(
                    "average must be null, micro, macro, weighted, or samples",
                ))
            }
        },
    };
    let multi_class = options.text("multi_class", "raise")?;
    if !matches!(multi_class, "raise" | "ovr" | "ovo") {
        return Err(MetricError::new("multi_class must be raise, ovr, or ovo"));
    }
    let max_fpr = options.number("max_fpr", 1.0)?;
    let weights = optional_columns(options.get("sample_weight"))?
        .map(|weights| weights.iter().map(weight).collect::<Result<Vec<_>>>())
        .transpose()?;
    let weights = weights.as_deref();

    if width(truth)? > 1 {
        let indicators = truth
            .array()?
            .iter()
            .map(|row| {
                row.array()?
                    .iter()
                    .map(Value::integer)
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let scores = score_matrix(predictions.array()?)?;
        return core::multilabel_roc_auc(&indicators, &scores, weights, max_fpr, average)
            .map(auc_output);
    }
    let truth = columns(truth)?;
    let truth_encoding = LabelEncoding::new(&[&truth])?;
    let encoded_truth = encode(&truth_encoding, &truth)?;
    let binary = encoded_truth.iter().copied().collect::<BTreeSet<_>>().len() < 3;
    if !binary || width(predictions)? > 2 {
        if multi_class == "raise" || max_fpr != 1.0 {
            return Err(MetricError::new(
                "multiclass ROC AUC requires multi_class set to ovr or ovo and full AUC",
            ));
        }
        let labels = optional_columns(options.get("labels"))?;
        let encoding = LabelEncoding::new(&[&truth, labels.as_deref().unwrap_or_default()])?;
        let labels = labels
            .as_deref()
            .map(|labels| encode(&encoding, labels))
            .transpose()?;
        let truth = encode(&encoding, &truth)?;
        let scores = score_matrix(predictions.array()?)?;
        return core::multiclass_roc_auc(
            &truth,
            &scores,
            weights,
            labels.as_deref(),
            average,
            multi_class == "ovo",
        )
        .map(auc_output);
    }
    let scores = columns(predictions)?
        .iter()
        .map(score)
        .collect::<Result<Vec<_>>>()?;
    core::binary_roc_auc(&encoded_truth, &scores, weights, max_fpr).map(Value::from)
}

pub fn evaluate(
    name: &str,
    truth: &Value,
    predictions: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    match name {
        "evaluate_confusion_matrix" => confusion_matrix(truth, predictions, options),
        "evaluate_roc_auc" => roc_auc(truth, predictions, options),
        _ => Err(MetricError::new("unknown Evaluate classification metric")),
    }
}
