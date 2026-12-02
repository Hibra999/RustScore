use super::{columns, evaluation_average, multilabel, pairs, weights, zero_division};
use crate::{classification::indicator_matrix, LabelEncoding, Options, Value};
use rustscore_core::{
    classification::KappaWeights,
    classification_evaluation::{
        precision_recall_fscore_support,
        sklearn::{self, JaccardScore, Normalize},
        PrfResult,
    },
    MetricError, Result,
};
use std::collections::BTreeSet;

#[path = "classification_sklearn_accuracy.rs"]
mod accuracy;

pub(super) fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "sklearn_precision_score"
            | "sklearn_recall_score"
            | "sklearn_f1_score"
            | "sklearn_fbeta_score"
            | "sklearn_jaccard_score"
            | "sklearn_balanced_accuracy_score"
            | "sklearn_hamming_loss"
            | "sklearn_cohen_kappa_score"
            | "sklearn_matthews_corrcoef"
            | "sklearn_confusion_matrix"
            | "sklearn_log_loss"
    ) || accuracy::supports_name(name)
}

fn labels<'a>(options: &'a Options<'_>) -> Result<Option<&'a [Value]>> {
    match options.get("labels") {
        Value::Null => Ok(None),
        value => value.array().map(Some),
    }
}

fn loss(
    y_true: &Value,
    y_proba: &Value,
    labels: Option<&[Value]>,
    weights: Option<&[f64]>,
    normalize: bool,
) -> Result<f64> {
    let mut scores = y_proba
        .array()?
        .iter()
        .map(|row| match row {
            Value::Array(_) => row.numbers(),
            value => Ok(vec![value.number()?]),
        })
        .collect::<Result<Vec<_>>>()?;
    let width = scores.first().map_or(0, Vec::len);
    if width == 0 || scores.iter().any(|row| row.len() != width) {
        return Err(MetricError::new(
            "probabilities must be rectangular and nonempty",
        ));
    }
    if width == 1 {
        for row in &mut scores {
            row.insert(0, 1.0 - row[0]);
        }
    }
    let width = scores[0].len();
    let target: Vec<Vec<usize>> = if multilabel(y_true)? {
        if labels.is_some() {
            return Err(MetricError::new(
                "labels are inferred from the columns for multilabel log loss",
            ));
        }
        let rows = indicator_matrix(y_true.array()?)?;
        if rows.iter().any(|row| row.len() != width) {
            return Err(MetricError::new(
                "probability and indicator columns must match",
            ));
        }
        rows.into_iter()
            .map(|row| {
                row.into_iter()
                    .enumerate()
                    .filter_map(|(column, positive)| positive.then_some(column))
                    .collect()
            })
            .collect()
    } else {
        let truth = columns(y_true)?;
        let labels = labels.unwrap_or(&truth);
        let encoding = LabelEncoding::new(&[labels])?;
        let classes: BTreeSet<_> = labels
            .iter()
            .map(|label| encoding.encode(label))
            .collect::<Result<_>>()?;
        if classes.len() != width {
            return Err(MetricError::new(
                "probability columns must match the number of classes",
            ));
        }
        truth
            .iter()
            .map(|label| encoding.encode(label).map(|index| vec![index as usize]))
            .collect::<Result<_>>()?
    };
    sklearn::log_loss(&target, &scores, normalize, weights)
}

pub(super) fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    if accuracy::supports_name(name) {
        return accuracy::evaluate(name, y_true, y_pred, options);
    }
    let weights = weights(options)?;
    let weights = weights.as_deref();
    let selected = labels(options)?;
    if name == "sklearn_log_loss" {
        return loss(
            y_true,
            y_pred,
            selected,
            weights,
            options.boolean("normalize", true)?,
        )
        .map(Value::from);
    }
    let (data, selected) = pairs(y_true, y_pred, selected)?;
    let pairs = data.as_targets();
    let selected = selected.as_deref();
    match name {
        "sklearn_balanced_accuracy_score" => {
            sklearn::balanced_accuracy(pairs, options.boolean("adjusted", false)?, weights)
                .map(Value::from)
        }
        "sklearn_hamming_loss" => sklearn::hamming_loss(pairs, weights).map(Value::from),
        "sklearn_matthews_corrcoef" => sklearn::matthews(pairs, weights).map(Value::from),
        "sklearn_confusion_matrix" => {
            let normalize = match options.get("normalize") {
                Value::Null => Normalize::None,
                value => match value.text()? {
                    "true" => Normalize::True,
                    "pred" => Normalize::Predicted,
                    "all" => Normalize::All,
                    _ => {
                        return Err(MetricError::new(
                            "normalize must be true, pred, all, or null",
                        ))
                    }
                },
            };
            sklearn::confusion_matrix(pairs, selected, weights, normalize).map(Value::from)
        }
        "sklearn_cohen_kappa_score" => {
            let kind = match options.get("weights") {
                Value::Null => KappaWeights::Unweighted,
                value => match value.text()? {
                    "linear" => KappaWeights::Linear,
                    "quadratic" => KappaWeights::Quadratic,
                    _ => {
                        return Err(MetricError::new(
                            "weights must be linear, quadratic, or null",
                        ))
                    }
                },
            };
            let replace = match options.get("replace_undefined_by") {
                Value::Null => f64::NAN,
                Value::Float(value) if value.is_nan() => f64::NAN,
                value => value.number()?,
            };
            sklearn::cohen_kappa(pairs, selected, weights, kind, replace).map(Value::from)
        }
        name => {
            let average = match options.get("average") {
                Value::Null if options.0.iter().any(|(key, _)| key == "average") => "none",
                Value::Null => "binary",
                value => value.text()?,
            };
            let positive = if options.0.iter().any(|(key, _)| key == "pos_label") {
                options.get("pos_label")
            } else {
                &Value::Integer(1)
            };
            let average = evaluation_average(&data, average, positive)?;
            let undefined = zero_division(options)?;
            if name == "sklearn_jaccard_score" {
                return Ok(
                    match sklearn::jaccard(pairs, selected, average, undefined, weights)? {
                        JaccardScore::Scalar(value) => value.into(),
                        JaccardScore::PerLabel(values) => values.into(),
                    },
                );
            }
            let beta = if name == "sklearn_fbeta_score" {
                match options.get("beta") {
                    Value::Float(value) if *value == f64::INFINITY => *value,
                    value => value.number()?,
                }
            } else {
                1.0
            };
            let column = match name {
                "sklearn_precision_score" => 0,
                "sklearn_recall_score" => 1,
                "sklearn_f1_score" | "sklearn_fbeta_score" => 2,
                _ => {
                    return Err(MetricError::new(
                        "unknown scikit-learn classification metric",
                    ))
                }
            };
            Ok(
                match precision_recall_fscore_support(
                    pairs, selected, average, beta, undefined, weights,
                )? {
                    PrfResult::Averaged(values) => values[column].into(),
                    PrfResult::PerLabel(scores) => scores
                        .into_iter()
                        .map(|score| score.values[column])
                        .collect::<Vec<_>>()
                        .into(),
                },
            )
        }
    }
}
