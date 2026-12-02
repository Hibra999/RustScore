use crate::{classification::indicator_matrix, LabelEncoding, Options, Value};
use rustscore_core::{
    classification::Average,
    classification_evaluation::{self, PrfResult, TargetPairs},
    MetricError, Result,
};
use std::collections::BTreeSet;

#[path = "classification_sklearn.rs"]
mod sklearn;

pub fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "zero_one_loss"
            | "hinge_loss"
            | "multilabel_confusion_matrix"
            | "precision_recall_fscore_support"
            | "classification_report"
    ) || sklearn::supports_name(name)
}

pub(super) fn weights(options: &Options<'_>) -> Result<Option<Vec<f64>>> {
    match options.get("sample_weight") {
        Value::Null => Ok(None),
        value @ Value::Array(_) => value.numbers().map(Some),
        value => Ok(Some(vec![value.number()?])),
    }
}

pub(super) fn columns(value: &Value) -> Result<Vec<Value>> {
    value
        .array()?
        .iter()
        .map(|value| match value {
            Value::Array(row) if row.len() == 1 => Ok(row[0].clone()),
            Value::Array(_) => Err(MetricError::new("expected one class label per row")),
            value => Ok(value.clone()),
        })
        .collect()
}

fn multilabel(value: &Value) -> Result<bool> {
    Ok(matches!(value.array()?.first(), Some(Value::Array(items)) if items.len() > 1))
}

enum PairData {
    Labels(Vec<i64>, Vec<i64>, LabelEncoding),
    Indicators(Vec<Vec<bool>>, Vec<Vec<bool>>),
}

impl PairData {
    fn as_targets(&self) -> TargetPairs<'_> {
        match self {
            Self::Labels(truth, prediction, _) => TargetPairs::Labels(truth, prediction),
            Self::Indicators(truth, prediction) => TargetPairs::Indicators(truth, prediction),
        }
    }
}

fn pairs(
    y_true: &Value,
    y_pred: &Value,
    selected: Option<&[Value]>,
) -> Result<(PairData, Option<Vec<i64>>)> {
    if multilabel(y_true)? || multilabel(y_pred)? {
        return Ok((
            PairData::Indicators(
                indicator_matrix(y_true.array()?)?,
                indicator_matrix(y_pred.array()?)?,
            ),
            selected
                .map(|labels| labels.iter().map(Value::integer).collect())
                .transpose()?,
        ));
    }
    let truth = columns(y_true)?;
    let prediction = columns(y_pred)?;
    let encoding = LabelEncoding::new(&[&truth, &prediction, selected.unwrap_or_default()])?;
    let encode = |values: &[Value]| {
        values
            .iter()
            .map(|label| encoding.encode(label))
            .collect::<Result<Vec<_>>>()
    };
    let labels = selected.map(encode).transpose()?;
    Ok((
        PairData::Labels(encode(&truth)?, encode(&prediction)?, encoding),
        labels,
    ))
}

fn zero_division(options: &Options<'_>) -> Result<f64> {
    match options.get("zero_division") {
        Value::Null => Ok(0.0),
        Value::Text(value) if value == "warn" => Ok(0.0),
        Value::Float(value) if value.is_nan() => Ok(f64::NAN),
        value => value.number(),
    }
}

fn report(
    data: &PairData,
    labels: Option<&[i64]>,
    weights: Option<&[f64]>,
    options: &Options<'_>,
) -> Result<Value> {
    let scores = classification_evaluation::classification_report(
        data.as_targets(),
        labels,
        zero_division(options)?,
        weights,
    )?;
    let mut names: Vec<_> = match options.get("target_names") {
        Value::Null => match data {
            PairData::Labels(truth, predicted, encoding) => {
                let order = labels.map_or_else(
                    || {
                        truth
                            .iter()
                            .chain(predicted)
                            .copied()
                            .collect::<BTreeSet<_>>()
                            .into_iter()
                            .collect()
                    },
                    <[i64]>::to_vec,
                );
                order
                    .into_iter()
                    .map(|label| match encoding.decode(label) {
                        Value::Text(value) => value,
                        Value::Integer(value) => value.to_string(),
                        _ => unreachable!("encoded label"),
                    })
                    .collect()
            }
            PairData::Indicators(truth, _) => labels.map_or_else(
                || (0..truth[0].len()).map(|label| label.to_string()).collect(),
                |labels| labels.iter().map(ToString::to_string).collect(),
            ),
        },
        value => value
            .array()?
            .iter()
            .map(|name| name.text().map(str::to_owned))
            .collect::<Result<_>>()?,
    };
    if names.len() != scores.per_label.len() {
        return Err(MetricError::new(
            "target_names must contain one name per output label",
        ));
    }
    let row = |score: classification_evaluation::PrfScore| {
        score
            .values
            .into_iter()
            .chain([score.support])
            .collect::<Vec<_>>()
            .into()
    };
    let mut values: Vec<Value> = scores.per_label.into_iter().map(row).collect();
    if scores.micro_is_accuracy {
        names.push("accuracy".into());
        values.push(scores.micro.values[0].into());
    } else {
        names.push("micro avg".into());
        values.push(row(scores.micro));
    }
    names.extend(["macro avg".into(), "weighted avg".into()]);
    values.extend([row(scores.macro_average), row(scores.weighted)]);
    if let Some(scores) = scores.samples {
        names.push("samples avg".into());
        values.push(row(scores));
    }
    Ok(Value::Array(vec![
        Value::Array(names.into_iter().map(Value::Text).collect()),
        Value::Array(values),
    ]))
}

fn evaluation_average(data: &PairData, average: &str, positive: &Value) -> Result<Average> {
    Ok(match average {
        "none" => Average::PerClass,
        "micro" => Average::Micro,
        "macro" => Average::Macro,
        "weighted" => Average::Weighted,
        "samples" => Average::Samples,
        "binary" => {
            let event = match data {
                PairData::Labels(_, _, encoding) => encoding.encode(positive).unwrap_or(-1),
                PairData::Indicators(..) => -1,
            };
            Average::Binary(event)
        }
        _ => {
            return Err(MetricError::new(
                "average must be none, binary, micro, macro, weighted, or samples",
            ))
        }
    })
}

fn prf(
    data: &PairData,
    labels: Option<&[i64]>,
    weights: Option<&[f64]>,
    options: &Options<'_>,
) -> Result<Value> {
    let positive = match options.get("pos_label") {
        Value::Null => &Value::Integer(1),
        value => value,
    };
    let average = evaluation_average(data, options.text("average", "none")?, positive)?;
    let beta = match options.get("beta") {
        Value::Float(value) if *value == f64::INFINITY => *value,
        _ => options.number("beta", 1.0)?,
    };
    let result = classification_evaluation::precision_recall_fscore_support(
        data.as_targets(),
        labels,
        average,
        beta,
        zero_division(options)?,
        weights,
    )?;
    match result {
        PrfResult::PerLabel(scores) => {
            let mut columns = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for score in scores {
                for (column, value) in columns
                    .iter_mut()
                    .zip(score.values.into_iter().chain([score.support]))
                {
                    column.push(value);
                }
            }
            Ok(columns.to_vec().into())
        }
        PrfResult::Averaged(values) => {
            let mut scores: Vec<_> = values.into_iter().map(Value::from).collect();
            scores.push(Value::Null);
            Ok(Value::Array(scores))
        }
    }
}

fn hinge(
    y_true: &Value,
    y_pred: &Value,
    labels: Option<&[Value]>,
    weights: Option<&[f64]>,
) -> Result<Value> {
    let truth = columns(y_true)?;
    let encoding = LabelEncoding::new(&[&truth, labels.unwrap_or_default()])?;
    let truth = truth
        .iter()
        .map(|label| encoding.encode(label))
        .collect::<Result<Vec<_>>>()?;
    let labels = labels
        .map(|labels| {
            labels
                .iter()
                .map(|label| encoding.encode(label))
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    let decisions = y_pred
        .array()?
        .iter()
        .map(|row| match row {
            Value::Array(_) => row.numbers(),
            value => Ok(vec![value.number()?]),
        })
        .collect::<Result<Vec<_>>>()?;
    classification_evaluation::hinge_loss(&truth, &decisions, labels.as_deref(), weights)
        .map(Value::from)
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    if sklearn::supports_name(name) {
        return sklearn::evaluate(name, y_true, y_pred, options);
    }
    let weights = weights(options)?;
    let labels = match options.get("labels") {
        Value::Null => None,
        value => Some(value.array()?),
    };
    if name == "hinge_loss" {
        return hinge(y_true, y_pred, labels, weights.as_deref());
    }
    let (data, labels) = pairs(y_true, y_pred, labels)?;
    let pairs = data.as_targets();
    match name {
        "precision_recall_fscore_support" => {
            prf(&data, labels.as_deref(), weights.as_deref(), options)
        }
        "classification_report" => report(&data, labels.as_deref(), weights.as_deref(), options),
        "zero_one_loss" => classification_evaluation::zero_one_loss(
            pairs,
            options.boolean("normalize", true)?,
            weights.as_deref(),
        )
        .map(Value::from),
        "multilabel_confusion_matrix" => {
            let matrices = classification_evaluation::multilabel_confusion_matrix(
                pairs,
                labels.as_deref(),
                options.boolean("samplewise", false)?,
                weights.as_deref(),
            )?;
            Ok(matrices
                .into_iter()
                .map(|matrix| matrix.map(|row| row.to_vec()).to_vec())
                .collect::<Vec<_>>()
                .into())
        }
        _ => Err(MetricError::new(format!(
            "unknown classification evaluation metric: {name}"
        ))),
    }
}
