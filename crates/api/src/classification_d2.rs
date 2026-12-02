use crate::{
    classification_evaluation::{columns, weights},
    LabelEncoding, Options, Value,
};
use rustscore_core::{
    classification_d2::{d2_classification_score, ProbabilityLoss},
    MetricError, Result,
};
use std::collections::BTreeSet;

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let loss = match name {
        "d2_log_loss_score" => ProbabilityLoss::LogLoss,
        "d2_brier_score" => ProbabilityLoss::Brier,
        _ => return Err(MetricError::new("unknown classification D-squared loss")),
    };
    let y_pred = y_pred.array()?;
    if y_pred.len() < 2 {
        return Ok(f64::NAN.into());
    }
    let truth = columns(y_true)?;
    let mut scores = y_pred
        .iter()
        .map(|value| match value {
            Value::Array(_) => value.numbers(),
            value => Ok(vec![value.number()?]),
        })
        .collect::<Result<Vec<_>>>()?;
    let width = scores[0].len();
    if width == 0 || scores.iter().any(|row| row.len() != width) {
        return Err(MetricError::new(
            "probability scores must form a nonempty rectangular matrix",
        ));
    }
    if width == 1 {
        for row in &mut scores {
            row.insert(0, 1.0 - row[0]);
        }
    }
    let targets = if matches!(loss, ProbabilityLoss::Brier) && width == 1 {
        binary_targets(&truth, options.get("pos_label"))?
    } else {
        let labels = match options.get("labels") {
            Value::Null => truth.as_slice(),
            value => value.array()?,
        };
        let encoding = LabelEncoding::new(&[labels])?;
        let class_ids = labels
            .iter()
            .map(|value| encoding.encode(value))
            .collect::<Result<BTreeSet<_>>>()?;
        if class_ids.len() < 2 || class_ids.len() != scores[0].len() {
            return Err(MetricError::new(
                "probability columns must match at least two classes",
            ));
        }
        truth
            .iter()
            .map(|value| encoding.encode(value).map(|index| index as usize))
            .collect::<Result<Vec<_>>>()?
    };
    d2_classification_score(&targets, &scores, weights(options)?.as_deref(), loss).map(Value::from)
}

fn binary_targets(truth: &[Value], positive: &Value) -> Result<Vec<usize>> {
    let encoding = LabelEncoding::new(&[truth])?;
    let ids = truth
        .iter()
        .map(|value| encoding.encode(value))
        .collect::<Result<Vec<_>>>()?;
    let present = ids.iter().copied().collect::<BTreeSet<_>>();
    if present.is_empty() || present.len() > 2 {
        return Err(MetricError::new(
            "a probability vector requires binary targets",
        ));
    }
    let event = if matches!(positive, Value::Null) {
        if matches!(truth[0], Value::Text(_)) {
            return Err(MetricError::new(
                "pos_label is required for binary text labels",
            ));
        }
        if present.len() == 1 && matches!(truth[0].integer(), Ok(-1..=1)) {
            encoding.encode(&Value::Integer(1)).unwrap_or(-1)
        } else {
            *present.last().expect("nonempty classes")
        }
    } else {
        encoding.encode(positive).unwrap_or(-1)
    };
    Ok(ids.into_iter().map(|id| usize::from(id == event)).collect())
}
