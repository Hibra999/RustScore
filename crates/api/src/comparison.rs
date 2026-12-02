use crate::{LabelEncoding, Options, Value};
use rustscore_core::{comparison, MetricError, Result};

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    match name {
        "wilcoxon_signed_rank" => {
            comparison::wilcoxon(&y_true.numbers()?, &y_pred.numbers()?).map(score_report)
        }
        "prediction_agreement" => {
            let labels = LabelEncoding::new(&[y_true.array()?, y_pred.array()?])?;
            comparison::prediction_agreement(&labels.vector(y_true)?, &labels.vector(y_pred)?)
                .map(Value::from)
        }
        "mcnemar_test" => {
            let truth = options.get("references");
            let labels = LabelEncoding::new(&[y_true.array()?, y_pred.array()?, truth.array()?])?;
            comparison::mcnemar(
                &labels.vector(y_true)?,
                &labels.vector(y_pred)?,
                &labels.vector(truth)?,
            )
            .map(score_report)
        }
        _ => Err(MetricError::new(format!(
            "unknown comparison metric: {name}"
        ))),
    }
}

fn score_report(scores: [f64; 2]) -> Value {
    Value::Array(vec![
        Value::Array(vec![
            Value::Text("stat".to_owned()),
            Value::Text("p".to_owned()),
        ]),
        scores.to_vec().into(),
    ])
}
