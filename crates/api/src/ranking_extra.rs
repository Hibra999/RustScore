use crate::{LabelEncoding, Options, Value};
use rustscore_core::ranking_extra::{self, GainOptions};
use rustscore_core::{MetricError, Result};

pub fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "auc" | "dcg_score" | "ndcg_score" | "det_curve" | "confusion_matrix_at_thresholds"
    )
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    if name == "auc" {
        return ranking_extra::auc(&y_true.numbers()?, &y_pred.numbers()?).map(Value::from);
    }
    let weights = match options.get("sample_weight") {
        Value::Null => None,
        value => Some(value.numbers()?),
    };
    if matches!(name, "dcg_score" | "ndcg_score") {
        let (shape, truth) = y_true.numeric_array()?;
        let (prediction_shape, scores) = y_pred.numeric_array()?;
        if shape.len() != 2 || shape != prediction_shape {
            return Err(MetricError::new(
                "gain inputs must be equally shaped query-by-document matrices",
            ));
        }
        let k = match options.get("k") {
            Value::Null => None,
            value => Some(value.usize()?),
        };
        return ranking_extra::discounted_gain(
            &truth,
            &scores,
            shape[1],
            GainOptions {
                k,
                log_base: options.number("log_base", 2.0)?,
                ignore_ties: options.boolean("ignore_ties", false)?,
                normalize: name == "ndcg_score",
                sample_weights: weights.as_deref(),
            },
        )
        .map(Value::from);
    }

    let values = y_true.array()?;
    let one = Value::Integer(1);
    let pos = match options.get("pos_label") {
        Value::Null => {
            if values
                .iter()
                .any(|value| !matches!(value.integer(), Ok(-1..=1)))
                || values.iter().any(|value| value.integer() == Ok(-1))
                    && values.iter().any(|value| value.integer() == Ok(0))
            {
                return Err(MetricError::new(
                    "specify pos_label for labels outside {0,1} or {-1,1}",
                ));
            }
            &one
        }
        value => value,
    };
    let encoding = LabelEncoding::new(&[values, std::slice::from_ref(pos)])?;
    let positive = encoding.encode(pos)?;
    let truth = values
        .iter()
        .map(|value| encoding.encode(value).map(|label| label == positive))
        .collect::<Result<Vec<_>>>()?;
    let counts = ranking_extra::threshold_counts(&truth, &y_pred.numbers()?, weights.as_deref())?;
    if name == "det_curve" {
        let seen = values
            .iter()
            .map(|value| encoding.encode(value))
            .collect::<Result<std::collections::BTreeSet<_>>>()?;
        if seen.len() != 2 {
            return Err(MetricError::new("DET requires two observed classes"));
        }
        return ranking_extra::detection_error_tradeoff(
            &counts,
            options.boolean("drop_intermediate", false)?,
        )
        .map(Value::from);
    }
    if name != "confusion_matrix_at_thresholds" {
        return Err(MetricError::new(format!("unknown ranking metric: {name}")));
    }
    let total = counts.last().expect("validated labels and positive weight");
    Ok(vec![
        counts
            .iter()
            .map(|p| total.false_positive - p.false_positive)
            .collect::<Vec<_>>(),
        counts.iter().map(|p| p.false_positive).collect(),
        counts
            .iter()
            .map(|p| total.true_positive - p.true_positive)
            .collect(),
        counts.iter().map(|p| p.true_positive).collect(),
        counts.iter().map(|p| p.threshold).collect(),
    ]
    .into())
}
