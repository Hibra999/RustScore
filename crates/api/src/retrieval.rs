use crate::{Options, Value};
use rustscore_core::retrieval::{
    self, Aggregation, EmptyTargetAction, QueryOptions, RetrievalMetric,
};
use rustscore_core::{MetricError, Result};

fn append_integers(value: &Value, dimensions: &[usize], values: &mut Vec<i64>) -> Result<()> {
    if let Some((&length, remaining)) = dimensions.split_first() {
        let children = value.array()?;
        if children.len() != length {
            return Err(MetricError::new(
                "relevance, scores and query indexes must have the same shape",
            ));
        }
        for child in children {
            append_integers(child, remaining, values)?;
        }
    } else {
        values.push(value.integer()?);
    }
    Ok(())
}

fn integers(value: &Value, dimensions: &[usize], count: usize) -> Result<Vec<i64>> {
    let mut output = Vec::with_capacity(count);
    append_integers(value, dimensions, &mut output)?;
    Ok(output)
}

fn option<T>(value: &Value, read: impl Fn(&Value) -> Result<T>) -> Result<Option<T>> {
    match value {
        Value::Null => Ok(None),
        value => read(value).map(Some),
    }
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let (shape, scores) = y_pred.numeric_array()?;
    if shape.is_empty() {
        return Err(MetricError::new(
            "retrieval requires arrays of relevance labels and scores",
        ));
    }
    let truth = integers(y_true, &shape, scores.len())?;
    let indexes = option(options.get("indexes"), |value| {
        integers(value, &shape, scores.len())
    })?;
    let config = QueryOptions {
        indexes: indexes.as_deref(),
        ignore_index: option(options.get("ignore_index"), Value::integer)?,
        empty_target_action: match options.text("empty_target_action", "neg")? {
            "neg" => EmptyTargetAction::Neg,
            "pos" => EmptyTargetAction::Pos,
            "skip" => EmptyTargetAction::Skip,
            "error" => EmptyTargetAction::Error,
            _ => {
                return Err(MetricError::new(
                    "empty_target_action must be neg, pos, skip or error",
                ))
            }
        },
        aggregation: match options.text("aggregation", "mean")? {
            "mean" => Aggregation::Mean,
            "median" => Aggregation::Median,
            "min" => Aggregation::Min,
            "max" => Aggregation::Max,
            _ => {
                return Err(MetricError::new(
                    "aggregation must be mean, median, min or max",
                ))
            }
        },
    };

    if matches!(
        name,
        "retrieval_precision_recall_curve" | "retrieval_recall_at_fixed_precision"
    ) {
        let curve = retrieval::precision_recall_curve(
            &truth,
            &scores,
            option(options.get("max_k"), Value::usize)?,
            options.boolean("adaptive_k", false)?,
            config,
        )?;
        let output = if name == "retrieval_recall_at_fixed_precision" {
            let (recall, cutoff) = retrieval::recall_at_fixed_precision(
                &curve,
                options.get("min_precision").number()?,
            )?;
            vec![Value::from(recall), Value::from(cutoff)]
        } else {
            vec![
                Value::from(curve.precision),
                Value::from(curve.recall),
                Value::from(curve.top_k),
            ]
        };
        return Ok(output.into());
    }

    let metric = match name {
        "retrieval_precision" => RetrievalMetric::Precision {
            adaptive_k: options.boolean("adaptive_k", false)?,
        },
        "retrieval_recall" => RetrievalMetric::Recall,
        "retrieval_fall_out" => RetrievalMetric::FallOut,
        "retrieval_hit_rate" => RetrievalMetric::HitRate,
        "retrieval_reciprocal_rank" => RetrievalMetric::ReciprocalRank,
        "retrieval_r_precision" => RetrievalMetric::RPrecision,
        "retrieval_average_precision" => RetrievalMetric::AveragePrecision,
        "retrieval_normalized_dcg" => RetrievalMetric::NormalizedDcg,
        "retrieval_auroc" => RetrievalMetric::Auroc {
            max_fpr: option(options.get("max_fpr"), Value::number)?,
        },
        _ => {
            return Err(MetricError::new(format!(
                "unknown retrieval metric: {name}"
            )))
        }
    };
    let top_k = option(options.get("top_k"), Value::usize)?;
    retrieval::score(metric, &truth, &scores, top_k, config).map(Value::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_api_groups_rankings_and_preserves_curve_series() {
        let truth = vec![
            vec![Value::Bool(true), Value::Bool(false)],
            vec![Value::Bool(false), Value::Bool(true)],
        ]
        .into();
        let scores = vec![vec![0.9, 0.5], vec![0.8, 0.7]].into();
        let indexes = vec![vec![0_i64, 0], vec![1, 1]].into();
        let options = [("indexes".to_owned(), indexes)];
        let curve = evaluate(
            "retrieval_precision_recall_curve",
            &truth,
            &scores,
            &Options(&options),
        )
        .unwrap();
        assert_eq!(
            curve,
            vec![
                Value::from(vec![0.5, 0.5]),
                Value::from(vec![0.5, 1.0]),
                Value::from(vec![1_i64, 2])
            ]
            .into()
        );
        assert!(evaluate(
            "retrieval_precision",
            &vec![1_i64, 0].into(),
            &scores,
            &Options(&[])
        )
        .is_err());
    }
}
