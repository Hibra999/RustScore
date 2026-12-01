use crate::classification::{indicator, indicator_matrix, sample_weights};
use crate::{LabelEncoding, Options, Value};
use rustscore_core::probability::{self, RankedMetric, RankingAverage, RankingScore};
use rustscore_core::{MetricError, Result};
use std::collections::{BTreeMap, BTreeSet};

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let weights = sample_weights(options)?;
    let weights = weights.as_deref();
    let target_rows = y_true.array()?;
    let score_rows = y_pred.array()?;
    let multilabel = matches!(target_rows.first(), Some(Value::Array(_)));
    let score_matrix = matches!(score_rows.first(), Some(Value::Array(_)));

    if !multilabel && !score_matrix {
        let binary = binary_targets(y_true, options.get("pos_label"))?;
        let scores = y_pred.numbers()?;
        return match name {
            "brier_score_loss" => Ok(probability::brier_score_loss(
                &binary,
                &scores,
                weights,
                brier_scale(options)?.unwrap_or(true),
            )?
            .into()),
            "roc_auc_score" => Ok(probability::roc_auc_score(&binary, &scores, weights)?.into()),
            "average_precision_score" => {
                Ok(probability::average_precision_score(&binary, &scores, weights)?.into())
            }
            "roc_curve" => {
                let curve = probability::roc_curve(&binary, &scores, weights)?;
                Ok(vec![
                    curve.false_positive_rate,
                    curve.true_positive_rate,
                    curve.thresholds,
                ]
                .into())
            }
            "precision_recall_curve" => {
                let curve = probability::precision_recall_curve(&binary, &scores, weights)?;
                Ok(vec![curve.precision, curve.recall, curve.thresholds].into())
            }
            _ => Err(MetricError::new(format!(
                "unknown probability metric: {name}"
            ))),
        };
    }

    if matches!(name, "roc_curve" | "precision_recall_curve") {
        return Err(MetricError::new(
            "curves require a label vector and a single score vector",
        ));
    }
    if !matches!(options.get("pos_label"), Value::Null) {
        return Err(MetricError::new("pos_label requires a single score vector"));
    }
    let scores = y_pred.matrix()?;
    let columns = scores.first().map_or(0, Vec::len);
    if name == "brier_score_loss" {
        if multilabel {
            return Err(MetricError::new(
                "Brier loss requires mutually exclusive target classes",
            ));
        }
        let targets = target_columns(y_true, options.get("labels"), columns)?;
        return Ok(probability::multiclass_brier_score_loss(
            &targets,
            &scores,
            weights,
            brier_scale(options)?,
        )?
        .into());
    }

    let metric = match name {
        "roc_auc_score" => RankedMetric::RocAuc,
        "average_precision_score" => RankedMetric::AveragePrecision,
        _ => {
            return Err(MetricError::new(format!(
                "unknown probability metric: {name}"
            )))
        }
    };
    let average = match options.text("average", "macro")? {
        "micro" => RankingAverage::Micro,
        "macro" => RankingAverage::Macro,
        "weighted" => RankingAverage::Weighted,
        "samples" if multilabel => RankingAverage::Samples,
        "none" | "per_class" => RankingAverage::PerLabel,
        _ => return Err(MetricError::new(
            "ranking average must be micro, macro, weighted, or none; samples requires indicators",
        )),
    };
    let indicators = if multilabel {
        if !matches!(options.get("labels"), Value::Null) {
            return Err(MetricError::new(
                "indicator columns already establish class order",
            ));
        }
        indicator_matrix(target_rows)?
    } else {
        target_columns(y_true, options.get("labels"), columns)?
            .into_iter()
            .map(|label| {
                let mut row = vec![false; columns];
                row[label] = true;
                row
            })
            .collect()
    };
    Ok(
        match probability::ranked_score(metric, &indicators, &scores, weights, average)? {
            RankingScore::Scalar(value) => value.into(),
            RankingScore::PerLabel(values) => values.into(),
        },
    )
}

fn brier_scale(options: &Options<'_>) -> Result<Option<bool>> {
    match options.get("scale_by_half") {
        Value::Null => Ok(None),
        Value::Text(value) if value == "auto" => Ok(None),
        value => value.boolean().map(Some),
    }
}

fn binary_targets(target: &Value, positive: &Value) -> Result<Vec<bool>> {
    let labels = target.array()?;
    if matches!(positive, Value::Null) {
        let indicator: Result<Vec<_>> = labels.iter().map(indicator).collect();
        if let Ok(indicator) = indicator {
            return Ok(indicator);
        }
    }
    let explicit = if matches!(positive, Value::Null) {
        &[]
    } else {
        std::slice::from_ref(positive)
    };
    let encoding = LabelEncoding::new(&[labels, explicit])?;
    let labels = encoding.vector(target)?;
    let positive = if matches!(positive, Value::Null) {
        let unique = labels.iter().copied().collect::<BTreeSet<_>>();
        if unique.len() != 2 {
            return Err(MetricError::new(
                "a single score vector needs binary targets or an explicit pos_label",
            ));
        }
        *unique.last().expect("there are two labels")
    } else {
        encoding.encode(positive)?
    };
    Ok(labels.into_iter().map(|label| label == positive).collect())
}

fn target_columns(target: &Value, labels: &Value, columns: usize) -> Result<Vec<usize>> {
    if columns < 2 {
        return Err(MetricError::new("score matrices need at least two columns"));
    }
    let explicit = match labels {
        Value::Null => &[][..],
        value => value.array()?,
    };
    let encoding = LabelEncoding::new(&[target.array()?, explicit])?;
    let target = encoding.vector(target)?;
    let column_labels: Vec<_> = if matches!(labels, Value::Null) {
        target
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    } else {
        encoding.vector(labels)?
    };
    let column_map: BTreeMap<_, _> = column_labels
        .iter()
        .enumerate()
        .map(|(index, &label)| (label, index))
        .collect();
    if column_labels.len() != columns || column_map.len() != columns {
        return Err(MetricError::new(
            "score matrices require one unique label per column",
        ));
    }
    target
        .iter()
        .map(|label| {
            column_map
                .get(label)
                .copied()
                .ok_or_else(|| MetricError::new("target class has no score column"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(value: &str) -> Value {
        Value::Text(value.to_owned())
    }

    #[test]
    fn dispatches_string_binary_and_ordered_multiclass_labels() {
        let truth = vec![text("neg"), text("pos"), text("neg"), text("pos")].into();
        let prediction = vec![0.5, 0.5, 0.1, 0.9].into();
        let weights = [("sample_weights".to_owned(), vec![2.0, 1.0, 3.0, 4.0].into())];
        let auc = evaluate("roc_auc_score", &truth, &prediction, &Options(&weights))
            .unwrap()
            .number()
            .unwrap();
        assert!((auc - 0.96).abs() < 1e-12);
        let curve = evaluate("roc_curve", &truth, &prediction, &Options(&weights)).unwrap();
        assert_eq!(
            curve.array().unwrap()[2].array().unwrap()[0],
            Value::Float(f64::INFINITY)
        );

        let truth = vec![text("c"), text("b"), text("a")].into();
        let prediction = vec![
            vec![0.9, 0.07, 0.03],
            vec![0.1, 0.85, 0.05],
            vec![0.2, 0.05, 0.75],
        ]
        .into();
        let options = [(
            "labels".to_owned(),
            vec![text("c"), text("b"), text("a")].into(),
        )];
        assert_eq!(
            evaluate("roc_auc_score", &truth, &prediction, &Options(&options)).unwrap(),
            Value::Float(1.0)
        );
    }

    #[test]
    fn dispatches_multilabel_and_rejects_ambiguous_inputs() {
        let truth = vec![vec![true, false], vec![false, true]]
            .into_iter()
            .map(|row| row.into_iter().map(Value::Bool).collect::<Vec<_>>())
            .collect::<Vec<_>>()
            .into();
        let scores = vec![vec![0.9, 0.1], vec![0.8, 0.7]].into();
        let options = [("average".to_owned(), text("samples"))];
        assert_eq!(
            evaluate(
                "average_precision_score",
                &truth,
                &scores,
                &Options(&options)
            )
            .unwrap(),
            Value::Float(0.75)
        );
        assert!(evaluate("brier_score_loss", &truth, &scores, &Options(&[])).is_err());
        let truth = vec![0_i64, 0].into();
        let scores = vec![0.2, 0.4].into();
        assert_eq!(
            evaluate("average_precision_score", &truth, &scores, &Options(&[])).unwrap(),
            Value::Float(0.0)
        );
        assert!(evaluate("roc_auc_score", &truth, &scores, &Options(&[])).is_err());
    }
}
