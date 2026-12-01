use crate::{LabelEncoding, Options, Value};
use rustscore_core::classification::{
    Average, Classification, KappaWeights, LabelMetric, MultilabelClassification, Score,
};
use rustscore_core::{classification, MetricError, Result};

mod ranking;

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    if matches!(
        name,
        "coverage_error" | "label_ranking_average_precision_score" | "label_ranking_loss"
    ) {
        return ranking::evaluate_multilabel_ranking(name, y_true, y_pred, options);
    }
    let true_labels = y_true.array()?;
    if matches!(
        name,
        "log_loss" | "top_k_accuracy" | "expected_calibration_error"
    ) {
        let supplied_labels = options.get("labels");
        let explicit_labels = match supplied_labels {
            Value::Null => &[][..],
            value => value.array()?,
        };
        let encoding = LabelEncoding::new(&[true_labels, explicit_labels])?;
        let truth = encoding.vector(y_true)?;
        let columns = if matches!(supplied_labels, Value::Null) {
            let mut labels = truth.clone();
            labels.sort_unstable();
            labels.dedup();
            labels
        } else {
            encoding.vector(supplied_labels)?
        };
        let scores = if matches!(y_pred.array()?.first(), Some(Value::Array(_))) {
            y_pred.matrix()?
        } else {
            if matches!(supplied_labels, Value::Null) && columns.len() == 1 {
                // A single observed label is ambiguous for a binary score vector.
                return Err(MetricError::new(
                    "supply both labels when only one class is observed",
                ));
            }
            if columns.len() != 2 {
                return Err(MetricError::new("a score vector requires two labels"));
            }
            y_pred
                .numbers()?
                .into_iter()
                .map(|value| vec![1.0 - value, value])
                .collect()
        };
        let result = match name {
            "log_loss" => classification::log_loss(&truth, &scores, &columns)?,
            "expected_calibration_error" => classification::expected_calibration_error(
                &truth,
                &scores,
                &columns,
                options.usize("n_bins", 10)?,
                sample_weights(options)?.as_deref(),
            )?,
            _ => {
                let k = options.usize("k", 2)?;
                classification::top_k_accuracy(&truth, &scores, &columns, k)?
            }
        };
        return Ok(result.into());
    }

    let predicted_labels = y_pred.array()?;
    if matches!(true_labels.first(), Some(Value::Array(_)))
        || matches!(predicted_labels.first(), Some(Value::Array(_)))
    {
        return evaluate_multilabel(name, true_labels, predicted_labels, options);
    }
    let explicit_positive = options.get("pos_label");
    let positives = if matches!(explicit_positive, Value::Null) {
        &[]
    } else {
        std::slice::from_ref(explicit_positive)
    };
    let encoding = LabelEncoding::new(&[true_labels, predicted_labels, positives])?;
    let truth = encoding.vector(y_true)?;
    let prediction = encoding.vector(y_pred)?;

    if name == "confusion_matrix" {
        return Ok(classification::confusion_matrix(&truth, &prediction)?
            .counts
            .into());
    }
    if name == "hamming_loss" {
        return Ok(classification::hamming_loss(&truth, &prediction)?.into());
    }
    let weights = sample_weights(options)?;
    if name == "cohens_kappa" {
        let weights_type = match options.text("weights", "unweighted")? {
            "unweighted" => KappaWeights::Unweighted,
            "linear" => KappaWeights::Linear,
            "quadratic" => KappaWeights::Quadratic,
            _ => {
                return Err(MetricError::new(
                    "kappa weights must be unweighted, linear, or quadratic",
                ));
            }
        };
        return Ok(classification::cohens_kappa_with_sample_weights(
            &truth,
            &prediction,
            weights_type,
            weights.as_deref(),
        )?
        .into());
    }
    if name == "accuracy_score" && weights.is_none() {
        return if options.boolean("normalize", true)? {
            Ok(classification::accuracy_score(&truth, &prediction)?.into())
        } else {
            Ok(classification::accuracy_count(&truth, &prediction)?.into())
        };
    }
    let statistics = Classification::new(&truth, &prediction, weights.as_deref())?;
    let result = match name {
        "accuracy_score" => {
            let result = if options.boolean("normalize", true)? {
                statistics.accuracy_score()
            } else {
                statistics.accuracy_count()
            };
            return Ok(result.into());
        }
        "balanced_accuracy" => {
            return Ok(statistics
                .balanced_accuracy(options.boolean("adjusted", false)?)
                .into());
        }
        "matthews_correlation_coefficient" => {
            let average = match options.text("average", "macro")? {
                "global" => return Ok(statistics.matthews_correlation_coefficient().into()),
                "macro" => Average::Macro,
                "weighted" => Average::Weighted,
                "none" | "per_class" => Average::PerClass,
                _ => {
                    return Err(MetricError::new(
                        "Matthews average must be global, macro, weighted, or none",
                    ));
                }
            };
            statistics.matthews_correlation_coefficient_averaged(average)?
        }
        "precision_score" | "recall_score" | "f1_score" | "fbeta_score" | "jaccard_score" => {
            let average = match options.text("average", "binary")? {
                "binary" => {
                    let positive = if matches!(explicit_positive, Value::Null) {
                        truth
                            .iter()
                            .chain(&prediction)
                            .copied()
                            .max()
                            .expect("classification has samples")
                    } else {
                        encoding.encode(explicit_positive)?
                    };
                    Average::Binary(positive)
                }
                "micro" => Average::Micro,
                "macro" => Average::Macro,
                "weighted" => Average::Weighted,
                "none" | "per_class" => Average::PerClass,
                _ => {
                    return Err(MetricError::new(
                        "average must be binary, micro, macro, weighted, or none",
                    ));
                }
            };
            let zero = options.number("zero_division", 0.0)?;
            statistics.score(label_metric(name, options)?, average, zero)?
        }
        _ => {
            return Err(MetricError::new(format!(
                "unknown classification metric: {name}"
            )));
        }
    };
    Ok(score_value(result))
}

fn score_value(result: Score) -> Value {
    match result {
        Score::Scalar(value) => value.into(),
        Score::PerClass(values) => values
            .into_iter()
            .map(|(_, value)| value)
            .collect::<Vec<_>>()
            .into(),
    }
}

pub(super) fn sample_weights(options: &Options<'_>) -> Result<Option<Vec<f64>>> {
    match options.get("sample_weights") {
        Value::Null => Ok(None),
        value => value.numbers().map(Some),
    }
}

fn label_metric(name: &str, options: &Options<'_>) -> Result<LabelMetric> {
    match name {
        "precision_score" => Ok(LabelMetric::Precision),
        "recall_score" => Ok(LabelMetric::Recall),
        "f1_score" => Ok(LabelMetric::Fbeta(1.0)),
        "fbeta_score" => Ok(LabelMetric::Fbeta(options.get("beta").number()?)),
        "jaccard_score" => Ok(LabelMetric::Jaccard),
        _ => Err(MetricError::new(format!(
            "{name} requires class-label vectors"
        ))),
    }
}

pub(super) fn indicator_matrix(rows: &[Value]) -> Result<Vec<Vec<bool>>> {
    rows.iter()
        .map(|row| row.array()?.iter().map(indicator).collect())
        .collect()
}

pub(super) fn indicator(value: &Value) -> Result<bool> {
    match value.integer() {
        Ok(0) => Ok(false),
        Ok(1) => Ok(true),
        _ => Err(MetricError::new(
            "multilabel indicators must be booleans, zero, or one",
        )),
    }
}

fn evaluate_multilabel(
    name: &str,
    truth: &[Value],
    prediction: &[Value],
    options: &Options<'_>,
) -> Result<Value> {
    let truth = indicator_matrix(truth)?;
    let prediction = indicator_matrix(prediction)?;
    let weights = sample_weights(options)?;
    let statistics = MultilabelClassification::new(&truth, &prediction, weights.as_deref())?;
    if name == "accuracy_score" {
        return Ok(if options.boolean("normalize", true)? {
            statistics.accuracy_score().into()
        } else if weights.is_some() {
            statistics.accuracy_count().into()
        } else {
            (statistics.accuracy_count() as usize).into()
        });
    }
    if name == "hamming_loss" {
        return Ok(statistics.hamming_loss().into());
    }
    let metric = label_metric(name, options)?;
    if !matches!(options.get("pos_label"), Value::Null) {
        return Err(MetricError::new("pos_label requires class-label vectors"));
    }
    let average = match options.text("average", "micro")? {
        "micro" => Average::Micro,
        "macro" => Average::Macro,
        "weighted" => Average::Weighted,
        "samples" => Average::Samples,
        "none" | "per_class" => Average::PerClass,
        _ => {
            return Err(MetricError::new(
                "multilabel average must be micro, macro, weighted, samples, or none",
            ))
        }
    };
    Ok(score_value(statistics.score(
        metric,
        average,
        options.number("zero_division", 0.0)?,
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indicator_inputs_are_validated_and_dispatch_by_rank() {
        let truth = vec![
            vec![Value::Bool(true), 0_i64.into()],
            vec![0_i64.into(), 1_i64.into()],
        ]
        .into();
        let prediction = vec![
            vec![Value::Bool(true), 1_i64.into()],
            vec![0_i64.into(), 1_i64.into()],
        ]
        .into();
        let per_class = [("average".to_owned(), Value::Text("none".to_owned()))];
        let count = [("normalize".to_owned(), Value::Bool(false))];
        assert_eq!(
            evaluate("f1_score", &truth, &prediction, &Options(&per_class)).unwrap(),
            vec![1.0, 2.0 / 3.0].into()
        );
        assert_eq!(
            evaluate("accuracy_score", &truth, &prediction, &Options(&count)).unwrap(),
            Value::Integer(1)
        );
        assert_eq!(
            evaluate("hamming_loss", &truth, &prediction, &Options(&[])).unwrap(),
            Value::Float(0.25)
        );
        let invalid = vec![vec![0_i64, 1], vec![0, 2]].into();
        assert!(evaluate("hamming_loss", &truth, &invalid, &Options(&[])).is_err());
        assert!(evaluate("balanced_accuracy", &truth, &prediction, &Options(&[])).is_err());
    }
}
