use crate::classification_evaluation::{self, columns, weights};
use crate::{LabelEncoding, Options, Value};
use rustscore_core::evaluate_compat::{self, Loss};
use rustscore_core::{MetricError, Result};
use std::collections::BTreeSet;

pub fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "evaluate_accuracy"
            | "evaluate_precision"
            | "evaluate_recall"
            | "evaluate_f1"
            | "evaluate_matthews_correlation"
            | "evaluate_mae"
            | "evaluate_mse"
            | "evaluate_mape"
            | "evaluate_r_squared"
            | "evaluate_brier_score"
            | "xnli_score"
    )
}

fn explicit<'a>(options: &'a Options<'_>, key: &str) -> Option<&'a Value> {
    options
        .0
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
}

fn width(value: &Value) -> Result<Option<usize>> {
    Ok(match value.array()?.first() {
        Some(Value::Array(row)) => Some(row.len()),
        _ => None,
    })
}

fn integer_grid(value: &Value, width: usize) -> Result<Vec<Vec<i64>>> {
    value
        .array()?
        .iter()
        .map(|row| {
            let row = row.array()?;
            if width == 0 || row.len() != width {
                return Err(MetricError::new(
                    "label matrices must be rectangular and have the same positive column count",
                ));
            }
            row.iter().map(Value::integer).collect()
        })
        .collect()
}

fn label_vector(value: &Value) -> Result<Vec<i64>> {
    columns(value)?.iter().map(Value::integer).collect()
}

fn indicator_grid(value: &Value, width: usize) -> Result<Vec<Vec<i64>>> {
    let grid = integer_grid(value, width)?;
    if grid.iter().flatten().collect::<BTreeSet<_>>().len() > 2 {
        return Err(MetricError::new(
            "indicator matrices require at most two integral values",
        ));
    }
    Ok(grid)
}

fn accuracy(
    truth: &Value,
    predicted: &Value,
    weights: Option<&[f64]>,
    normalize: bool,
) -> Result<f64> {
    if width(truth)?.unwrap_or(1) > 1 || width(predicted)?.unwrap_or(1) > 1 {
        let width = width(truth)?.ok_or_else(|| {
            MetricError::new("multilabel accuracy requires two indicator matrices")
        })?;
        let truth = indicator_grid(truth, width)?;
        let predicted = indicator_grid(predicted, width)?;
        evaluate_compat::accuracy(&truth, &predicted, weights, normalize)
    } else {
        evaluate_compat::accuracy(
            &label_vector(truth)?,
            &label_vector(predicted)?,
            weights,
            normalize,
        )
    }
}

fn prf(name: &str, truth: &Value, predicted: &Value, options: &Options<'_>) -> Result<Value> {
    let index = match name {
        "evaluate_precision" => 0,
        "evaluate_recall" => 1,
        _ => 2,
    };
    let average = explicit(options, "average")
        .cloned()
        .unwrap_or_else(|| Value::Text("binary".into()));
    let positive = match explicit(options, "pos_label") {
        None => Value::Integer(1),
        Some(Value::Null) => Value::Text(String::new()),
        Some(value) => value.clone(),
    };
    let translated = [
        ("average".into(), average),
        ("pos_label".into(), positive),
        ("labels".into(), options.get("labels").clone()),
        ("sample_weight".into(), options.get("sample_weight").clone()),
        ("zero_division".into(), options.get("zero_division").clone()),
    ];
    let mask = |value, width| {
        indicator_grid(value, width).map(|grid| {
            let rows: Vec<_> = grid
                .into_iter()
                .map(|row| {
                    row.into_iter()
                        .map(|label| Value::Bool(label != 0))
                        .collect::<Vec<_>>()
                })
                .collect();
            Value::from(rows)
        })
    };
    let (truth_masks, prediction_masks);
    let (truth, predicted) = match width(truth)?.filter(|&columns| columns > 1) {
        Some(columns) => {
            truth_masks = mask(truth, columns)?;
            prediction_masks = mask(predicted, columns)?;
            (&truth_masks, &prediction_masks)
        }
        None => (truth, predicted),
    };
    let output = classification_evaluation::evaluate(
        "precision_recall_fscore_support",
        truth,
        predicted,
        &Options(&translated),
    )?;
    Ok(match &output.array()?[index] {
        Value::Array(values) if values.len() == 1 => values[0].clone(),
        Value::Array(values) if values.is_empty() => {
            return Err(MetricError::new(
                "an empty label selection has no scalar result",
            ))
        }
        value => value.clone(),
    })
}

fn matthews(
    truth: &Value,
    prediction: &Value,
    weights: Option<&[f64]>,
    options: &Options<'_>,
) -> Result<Value> {
    let Some(columns) = width(truth)? else {
        return Ok(evaluate_compat::matthews_correlation(
            &label_vector(truth)?,
            &label_vector(prediction)?,
            weights,
        )?
        .into());
    };
    let truth = integer_grid(truth, columns)?;
    let prediction = integer_grid(prediction, columns)?;
    let values = (0..columns)
        .map(|column| {
            let truth: Vec<_> = truth.iter().map(|row| row[column]).collect();
            let prediction: Vec<_> = prediction.iter().map(|row| row[column]).collect();
            evaluate_compat::matthews_correlation(&truth, &prediction, weights)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(match options.get("average") {
        Value::Null => values.into(),
        Value::Text(average) if average == "macro" => {
            (values.iter().sum::<f64>() / values.len() as f64).into()
        }
        _ => {
            return Err(MetricError::new(
                "multilabel Matthews average must be null or macro",
            ))
        }
    })
}

fn float32(value: &Value) -> Result<f64> {
    let value = match value {
        Value::Float(value) => *value,
        Value::Bool(value) => f64::from(*value),
        value => value.number()?,
    };
    Ok(f64::from(value as f32))
}

fn regression(
    name: &str,
    truth: &Value,
    prediction: &Value,
    weights: Option<&[f64]>,
    options: &Options<'_>,
) -> Result<Value> {
    let (shape, truth) = truth.numeric_array()?;
    let (pred_shape, prediction) = prediction.numeric_array()?;
    if shape != pred_shape || !matches!(shape.len(), 1 | 2) {
        return Err(MetricError::new(
            "regression inputs must be vectors or matrices of the same shape",
        ));
    }
    if name == "evaluate_r_squared" {
        if shape.len() != 1 {
            return Err(MetricError::new(
                "Evaluate R-squared requires one-dimensional inputs",
            ));
        }
        return evaluate_compat::rounded_r_squared(&truth, &prediction).map(Value::from);
    }
    let quantize = |values: Vec<f64>| {
        values
            .into_iter()
            .map(|value| f64::from(value as f32))
            .collect::<Vec<_>>()
    };
    let outputs = shape.get(1).copied().unwrap_or(1);
    let loss = if name == "evaluate_mae" {
        Loss::Absolute
    } else if name == "evaluate_mape" {
        Loss::Percentage
    } else if options.boolean("squared", true)? {
        Loss::Squared
    } else {
        Loss::RootSquared
    };
    let result = evaluate_compat::per_output_errors(
        &quantize(truth),
        &quantize(prediction),
        outputs,
        weights,
        loss,
    )?;
    aggregate_per_output(result, options.get("multioutput"))
}

fn aggregate_per_output(result: Vec<f64>, multioutput: &Value) -> Result<Value> {
    let outputs = result.len();
    let uniform = |values: &[f64]| (values.iter().sum::<f64>() / outputs as f64).into();
    Ok(match multioutput {
        Value::Null => uniform(&result),
        Value::Text(mode) if mode == "raw_values" => result.into(),
        Value::Text(mode) if mode == "uniform_average" => uniform(&result),
        Value::Array(_) if outputs > 1 => {
            let output_weights = multioutput.numbers()?;
            let denominator = output_weights.iter().sum::<f64>();
            if output_weights.len() != outputs || denominator == 0.0 {
                return Err(MetricError::new(
                    "multioutput weights must match the output count and have a nonzero sum",
                ));
            }
            (result
                .iter()
                .zip(output_weights)
                .map(|(loss, weight)| loss * weight)
                .sum::<f64>()
                / denominator)
                .into()
        }
        _ => {
            return Err(MetricError::new(
                "multioutput must be uniform_average, raw_values, or one weight per output",
            ))
        }
    })
}

fn brier_labels(truth: &Value) -> Result<Vec<Value>> {
    columns(truth)?
        .into_iter()
        .map(|value| match value {
            Value::Text(_) => Ok(value),
            value => {
                let value = Value::Float(float32(&value)?);
                value.integer()?;
                Ok(value)
            }
        })
        .collect()
}

fn brier_binary_truth(truth: &Value, options: &Options<'_>) -> Result<Vec<f64>> {
    let truth = brier_labels(truth)?;
    let encoding = LabelEncoding::new(&[&truth])?;
    let classes: BTreeSet<_> = truth
        .iter()
        .map(|label| encoding.encode(label))
        .collect::<Result<_>>()?;
    if classes.len() > 2 {
        return Err(MetricError::new(
            "binary probabilities require at most two target classes",
        ));
    }
    let default = Value::Integer(1);
    let inferred;
    let event = match explicit(options, "pos_label") {
        None => &default,
        Some(Value::Null) => {
            let labels = truth
                .iter()
                .map(Value::integer)
                .collect::<Result<Vec<_>>>()?;
            inferred = Value::Integer(
                if labels.iter().all(|label| matches!(label, 0 | 1))
                    || labels.iter().all(|label| matches!(label, -1 | 1))
                {
                    1
                } else {
                    labels.into_iter().max().unwrap_or(1)
                },
            );
            &inferred
        }
        Some(event) => event,
    };
    let match_event = |label: &Value| match (label, event) {
        (Value::Text(label), Value::Text(event)) => label == event,
        (Value::Float(label), event) => event.integer().is_ok_and(|event| *label == event as f64),
        _ => false,
    };
    Ok(truth
        .iter()
        .map(|label| f64::from(match_event(label)))
        .collect())
}

fn brier(
    truth: &Value,
    prediction: &Value,
    weights: Option<&[f64]>,
    options: &Options<'_>,
) -> Result<f64> {
    let probability_columns = width(prediction)?.unwrap_or(1);
    let (truth, probability) = if probability_columns == 1 {
        let probabilities = columns(prediction)?
            .iter()
            .map(float32)
            .collect::<Result<Vec<_>>>()?;
        (brier_binary_truth(truth, options)?, probabilities)
    } else {
        let (shape, probabilities) = prediction.numeric_array()?;
        if shape.len() != 2 || shape[1] != probability_columns {
            return Err(MetricError::new(
                "probabilities must be a rectangular matrix",
            ));
        }
        let probabilities = probabilities
            .into_iter()
            .map(|value| f64::from(value as f32))
            .collect();
        let targets = if width(truth)?.unwrap_or(1) > 1 {
            let rows = indicator_grid(truth, probability_columns)?;
            rows.into_iter()
                .flatten()
                .map(|value| f64::from(value as f32))
                .collect()
        } else {
            let values = brier_labels(truth)?;
            let encoding = LabelEncoding::new(&[&values])?;
            let labels: Vec<_> = values
                .iter()
                .map(|label| encoding.encode(label))
                .collect::<Result<_>>()?;
            if labels.iter().collect::<BTreeSet<_>>().len() != probability_columns {
                return Err(MetricError::new(
                    "provide one probability column per observed class",
                ));
            }
            labels
                .into_iter()
                .flat_map(|label| {
                    (0..probability_columns).map(move |column| f64::from(column == label as usize))
                })
                .collect()
        };
        (targets, probabilities)
    };
    if probability.iter().any(|value| !(0.0..=1.0).contains(value)) {
        return Err(MetricError::new("probabilities must be in [0, 1]"));
    }
    let losses = evaluate_compat::per_output_errors(
        &truth,
        &probability,
        probability_columns,
        weights,
        Loss::Squared,
    )?;
    Ok(losses.iter().sum::<f64>() * if probability_columns == 2 { 0.5 } else { 1.0 })
}

pub fn evaluate(
    name: &str,
    truth: &Value,
    prediction: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    if matches!(
        name,
        "evaluate_precision" | "evaluate_recall" | "evaluate_f1"
    ) {
        return prf(name, truth, prediction, options);
    }
    let weights = weights(options)?;
    let weights = weights.as_deref();
    match name {
        "evaluate_accuracy" => accuracy(
            truth,
            prediction,
            weights,
            options.boolean("normalize", true)?,
        )
        .map(Value::from),
        "evaluate_matthews_correlation" => matthews(truth, prediction, weights, options),
        "evaluate_mae" | "evaluate_mse" | "evaluate_mape" | "evaluate_r_squared" => {
            regression(name, truth, prediction, weights, options)
        }
        "evaluate_brier_score" => brier(truth, prediction, weights, options).map(Value::from),
        "xnli_score" => {
            let value = match options.text("task", "default")? {
                "default" => accuracy(truth, prediction, None, true)?,
                "sts-b" => {
                    let truth = truth
                        .array()?
                        .iter()
                        .map(float32)
                        .collect::<Result<Vec<_>>>()?;
                    let prediction = prediction
                        .array()?
                        .iter()
                        .map(float32)
                        .collect::<Result<Vec<_>>>()?;
                    evaluate_compat::accuracy(&truth, &prediction, None, true)?
                }
                _ => return Err(MetricError::new("XNLI task must be default or sts-b")),
            };
            Ok(value.into())
        }
        _ => Err(MetricError::new(format!("unknown Evaluate metric: {name}"))),
    }
}
