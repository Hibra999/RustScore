use crate::{LabelEncoding, Options, Value};
use rustscore_core::classification::KappaWeights;
use rustscore_core::classification_evaluation::sklearn::{self, Normalize};
use rustscore_core::classification_evaluation::TargetPairs;
use rustscore_core::classification_rates::{classification_rate, Estimator, Rate, RateOptions};
use rustscore_core::{MetricError, Result};
use std::collections::BTreeMap;

fn metric(name: &str) -> Option<Rate> {
    Some(match name {
        "detection_prevalence" => Rate::DetectionPrevalence,
        "detection_rate" => Rate::DetectionRate,
        "miss_rate" => Rate::MissRate,
        "fall_out" => Rate::FallOut,
        "npv" => Rate::Npv,
        "ppv" => Rate::Ppv,
        "j_index" => Rate::JIndex,
        "markedness" => Rate::Markedness,
        "sens" => Rate::Sensitivity,
        "spec" => Rate::Specificity,
        "roc_dist" => Rate::RocDistance,
        "sedi" => Rate::Sedi,
        "yardstick_f_meas" => Rate::FMeasure { beta: 1.0 },
        "yardstick_precision" => Rate::Precision,
        "yardstick_recall" => Rate::Sensitivity,
        "yardstick_bal_accuracy" => Rate::BalancedAccuracy,
        "yardstick_accuracy" => Rate::Accuracy,
        "yardstick_mcc" => Rate::Matthews,
        _ => return None,
    })
}

pub fn supports_name(name: &str) -> bool {
    metric(name).is_some() || matches!(name, "yardstick_conf_mat" | "yardstick_kap")
}

fn missing(value: &Value) -> bool {
    matches!(value, Value::Null) || matches!(value, Value::Float(x) if x.is_nan())
}

fn parse_options(options: &Options<'_>) -> Result<RateOptions> {
    let estimator = match options.get("estimator") {
        Value::Null => Estimator::Auto,
        value => match value.text()? {
            "binary" => Estimator::Binary,
            "macro" => Estimator::Macro,
            "micro" => Estimator::Micro,
            "macro_weighted" => Estimator::MacroWeighted,
            _ => {
                return Err(MetricError::new(
                    "estimator must be binary, macro, micro, or macro_weighted",
                ))
            }
        },
    };
    let event_is_second = match options.text("event_level", "first")? {
        "first" => false,
        "second" => true,
        _ => return Err(MetricError::new("event_level must be first or second")),
    };
    let prevalence = match options.get("prevalence") {
        Value::Null => None,
        value => {
            let value = value.number()?;
            if !(0.0..=1.0).contains(&value) {
                return Err(MetricError::new("prevalence must be in [0, 1]"));
            }
            Some(value)
        }
    };
    Ok(RateOptions {
        estimator,
        event_is_second,
        prevalence,
    })
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let metric = if name == "yardstick_f_meas" {
        let beta = options.number("beta", 1.0)?;
        if beta < 0.0 {
            return Err(MetricError::new("beta must be nonnegative"));
        }
        Some(Rate::FMeasure { beta })
    } else {
        metric(name)
    };
    let truth = y_true.array()?;
    let prediction = y_pred.array()?;
    let weights = match options.get("case_weights") {
        Value::Null => None,
        Value::Array(values) => Some(values.as_slice()),
        value => Some(std::slice::from_ref(value)),
    };
    if truth.len() != prediction.len()
        || weights.is_some_and(|weights| weights.len() != truth.len())
    {
        return Err(MetricError::new(
            "labels and case weights must have the same length",
        ));
    }
    let settings = parse_options(options)?;
    let na_rm = options.boolean("na_rm", true)?;
    let observed: Vec<_> = truth
        .iter()
        .chain(prediction)
        .filter(|value| !missing(value))
        .cloned()
        .collect();
    let supplied = match options.get("labels") {
        Value::Null => &[][..],
        value => value.array()?,
    };
    let encoding = LabelEncoding::new(&[&observed, supplied])?;
    let mut positions = BTreeMap::new();
    if matches!(options.get("labels"), Value::Null) {
        for value in &observed {
            let id = encoding.encode(value)?;
            positions.insert(id, id as usize);
        }
    } else {
        for (position, value) in supplied.iter().enumerate() {
            let id = encoding.encode(value)?;
            if positions.insert(id, position).is_some() {
                return Err(MetricError::new("labels must have distinct class levels"));
            }
        }
        for value in &observed {
            if !positions.contains_key(&encoding.encode(value)?) {
                return Err(MetricError::new("labels must contain all observed classes"));
            }
        }
    }
    let count = positions.len();
    if count < 2 || (matches!(settings.estimator, Estimator::Binary) && count != 2) {
        return Err(MetricError::new(
            "classification rates require two or more classes and binary rates require exactly two",
        ));
    }
    let (mut actual, mut predicted, mut case_weights) = (Vec::new(), Vec::new(), Vec::new());
    for (index, (a, b)) in truth.iter().zip(prediction).enumerate() {
        let weight = weights.map_or(&Value::Integer(1), |weights| &weights[index]);
        if missing(a) || missing(b) || missing(weight) {
            if !na_rm {
                return Ok(f64::NAN.into());
            }
            continue;
        }
        actual.push(positions[&encoding.encode(a)?]);
        predicted.push(positions[&encoding.encode(b)?]);
        if weights.is_some() {
            case_weights.push(weight.number()?);
        }
    }
    if weights.is_some() && case_weights.iter().any(|&weight| weight < 0.0) {
        return Err(MetricError::new("case weights must be nonnegative"));
    }
    if metric.is_none() {
        let mut labels = vec![Value::Null; count];
        for (&id, &position) in &positions {
            labels[position] = encoding.decode(id);
        }
        return table_metric(
            name,
            &actual,
            &predicted,
            labels,
            weights.map(|_| case_weights.as_slice()),
            options,
        );
    }
    classification_rate(
        metric.expect("classification rate"),
        &actual,
        &predicted,
        count,
        weights.map(|_| case_weights.as_slice()),
        settings,
    )
    .map(Value::from)
}

fn table_metric(
    name: &str,
    actual: &[usize],
    predicted: &[usize],
    labels: Vec<Value>,
    weights: Option<&[f64]>,
    options: &Options<'_>,
) -> Result<Value> {
    let actual: Vec<_> = actual.iter().map(|&id| id as i64).collect();
    let predicted: Vec<_> = predicted.iter().map(|&id| id as i64).collect();
    let order: Vec<_> = (0..labels.len() as i64).collect();
    let empty = actual.is_empty() || weights.is_some_and(|values| values.iter().all(|&w| w == 0.0));
    if name == "yardstick_kap" {
        let weighting = match options.text("weighting", "none")? {
            "none" => KappaWeights::Unweighted,
            "linear" => KappaWeights::Linear,
            "quadratic" => KappaWeights::Quadratic,
            _ => {
                return Err(MetricError::new(
                    "weighting must be none, linear, or quadratic",
                ))
            }
        };
        if empty {
            return Ok(f64::NAN.into());
        }
        return sklearn::cohen_kappa(
            TargetPairs::Labels(&actual, &predicted),
            Some(&order),
            weights,
            weighting,
            f64::NAN,
        )
        .map(Value::from);
    }
    if name != "yardstick_conf_mat" {
        return Err(MetricError::new("unknown classification rate"));
    }
    // Seed a cell to preserve the requested factor levels when the table has no mass.
    let (pairs, weights) = if empty {
        (TargetPairs::Labels(&[0], &[0]), None)
    } else {
        // Yardstick tables have prediction rows and reference columns.
        (TargetPairs::Labels(&predicted, &actual), weights)
    };
    let mut matrix = sklearn::confusion_matrix(pairs, Some(&order), weights, Normalize::None)?;
    if empty {
        matrix[0][0] = 0.0;
    }
    Ok(Value::Array(vec![Value::Array(labels), matrix.into()]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yardstick_confusion_table_keeps_unobserved_levels() {
        let labels = vec![Value::Integer(1), Value::Integer(0)];
        for (actual, predicted, weights) in [
            (&[][..], &[][..], None),
            (&[1, 0][..], &[0, 1][..], Some(&[0.0, 0.0][..])),
        ] {
            let table = table_metric(
                "yardstick_conf_mat",
                actual,
                predicted,
                labels.clone(),
                weights,
                &Options(&[]),
            )
            .unwrap();
            let rows = table.array().unwrap();
            assert_eq!(rows[0], Value::Array(labels.clone()));
            assert_eq!(rows[1].numeric_array().unwrap(), (vec![2, 2], vec![0.0; 4]));
        }
    }
}
