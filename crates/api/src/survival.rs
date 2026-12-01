use crate::{Options, Value};
use rustscore_core::survival::{self, DynamicOptions, Observation};
use rustscore_core::{MetricError, Result};

fn observations(value: &Value) -> Result<Vec<Observation>> {
    value
        .array()?
        .iter()
        .map(|row| {
            let [time, event] = row.array()? else {
                return Err(MetricError::new(
                    "survival observations must be rows of [time, event]",
                ));
            };
            let event = match event.integer()? {
                0 => false,
                1 => true,
                _ => return Err(MetricError::new("survival event must be true/false or 1/0")),
            };
            Ok(Observation {
                time: time.number()?,
                event,
            })
        })
        .collect()
}

fn optional<T>(value: &Value, convert: impl FnOnce(&Value) -> Result<T>) -> Result<Option<T>> {
    match value {
        Value::Null => Ok(None),
        value => convert(value).map(Some),
    }
}

fn censoring_weights(value: &Value) -> Result<Vec<Vec<f64>>> {
    value
        .array()?
        .iter()
        .map(|row| {
            row.array()?
                .iter()
                .map(|value| {
                    // Censored observations at or before the horizon may have no IPCW.
                    // The core discards their contribution regardless of this cell.
                    if matches!(value, Value::Null) {
                        Ok(0.0)
                    } else {
                        value.number()
                    }
                })
                .collect()
        })
        .collect()
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let truth = observations(y_true)?;
    let sample_weights = optional(options.get("sample_weights"), Value::numbers)?;
    let name = name.strip_suffix("_vec").unwrap_or(name);
    match name {
        "concordance_survival" => {
            let predictions: Vec<_> = y_pred
                .array()?
                .iter()
                .map(|value| match value {
                    Value::Float(value) if value.is_infinite() => Ok(*value),
                    value => value.number(),
                })
                .collect::<Result<_>>()?;
            return Ok(survival::concordance_survival(
                &truth,
                &predictions,
                sample_weights.as_deref(),
            )?
            .into());
        }
        "royston_survival" => {
            let predictions = y_pred.numbers()?;
            return Ok(survival::royston_survival(
                &truth,
                &predictions,
                sample_weights.as_deref(),
            )?
            .into());
        }
        _ => {}
    }

    let predictions = y_pred.matrix()?;
    let times = optional(options.get("times"), Value::numbers)?
        .ok_or_else(|| MetricError::new("times are required for dynamic survival metrics"))?;
    let supplied_weights = optional(options.get("censoring_weights"), censoring_weights)?;
    let censoring_truth = optional(options.get("censoring_truth"), observations)?;
    let inputs = DynamicOptions {
        times: &times,
        sample_weights: sample_weights.as_deref(),
        censoring_weights: supplied_weights.as_deref(),
        censoring_truth: censoring_truth.as_deref(),
    };
    Ok(match name {
        "brier_survival" => survival::brier_survival(&truth, &predictions, inputs)?.into(),
        "brier_survival_integrated" => {
            survival::brier_survival_integrated(&truth, &predictions, inputs)?.into()
        }
        "roc_auc_survival" => survival::roc_auc_survival(&truth, &predictions, inputs)?.into(),
        "roc_curve_survival" => survival::roc_curve_survival(&truth, &predictions, inputs)?
            .into_iter()
            .map(|point| {
                vec![
                    point.time,
                    point.threshold,
                    point.sensitivity,
                    point.specificity,
                ]
            })
            .collect::<Vec<_>>()
            .into(),
        _ => return Err(MetricError::new(format!("unknown survival metric: {name}"))),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mixed_boolean_event_rows_and_explicit_censoring_weights() {
        let outcome = Value::from(vec![
            vec![Value::Float(1.0), Value::Bool(true)],
            vec![Value::Float(2.0), Value::Integer(0)],
            vec![Value::Float(3.0), Value::Bool(false)],
        ]);
        let predictions = Value::from(vec![vec![0.2], vec![0.5], vec![0.75]]);
        let opts = [
            ("times".into(), vec![2.0].into()),
            (
                "censoring_weights".into(),
                vec![
                    vec![Value::Float(1.0)],
                    vec![Value::Null],
                    vec![Value::Float(1.0)],
                ]
                .into(),
            ),
        ];
        let score = evaluate("brier_survival", &outcome, &predictions, &Options(&opts)).unwrap();
        assert!((score.array().unwrap()[0].number().unwrap() - 0.1025 / 3.0).abs() < 1e-12);
        assert!(evaluate("brier_survival", &outcome, &predictions, &Options(&[])).is_err());
    }
}
