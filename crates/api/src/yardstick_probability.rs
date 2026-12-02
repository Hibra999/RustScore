use crate::{classification_rates, LabelEncoding, Options, Value};
use rustscore_core::yardstick_curves::{self, Area, Curve, Estimator};
use rustscore_core::yardstick_probability::{gain_or_lift, probability_loss, ProbabilityLoss};
use rustscore_core::{MetricError, Result};
use std::collections::BTreeMap;

pub fn supports_name(name: &str) -> bool {
    matches!(
        canonical_name(name),
        "classification_cost"
            | "ranked_prob_score"
            | "brier_class"
            | "mn_log_loss"
            | "gain_curve"
            | "lift_curve"
            | "roc_dist"
            | "yardstick_roc_auc"
            | "yardstick_roc_curve"
            | "yardstick_pr_auc"
            | "yardstick_pr_curve"
            | "yardstick_average_precision"
            | "roc_aunu"
            | "roc_aunp"
            | "gain_capture"
    )
}

fn canonical_name(name: &str) -> &str {
    match name.strip_suffix("_vec").unwrap_or(name) {
        "roc_auc" => "yardstick_roc_auc",
        "pr_auc" => "yardstick_pr_auc",
        "pr_curve" => "yardstick_pr_curve",
        "average_precision" => "yardstick_average_precision",
        name => name,
    }
}

fn event_position(options: &Options<'_>) -> Result<usize> {
    match options.text("event_level", "first")? {
        "first" => Ok(0),
        "second" => Ok(1),
        _ => Err(MetricError::new("event_level must be first or second")),
    }
}

fn missing(value: &Value) -> bool {
    matches!(value, Value::Null) || matches!(value, Value::Float(value) if value.is_nan())
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let name = canonical_name(name);
    if name == "roc_dist" {
        return classification_rates::evaluate(name, y_true, y_pred, options);
    }
    let truth = y_true.array()?;
    let estimates = y_pred.array()?;
    let weights = match options.get("case_weights") {
        Value::Null => None,
        Value::Array(values) => Some(values.as_slice()),
        value => Some(std::slice::from_ref(value)),
    };
    if truth.len() != estimates.len() || weights.is_some_and(|weights| weights.len() != truth.len())
    {
        return Err(MetricError::new(
            "targets, estimates, and case weights must align by observation",
        ));
    }
    let declared = match options.get("labels") {
        Value::Null => &[][..],
        value => value.array()?,
    };
    let observed = truth
        .iter()
        .filter(|value| !missing(value))
        .cloned()
        .collect::<Vec<_>>();
    let encoder = LabelEncoding::new(&[declared, &observed])?;
    let mut positions = BTreeMap::new();
    if matches!(options.get("labels"), Value::Null) {
        for value in &observed {
            let id = encoder.encode(value)?;
            positions.insert(id, id as usize);
        }
    } else {
        for (position, label) in declared.iter().enumerate() {
            if positions.insert(encoder.encode(label)?, position).is_some() {
                return Err(MetricError::new(
                    "labels must contain distinct class levels",
                ));
            }
        }
        for value in &observed {
            if !positions.contains_key(&encoder.encode(value)?) {
                return Err(MetricError::new(
                    "labels must contain all observed target classes",
                ));
            }
        }
    }
    let classes = positions.len();
    let matrix = estimates
        .iter()
        .find(|value| !missing(value))
        .map_or(classes > 2 || name == "ranked_prob_score", |value| {
            matches!(value, Value::Array(_))
        });
    if classes < 2 || (!matrix && (classes != 2 || name == "ranked_prob_score")) {
        return Err(MetricError::new(
            "provide a score column per class. A vector is valid for binary events",
        ));
    }
    let event = if matrix { 0 } else { event_position(options)? };
    let na_rm = options.boolean("na_rm", true)?;
    let curve = matches!(
        name,
        "gain_curve" | "lift_curve" | "yardstick_roc_curve" | "yardstick_pr_curve"
    );
    let (mut labels, mut rows, mut case_weights) = (Vec::new(), Vec::new(), Vec::new());
    for (index, (truth, estimate)) in truth.iter().zip(estimates).enumerate() {
        let weight = weights.map_or(&Value::Integer(1), |weights| &weights[index]);
        let mut has_missing = missing(truth) || missing(estimate) || missing(weight);
        if !missing(estimate) && matrix {
            let row = estimate.array()?;
            if row.len() != classes {
                return Err(MetricError::new(
                    "each estimate row must have one column per class",
                ));
            }
            has_missing |= row.iter().any(missing);
        }
        if has_missing {
            if !na_rm {
                return if curve {
                    Err(MetricError::new(
                        "cannot calculate a curve with missing values when na_rm is false",
                    ))
                } else {
                    Ok(f64::NAN.into())
                };
            }
            continue;
        }
        labels.push(positions[&encoder.encode(truth)?]);
        if matrix {
            rows.push(estimate.numbers()?);
        } else {
            let score = estimate.number()?;
            rows.push(if event == 0 {
                vec![score, 1.0 - score]
            } else {
                vec![1.0 - score, score]
            });
        }
        if weights.is_some() {
            case_weights.push(weight.number()?);
        }
    }
    let case_weights = weights.map(|_| case_weights.as_slice());
    if curve {
        let thresholds = if name == "yardstick_roc_curve" {
            match options.get("thresholds") {
                Value::Null => None,
                value @ Value::Array(_) => Some(value.numbers()?),
                value => Some(vec![value.number()?]),
            }
        } else {
            None
        };
        let run = |column| {
            let targets = labels
                .iter()
                .map(|target| *target == column)
                .collect::<Vec<_>>();
            let scores = rows.iter().map(|row| row[column]).collect::<Vec<_>>();
            match name {
                "yardstick_roc_curve" => yardstick_curves::curve(
                    Curve::Roc,
                    &targets,
                    &scores,
                    case_weights,
                    thresholds.as_deref(),
                ),
                "yardstick_pr_curve" => yardstick_curves::curve(
                    Curve::PrecisionRecall,
                    &targets,
                    &scores,
                    case_weights,
                    None,
                ),
                _ => gain_or_lift(&targets, &scores, case_weights, name == "lift_curve"),
            }
            .map(Value::from)
        };
        return if matrix {
            (0..classes)
                .map(run)
                .collect::<Result<Vec<_>>>()
                .map(Value::from)
        } else {
            run(event)
        };
    }
    let area = match name {
        "yardstick_roc_auc" | "roc_aunu" | "roc_aunp" => Some(Area::Roc),
        "yardstick_pr_auc" => Some(Area::PrecisionRecall),
        "yardstick_average_precision" => Some(Area::AveragePrecision),
        "gain_capture" => Some(Area::GainCapture),
        _ => None,
    };
    if let Some(area) = area {
        let estimator = match name {
            "roc_aunu" => Estimator::Macro,
            "roc_aunp" => Estimator::MacroWeighted,
            _ => match options.get("estimator") {
                Value::Null if classes == 2 => Estimator::Binary(event_position(options)?),
                Value::Null if area == Area::Roc && case_weights.is_none() => Estimator::HandTill,
                Value::Null => Estimator::Macro,
                value => match value.text()? {
                    "binary" => Estimator::Binary(event_position(options)?),
                    "macro" => Estimator::Macro,
                    "macro_weighted" => Estimator::MacroWeighted,
                    "hand_till" if area == Area::Roc => Estimator::HandTill,
                    _ => {
                        return Err(MetricError::new(
                            "invalid estimator for the requested probability metric",
                        ))
                    }
                },
            },
        };
        if !matrix && !matches!(estimator, Estimator::Binary(_)) {
            return Err(MetricError::new(
                "nonbinary estimators require a score matrix",
            ));
        }
        return yardstick_curves::area(area, estimator, &labels, &rows, classes, case_weights)
            .map(Value::from);
    }
    let costs;
    let metric = match name {
        "brier_class" => ProbabilityLoss::Brier,
        "ranked_prob_score" => ProbabilityLoss::Ranked,
        "mn_log_loss" => ProbabilityLoss::Log {
            sum: options.boolean("sum", false)?,
        },
        "classification_cost" => {
            costs = match options.get("costs") {
                Value::Null => None,
                value => Some(value.matrix()?),
            };
            ProbabilityLoss::Cost {
                costs: costs.as_deref(),
            }
        }
        _ => {
            return Err(MetricError::new(format!(
                "unknown yardstick probability metric: {name}"
            )))
        }
    };
    probability_loss(metric, &labels, &rows, classes, case_weights).map(Value::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn levels(names: &[&str]) -> Value {
        names
            .iter()
            .map(|name| Value::Text((*name).to_owned()))
            .collect::<Vec<_>>()
            .into()
    }

    #[test]
    fn yardstick_roc_switches_default_estimator_when_weighted() {
        let truth = levels(&["z", "m", "a", "z", "m"]);
        let pred = vec![
            vec![0.7, 0.2, 0.1],
            vec![0.1, 0.1, 0.8],
            vec![0.2, 0.5, 0.3],
            vec![0.4, 0.3, 0.3],
            vec![0.2, 0.6, 0.2],
        ]
        .into();
        let labels = ("labels".into(), levels(&["z", "a", "m"]));
        let raw = evaluate(
            "roc_auc_vec",
            &truth,
            &pred,
            &Options(std::slice::from_ref(&labels)),
        )
        .unwrap()
        .number()
        .unwrap();
        assert!((raw - 0.791666666666667).abs() < 1e-12);
        let options = [
            labels,
            ("case_weights".into(), vec![2., 1., 3., 0., 4.].into()),
        ];
        let weighted = evaluate("yardstick_roc_auc", &truth, &pred, &Options(&options))
            .unwrap()
            .number()
            .unwrap();
        let aunu = evaluate("roc_aunu", &truth, &pred, &Options(&options))
            .unwrap()
            .number()
            .unwrap();
        assert_eq!(weighted, aunu);
        assert!((weighted - 0.64952380952381).abs() < 1e-12);
        let curves = evaluate("yardstick_roc_curve", &truth, &pred, &Options(&options)).unwrap();
        let classes = curves.array().unwrap();
        assert_eq!(classes.len(), 3);
        let first = classes[0].array().unwrap()[0].array().unwrap();
        assert!(matches!(first.first(), Some(Value::Float(value)) if *value == f64::NEG_INFINITY));
        assert_eq!(first[1].number().unwrap(), 0.1);
    }

    #[test]
    fn yardstick_class_order_missing_values_and_case_weights() {
        let truth = levels(&["z", "a", "z", "a", "a", "z"]);
        let pred = vec![1., 0., 0.9, 0.2, 0.6, 0.6].into();
        let weights = vec![2., 1., 1., 3., 2., 0.].into();
        let args = [
            ("labels".into(), levels(&["z", "a"])),
            ("case_weights".into(), weights),
            ("event_level".into(), Value::Text("second".into())),
        ];
        let options = Options(&args);
        let loss = evaluate("mn_log_loss_vec", &truth, &pred, &options)
            .unwrap()
            .number()
            .unwrap();
        assert!((loss - 12.9203900272422).abs() < 1e-12);
        let lift = evaluate("lift_curve", &truth, &pred, &options).unwrap();
        assert_eq!(
            lift.array().unwrap()[0].numbers().unwrap(),
            [0., 2., 3., 5., 8., 9.]
        );

        let missing = vec![
            1.0.into(),
            Value::Null,
            0.9.into(),
            0.2.into(),
            0.6.into(),
            0.6.into(),
        ]
        .into();
        let gain = evaluate("gain_curve", &truth, &missing, &options)
            .unwrap()
            .matrix()
            .unwrap();
        assert_eq!(gain[0], [0., 2., 3., 5., 8.]);
        let mut propagate = args.to_vec();
        propagate.push(("na_rm".into(), Value::Bool(false)));
        assert!(
            matches!(evaluate("brier_class", &truth, &missing, &Options(&propagate)).unwrap(), Value::Float(value) if value.is_nan())
        );
        assert!(evaluate("gain_curve", &truth, &missing, &Options(&propagate)).is_err());
    }

    #[test]
    fn roc_distance_averages_per_class_distances() {
        let truth = levels(&["z", "m", "a", "z", "m"]);
        let pred = levels(&["a", "m", "m", "z", "z"]);
        let args = [
            ("labels".into(), levels(&["z", "a", "m"])),
            ("case_weights".into(), vec![2., 1., 3., 0., 4.].into()),
            ("estimator".into(), Value::Text("macro_weighted".into())),
        ];
        let distance = evaluate("roc_dist", &truth, &pred, &Options(&args))
            .unwrap()
            .number()
            .unwrap();
        assert!((distance - 1.03561150729057).abs() < 1e-12);
    }
}
