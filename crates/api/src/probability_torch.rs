use crate::{Options, Value};
use rustscore_core::{
    classification_torch::{Task, Tensor},
    probability_torch::{self, Average, CalibrationNorm, Curve, Metric, Output, Thresholds},
    MetricError, Result,
};

fn split_name(name: &str) -> Option<(&str, Metric)> {
    let (task, metric) = name.split_once('_')?;
    if !matches!(task, "binary" | "multiclass" | "multilabel") {
        return None;
    }
    let metric = match metric {
        "auroc" => Metric::Auroc,
        "average_precision" => Metric::AveragePrecision,
        "roc" => Metric::Roc,
        "precision_recall_curve" => Metric::PrecisionRecall,
        "calibration_error" if task != "multilabel" => Metric::Calibration,
        _ => return None,
    };
    Some((task, metric))
}

pub fn supports_name(name: &str) -> bool {
    split_name(name).is_some()
}

fn targets(value: &Value) -> Result<(Vec<usize>, Vec<i64>)> {
    let mut shape = Vec::new();
    let mut first = value;
    while let Value::Array(items) = first {
        shape.push(items.len());
        first = items
            .first()
            .ok_or_else(|| MetricError::new("target axes must be nonempty"))?;
    }
    let mut values = Vec::new();
    append_targets(value, &shape, &mut values)?;
    Ok((shape, values))
}

fn append_targets(value: &Value, shape: &[usize], output: &mut Vec<i64>) -> Result<()> {
    if let Some((&width, remaining)) = shape.split_first() {
        let values = value.array()?;
        if values.len() != width {
            return Err(MetricError::new("target tensor must be rectangular"));
        }
        for value in values {
            append_targets(value, remaining, output)?;
        }
    } else {
        output.push(value.integer()?);
    }
    Ok(())
}

fn average(task: Task, metric: Metric, options: &Options<'_>) -> Result<Average> {
    if matches!(task, Task::Binary) || metric == Metric::Calibration {
        return Ok(Average::PerClass);
    }
    let curve = matches!(metric, Metric::Roc | Metric::PrecisionRecall);
    let average_value = options.get("average");
    let chosen = match average_value {
        Value::Null if !curve && !options.0.iter().any(|(key, _)| key == "average") => {
            Average::Macro
        }
        Value::Null => Average::PerClass,
        value => match value.text()? {
            "micro" => Average::Micro,
            "macro" => Average::Macro,
            "weighted" => Average::Weighted,
            "none" => Average::PerClass,
            _ => return Err(MetricError::new("invalid average")),
        },
    };
    let allowed = match (task, curve) {
        (Task::Multiclass(_), true) => chosen != Average::Weighted,
        (Task::Multiclass(_), false) => chosen != Average::Micro,
        (Task::Multilabel(_), true) => chosen == Average::PerClass,
        _ => true,
    };
    if !allowed {
        return Err(MetricError::new(
            "average is unavailable for this task and metric",
        ));
    }
    Ok(chosen)
}

fn result(output: Output) -> Value {
    match output {
        Output::Scalar(value) => value.into(),
        Output::PerClass(values) => values.into(),
        Output::Curve(Curve {
            first,
            second,
            thresholds,
        }) => vec![first, second, thresholds].into(),
        Output::Curves {
            individual,
            shared_thresholds,
        } => {
            let (mut first, mut second, mut thresholds) = (Vec::new(), Vec::new(), Vec::new());
            for curve in individual {
                first.push(curve.first);
                second.push(curve.second);
                thresholds.push(curve.thresholds);
            }
            let thresholds = if shared_thresholds {
                thresholds.into_iter().next().unwrap_or_default().into()
            } else {
                thresholds.into()
            };
            Value::Array(vec![first.into(), second.into(), thresholds])
        }
    }
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let (kind, metric) = split_name(name)
        .ok_or_else(|| MetricError::new("unknown TorchMetrics probability metric"))?;
    let task = match kind {
        "binary" => Task::Binary,
        "multiclass" => Task::Multiclass(options.get("num_classes").usize()?),
        _ => Task::Multilabel(options.get("num_labels").usize()?),
    };
    let (target_shape, target) = targets(y_true)?;
    let (score_shape, scores) = y_pred.numeric_array()?;
    let threshold_values;
    let thresholds = match options.get("thresholds") {
        Value::Null => Thresholds::Exact,
        value @ Value::Array(_) => {
            threshold_values = value.numbers()?;
            Thresholds::Values(&threshold_values)
        }
        value => Thresholds::Linear(value.usize()?),
    };
    let settings = probability_torch::Options {
        thresholds,
        average: average(task, metric, options)?,
        ignore_index: match options.get("ignore_index") {
            Value::Null => None,
            value => Some(value.integer()?),
        },
        max_fpr: match options.get("max_fpr") {
            Value::Null => None,
            value => Some(value.number()?),
        },
        n_bins: options.usize("n_bins", 15)?,
        norm: match options.text("norm", "l1")? {
            "l1" => CalibrationNorm::L1,
            "l2" => CalibrationNorm::L2,
            "max" => CalibrationNorm::Max,
            _ => return Err(MetricError::new("norm must be l1, l2, or max")),
        },
    };
    probability_torch::evaluate(
        task,
        metric,
        Tensor {
            shape: &target_shape,
            data: &target,
        },
        Tensor {
            shape: &score_shape,
            data: &scores,
        },
        settings,
    )
    .map(result)
}
