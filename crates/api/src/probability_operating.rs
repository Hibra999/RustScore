use crate::{Options, Value};
use rustscore_core::{
    classification_torch::{Task, Tensor},
    probability_operating::{self, FixedMetric, Metric, ResultValue},
    probability_torch::{self, Average, Thresholds},
    MetricError, Result,
};

fn split_name(name: &str) -> Option<(&str, &str)> {
    let (task, metric) = name.split_once('_')?;
    if matches!(task, "binary" | "multiclass" | "multilabel")
        && matches!(
            metric,
            "eer"
                | "logauc"
                | "precision_at_fixed_recall"
                | "recall_at_fixed_precision"
                | "sensitivity_at_specificity"
                | "specificity_at_sensitivity"
        )
    {
        Some((task, metric))
    } else {
        None
    }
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
    let mut flat = Vec::new();
    append_targets(value, &shape, &mut flat)?;
    Ok((shape, flat))
}

fn append_targets(value: &Value, shape: &[usize], flat: &mut Vec<i64>) -> Result<()> {
    if let Some((&width, remaining)) = shape.split_first() {
        let items = value.array()?;
        if items.len() != width {
            return Err(MetricError::new("target tensor must be rectangular"));
        }
        for item in items {
            append_targets(item, remaining, flat)?;
        }
    } else {
        flat.push(value.integer()?);
    }
    Ok(())
}

fn range(options: &Options<'_>) -> Result<[f64; 2]> {
    match options.get("fpr_range") {
        Value::Null => Ok([0.001, 0.1]),
        value => {
            let [low, high] = value.array()? else {
                return Err(MetricError::new("fpr_range must contain two values"));
            };
            Ok([low.number()?, high.number()?])
        }
    }
}

fn average(task: Task, metric: Metric, options: &Options<'_>) -> Result<Average> {
    match (task, metric) {
        (Task::Multiclass(_), Metric::EqualErrorRate) => match options.text("average", "none")? {
            "none" => Ok(Average::PerClass),
            "macro" => Ok(Average::Macro),
            "micro" => Ok(Average::Micro),
            _ => Err(MetricError::new(
                "multiclass EER average must be micro, macro, or none",
            )),
        },
        (Task::Multiclass(_) | Task::Multilabel(_), Metric::LogAuc(_)) => match options
            .get("average")
        {
            Value::Null if !options.0.iter().any(|(key, _)| key == "average") => Ok(Average::Macro),
            Value::Null => Ok(Average::PerClass),
            value => match value.text()? {
                "none" => Ok(Average::PerClass),
                "macro" => Ok(Average::Macro),
                _ => Err(MetricError::new("logAUC average must be macro or none")),
            },
        },
        _ => Ok(Average::PerClass),
    }
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let (kind, operation) = split_name(name)
        .ok_or_else(|| MetricError::new("unknown TorchMetrics operating metric"))?;
    let task = match kind {
        "binary" => Task::Binary,
        "multiclass" => Task::Multiclass(options.get("num_classes").usize()?),
        _ => Task::Multilabel(options.get("num_labels").usize()?),
    };
    let metric = match operation {
        "eer" => Metric::EqualErrorRate,
        "logauc" => Metric::LogAuc(range(options)?),
        "precision_at_fixed_recall" => Metric::Fixed(
            FixedMetric::PrecisionAtRecall,
            options.get("min_recall").number()?,
        ),
        "recall_at_fixed_precision" => Metric::Fixed(
            FixedMetric::RecallAtPrecision,
            options.get("min_precision").number()?,
        ),
        "sensitivity_at_specificity" => Metric::Fixed(
            FixedMetric::SensitivityAtSpecificity,
            options.get("min_specificity").number()?,
        ),
        "specificity_at_sensitivity" => Metric::Fixed(
            FixedMetric::SpecificityAtSensitivity,
            options.get("min_sensitivity").number()?,
        ),
        _ => unreachable!("operating metric names were validated"),
    };
    let values;
    let thresholds = match options.get("thresholds") {
        Value::Null => Thresholds::Exact,
        value @ Value::Array(_) => {
            values = value.numbers()?;
            Thresholds::Values(&values)
        }
        value => Thresholds::Linear(value.usize()?),
    };
    let (target_shape, target) = targets(y_true)?;
    let (score_shape, scores) = y_pred.numeric_array()?;
    let settings = probability_torch::Options {
        thresholds,
        ignore_index: match options.get("ignore_index") {
            Value::Null => None,
            value => Some(value.integer()?),
        },
        average: average(task, metric, options)?,
        ..Default::default()
    };
    let result = probability_operating::evaluate(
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
    )?;
    Ok(match result {
        ResultValue::Scalar(value) => value.into(),
        ResultValue::PerClass(values) => values.into(),
        ResultValue::Point(point) => vec![point.score, point.threshold].into(),
        ResultValue::Points(points) => {
            let (values, thresholds): (Vec<_>, Vec<_>) = points
                .into_iter()
                .map(|point| (point.score, point.threshold))
                .unzip();
            vec![values, thresholds].into()
        }
    })
}
