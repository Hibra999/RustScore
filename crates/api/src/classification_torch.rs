use crate::{Options, Value};
use rustscore_core::{
    classification_torch::{self, Average, Metric, Predictions, Task, Tensor},
    MetricError, Result,
};

fn split_name(name: &str) -> Option<(&str, Metric)> {
    let (task, metric) = name.split_once('_')?;
    if !matches!(task, "binary" | "multiclass" | "multilabel") {
        return None;
    }
    let metric = match metric {
        "accuracy" => Metric::Accuracy,
        "f1_score" | "fbeta_score" => Metric::Fbeta,
        "precision" => Metric::Precision,
        "recall" => Metric::Recall,
        "specificity" => Metric::Specificity,
        "hamming_distance" => Metric::Hamming,
        "jaccard_index" => Metric::Jaccard,
        "exact_match" if task != "binary" => Metric::ExactMatch,
        _ => return None,
    };
    Some((task, metric))
}

pub fn supports_name(name: &str) -> bool {
    split_name(name).is_some()
}

fn leaves(value: &Value) -> Result<(Vec<usize>, Vec<&Value>)> {
    let mut shape = Vec::new();
    let mut first = value;
    while let Value::Array(values) = first {
        shape.push(values.len());
        first = values
            .first()
            .ok_or_else(|| MetricError::new("tensor axes must be nonempty"))?;
    }
    let mut values = Vec::new();
    collect_leaves(value, &shape, &mut values)?;
    Ok((shape, values))
}

fn collect_leaves<'a>(
    value: &'a Value,
    shape: &[usize],
    output: &mut Vec<&'a Value>,
) -> Result<()> {
    if let Some((&size, tail)) = shape.split_first() {
        let items = value.array()?;
        if items.len() != size {
            return Err(MetricError::new("tensors must be rectangular"));
        }
        for item in items {
            collect_leaves(item, tail, output)?;
        }
    } else {
        output.push(value);
    }
    Ok(())
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let (kind, metric) = split_name(name)
        .ok_or_else(|| MetricError::new("unknown TorchMetrics classification metric"))?;
    let (target_shape, target) = leaves(y_true)?;
    let target: Vec<_> = target
        .iter()
        .map(|value| value.integer())
        .collect::<Result<_>>()?;
    let (pred_shape, pred) = leaves(y_pred)?;
    let average = match options.get("average") {
        Value::Null if options.0.iter().any(|(name, _)| name == "average") => Average::PerClass,
        Value::Null => Average::Macro,
        value => match value.text()? {
            "micro" => Average::Micro,
            "macro" => Average::Macro,
            "weighted" => Average::Weighted,
            "none" => Average::PerClass,
            _ => {
                return Err(MetricError::new(
                    "average must be micro, macro, weighted, or none",
                ))
            }
        },
    };
    let samplewise = match options.text("multidim_average", "global")? {
        "global" => false,
        "samplewise" => true,
        _ => {
            return Err(MetricError::new(
                "multidim_average must be global or samplewise",
            ))
        }
    };
    let ignore_index = match options.get("ignore_index") {
        Value::Null => None,
        value => Some(value.integer()?),
    };
    let settings = classification_torch::Options {
        average,
        samplewise,
        ignore_index,
        threshold: options.number("threshold", 0.5)?,
        beta: if name.ends_with("_fbeta_score") {
            options.get("beta").number()?
        } else {
            1.0
        },
        top_k: options.usize("top_k", 1)?,
        zero_division: options.number("zero_division", 0.0)?,
    };
    let scores = if kind == "multiclass" {
        pred_shape.len() > target_shape.len()
    } else {
        pred.iter().any(|value| matches!(value, Value::Float(_)))
    };
    let pred_scores;
    let pred_labels;
    let predictions = if scores {
        pred_scores = pred
            .into_iter()
            .map(|value| match value {
                Value::Bool(logical) => Ok(f64::from(*logical)),
                value => value.number(),
            })
            .collect::<Result<Vec<_>>>()?;
        Predictions::Scores(Tensor {
            shape: &pred_shape,
            data: &pred_scores,
        })
    } else {
        pred_labels = pred
            .into_iter()
            .map(Value::integer)
            .collect::<Result<Vec<_>>>()?;
        Predictions::Labels(Tensor {
            shape: &pred_shape,
            data: &pred_labels,
        })
    };
    let task = match kind {
        "binary" => Task::Binary,
        "multilabel" => Task::Multilabel(options.get("num_labels").usize()?),
        _ => {
            let classes = match options.get("num_classes") {
                Value::Null
                    if metric == Metric::Accuracy
                        && average == Average::Micro
                        && settings.top_k == 1 =>
                {
                    if let Predictions::Labels(labels) = predictions {
                        target
                            .iter()
                            .zip(labels.data)
                            .filter(|(truth, _)| Some(**truth) != ignore_index)
                            .flat_map(|(truth, predicted)| [*truth, *predicted])
                            .filter_map(|value| usize::try_from(value).ok())
                            .max()
                            .unwrap_or(0)
                            .saturating_add(1)
                            .max(2)
                    } else {
                        pred_shape.get(1).copied().unwrap_or(0)
                    }
                }
                Value::Null => {
                    return Err(MetricError::new(
                        "num_classes is required for this multiclass metric",
                    ))
                }
                value => value.usize()?,
            };
            Task::Multiclass(classes)
        }
    };
    let target = Tensor {
        shape: &target_shape,
        data: &target,
    };
    Ok(
        match classification_torch::evaluate(task, metric, target, predictions, settings)? {
            classification_torch::Value::Scalar(value) => value.into(),
            classification_torch::Value::Vector(values) => values.into(),
            classification_torch::Value::Matrix(values) => values.into(),
        },
    )
}
