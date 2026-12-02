use super::{evaluate as concrete_metric, leaves};
use crate::{Options, Value};
use rustscore_core::{
    classification_torch::Tensor,
    probability_torch::hinge::{self, Loss, MulticlassMode},
    MetricError, Result,
};

fn generic_metric(name: &str) -> Option<&str> {
    let metric = name.strip_prefix("torch_")?;
    matches!(
        metric,
        "accuracy"
            | "f1_score"
            | "fbeta_score"
            | "precision"
            | "recall"
            | "specificity"
            | "hamming_distance"
            | "jaccard_index"
            | "exact_match"
    )
    .then_some(metric)
}

pub(super) fn supports_name(name: &str) -> bool {
    generic_metric(name).is_some()
        || matches!(
            name,
            "binary_hinge_loss" | "multiclass_hinge_loss" | "torch_hinge_loss"
        )
}

fn evaluate_hinge(
    name: &str,
    target: &Value,
    prediction: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let task = match name {
        "binary_hinge_loss" => "binary",
        "multiclass_hinge_loss" => "multiclass",
        _ => options.get("task").text()?,
    };
    let task = task.to_ascii_lowercase();
    let validate = options.boolean("validate_args", name == "torch_hinge_loss")?;
    let (shape, truth) = leaves(target)?;
    let truth = truth
        .iter()
        .map(|value| value.integer())
        .collect::<Result<Vec<_>>>()?;
    let (score_shape, scores) = leaves(prediction)?;
    let scores = scores
        .iter()
        .map(|value| match value {
            Value::Float(score) => Ok(*score),
            value => value.number(),
        })
        .collect::<Result<Vec<_>>>()?;
    let flatten = task == "binary" && !validate;
    let target_size = [truth.len()];
    let score_size = [scores.len()];
    let target = Tensor {
        shape: if flatten { &target_size } else { &shape },
        data: &truth,
    };
    let scores = Tensor {
        shape: if flatten { &score_size } else { &score_shape },
        data: &scores,
    };
    let squared = options.boolean("squared", false)?;
    let ignore_index = match options.get("ignore_index") {
        Value::Null => None,
        value => Some(value.integer()?),
    };
    match task.as_str() {
        "binary" => {
            hinge::binary_hinge_loss(target, scores, squared, ignore_index).map(Value::from)
        }
        "multiclass" => {
            let classes = options.get("num_classes").usize()?;
            let mode = match options.text("multiclass_mode", "crammer-singer")? {
                "crammer-singer" => MulticlassMode::CrammerSinger,
                "one-vs-all" => MulticlassMode::OneVsAll,
                _ => {
                    return Err(MetricError::new(
                        "multiclass_mode must be crammer-singer or one-vs-all",
                    ))
                }
            };
            Ok(
                match hinge::multiclass_hinge_loss(
                    target,
                    scores,
                    classes,
                    mode,
                    squared,
                    ignore_index,
                )? {
                    Loss::Scalar(value) => value.into(),
                    Loss::PerClass(values) => values.into(),
                },
            )
        }
        _ => Err(MetricError::new("hinge task must be binary or multiclass")),
    }
}

pub(super) fn evaluate(
    name: &str,
    target: &Value,
    prediction: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let Some(metric) = generic_metric(name) else {
        return evaluate_hinge(name, target, prediction, options);
    };

    let task = options.get("task").text()?.to_ascii_lowercase();
    match task.as_str() {
        "binary" if metric != "exact_match" => {}
        "multiclass" => {
            options.get("num_classes").usize()?;
        }
        "multilabel" => {
            options.get("num_labels").usize()?;
        }
        _ => {
            return Err(MetricError::new(
                "task is unavailable for this classification metric",
            ))
        }
    }
    options.boolean("validate_args", true)?;
    let aggregate = task != "binary" && metric != "exact_match";
    let use_top_k = task == "multiclass" && !matches!(metric, "jaccard_index" | "exact_match");
    let has = |key| options.0.iter().any(|(name, _)| name == key);
    if use_top_k && has("top_k") {
        options.get("top_k").usize()?;
    }
    let mut forwarded: Vec<_> = options
        .0
        .iter()
        .filter(|(key, _)| match key.as_str() {
            "num_classes" => task == "multiclass",
            "num_labels" => task == "multilabel",
            "threshold" => task != "multiclass",
            "average" => aggregate,
            "multidim_average" => metric != "jaccard_index",
            "top_k" => use_top_k,
            "beta" => metric == "fbeta_score",
            "ignore_index" => true,
            "zero_division" => matches!(
                metric,
                "f1_score" | "fbeta_score" | "precision" | "recall" | "jaccard_index"
            ),
            _ => false,
        })
        .cloned()
        .collect();
    if aggregate && !has("average") {
        let average = if metric == "jaccard_index" {
            "macro"
        } else {
            "micro"
        };
        forwarded.push(("average".into(), Value::Text(average.into())));
    }
    if metric == "fbeta_score" && !has("beta") {
        forwarded.push(("beta".into(), Value::Float(1.0)));
    }
    concrete_metric(
        &format!("{task}_{metric}"),
        target,
        prediction,
        &Options(&forwarded),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generic_accuracy_uses_micro_and_jaccard_defaults_to_macro() {
        let truth = vec![0_i64, 0, 0, 1].into();
        let prediction = vec![0_i64, 0, 0, 0].into();
        let options = [
            ("task".into(), Value::Text("multiclass".into())),
            ("num_classes".into(), 2_i64.into()),
        ];
        assert_eq!(
            evaluate("torch_accuracy", &truth, &prediction, &Options(&options)).unwrap(),
            0.75.into()
        );
        assert_eq!(
            evaluate(
                "torch_jaccard_index",
                &truth,
                &prediction,
                &Options(&options)
            )
            .unwrap(),
            0.375.into()
        );
    }
}
