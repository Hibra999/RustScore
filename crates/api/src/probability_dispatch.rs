use crate::{probability_operating, probability_torch, Options, Value};
use rustscore_core::{MetricError, Result};

fn suffix(name: &str) -> Option<&str> {
    match name {
        "auroc"
        | "average_precision"
        | "roc"
        | "calibration_error"
        | "eer"
        | "logauc"
        | "precision_at_fixed_recall"
        | "recall_at_fixed_precision"
        | "sensitivity_at_specificity"
        | "specificity_at_sensitivity" => Some(name),
        "torch_precision_recall_curve" => Some("precision_recall_curve"),
        _ => None,
    }
}

pub fn supports_name(name: &str) -> bool {
    suffix(name).is_some()
}

pub fn evaluate(
    name: &str,
    truth: &Value,
    prediction: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let operation = suffix(name).ok_or_else(|| MetricError::new("unknown probability metric"))?;
    let task = options.get("task").text()?;
    if !matches!(task, "binary" | "multiclass" | "multilabel")
        || (operation == "calibration_error" && task == "multilabel")
    {
        return Err(MetricError::new(
            "task is unavailable for this probability metric",
        ));
    }
    let concrete = format!("{task}_{operation}");
    let ignored = match (task, operation) {
        ("multilabel", "roc" | "precision_recall_curve") => Some("average"),
        ("multiclass" | "multilabel", "auroc") => Some("max_fpr"),
        _ => None,
    };
    let default_to_per_class =
        operation == "logauc" && !options.0.iter().any(|(key, _)| key == "average");
    let forwarded_values;
    let forwarded;
    let options = if default_to_per_class
        || ignored.is_some_and(|key| !matches!(options.get(key), Value::Null))
    {
        let mut values: Vec<_> = options
            .0
            .iter()
            .filter(|(key, _)| ignored != Some(key.as_str()))
            .cloned()
            .collect();
        if default_to_per_class {
            values.push(("average".into(), Value::Null));
        }
        forwarded_values = values;
        forwarded = Options(&forwarded_values);
        &forwarded
    } else {
        options
    };
    match operation {
        "auroc" | "average_precision" | "roc" | "precision_recall_curve" | "calibration_error" => {
            probability_torch::evaluate(&concrete, truth, prediction, options)
        }
        _ => probability_operating::evaluate(&concrete, truth, prediction, options),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generic_log_auc_defaults_to_one_score_per_label() {
        let truth = vec![vec![1_i64, 0], vec![0, 1], vec![1, 1]].into();
        let scores = vec![vec![0.8, 0.3], vec![0.4, 0.9], vec![0.35, 0.2]].into();
        let input = [
            ("task".into(), Value::Text("multilabel".into())),
            ("num_labels".into(), 2_i64.into()),
        ];
        let result = evaluate("logauc", &truth, &scores, &Options(&input)).unwrap();
        assert_eq!(result.numbers().unwrap(), [0.5, 0.5]);
    }

    #[test]
    fn generic_roc_keeps_multilabel_outputs_separate_even_with_average() {
        let truth = vec![vec![1_i64, 0], vec![0, 1], vec![1, 1]].into();
        let scores = vec![vec![0.8, 0.3], vec![0.4, 0.9], vec![0.35, 0.2]].into();
        let input = [
            ("task".into(), Value::Text("multilabel".into())),
            ("num_labels".into(), 2_i64.into()),
            ("average".into(), Value::Text("micro".into())),
        ];
        let result = evaluate("roc", &truth, &scores, &Options(&input)).unwrap();
        assert_eq!(result.array().unwrap()[0].array().unwrap().len(), 2);
    }
}
