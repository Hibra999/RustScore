use crate::classification::sample_weights;
use crate::{LabelEncoding, Options, Value};
use rustscore_core::{fairness, MetricError, Result};
use std::collections::BTreeSet;

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let metric = match name {
        "demographic_parity" => fairness::demographic_parity,
        "equal_opportunity" => fairness::equal_opportunity,
        "equalized_odds" => fairness::equalized_odds,
        _ => return Err(MetricError::new(format!("unknown fairness metric: {name}"))),
    };
    let groups = options.get("groups");
    if matches!(groups, Value::Null) {
        return Err(MetricError::new("groups is required"));
    }
    let groups = LabelEncoding::new(&[groups.array()?])?.vector(groups)?;
    let weights = sample_weights(options)?;
    let explicit = options.get("pos_label");
    let included_positive = if matches!(explicit, Value::Null) {
        &[][..]
    } else {
        std::slice::from_ref(explicit)
    };
    let labels = LabelEncoding::new(&[y_true.array()?, y_pred.array()?, included_positive])?;
    let truth = labels.vector(y_true)?;
    let prediction = labels.vector(y_pred)?;
    let positive = if matches!(explicit, Value::Null) {
        let observed: BTreeSet<_> = truth.iter().chain(&prediction).copied().collect();
        if observed.len() > 2 {
            return Err(MetricError::new(
                "pos_label is required for one-vs-rest evaluation of multiclass labels",
            ));
        }
        observed
            .first()
            .copied()
            .ok_or_else(|| MetricError::new("no class labels were supplied"))?
    } else {
        labels.encode(explicit)?
    };
    let truth: Vec<_> = truth.into_iter().map(|label| label == positive).collect();
    let prediction: Vec<_> = prediction
        .into_iter()
        .map(|label| label == positive)
        .collect();
    metric(&truth, &prediction, &groups, weights.as_deref()).map(Value::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(value: &str) -> Value {
        Value::Text(value.to_owned())
    }

    #[test]
    fn dispatches_groups_weights_and_event_labels() {
        let truth = vec![1_i64, 1, 0, 0, 1, 1, 0, 0].into();
        let prediction = vec![1_i64, 0, 1, 1, 1, 1, 0, 0].into();
        let groups = ["A", "A", "A", "A", "B", "B", "B", "B"]
            .into_iter()
            .map(text)
            .collect::<Vec<_>>();
        let options = [
            ("groups".to_owned(), groups.into()),
            ("pos_label".to_owned(), 1_i64.into()),
            (
                "sample_weights".to_owned(),
                vec![1.0, 3.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0].into(),
            ),
        ];
        assert_eq!(
            evaluate("equal_opportunity", &truth, &prediction, &Options(&options)).unwrap(),
            Value::Float(0.75)
        );
        assert_eq!(
            evaluate(
                "equal_opportunity",
                &truth,
                &prediction,
                &Options(&options[..1])
            )
            .unwrap(),
            Value::Float(1.0)
        );
        assert!(evaluate("demographic_parity", &truth, &prediction, &Options(&[])).is_err());
    }

    #[test]
    fn supports_one_vs_rest_with_an_explicit_positive_class() {
        let truth = vec![text("yes"), text("other"), text("yes"), text("no")].into();
        let prediction = vec![text("yes"), text("no"), text("other"), text("yes")].into();
        let options = [
            ("groups".to_owned(), vec![0_i64, 0, 1, 1].into()),
            ("pos_label".to_owned(), text("yes")),
        ];
        assert_eq!(
            evaluate("equal_opportunity", &truth, &prediction, &Options(&options)).unwrap(),
            Value::Float(1.0)
        );
        assert!(evaluate(
            "equal_opportunity",
            &truth,
            &prediction,
            &Options(&options[..1])
        )
        .is_err());
    }
}
