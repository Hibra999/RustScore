use crate::Value;
use rustscore_core::correlation::torch::{coefficient, Metric};
use rustscore_core::{MetricError, Result};

pub fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "torchmetrics_pearson_corrcoef"
            | "torchmetrics_spearman_corrcoef"
            | "torchmetrics_concordance_corrcoef"
    )
}

pub fn evaluate(name: &str, y_true: &Value, y_pred: &Value) -> Result<Value> {
    let metric = match name {
        "torchmetrics_pearson_corrcoef" => Metric::Pearson,
        "torchmetrics_spearman_corrcoef" => Metric::Spearman,
        "torchmetrics_concordance_corrcoef" => Metric::Concordance,
        _ => return Err(MetricError::new("unknown TorchMetrics correlation")),
    };
    let (shape, actual) = y_true.numeric_array()?;
    let (prediction_shape, predicted) = y_pred.numeric_array()?;
    if shape != prediction_shape || !matches!(shape.len(), 1 | 2) {
        return Err(MetricError::new(
            "correlation inputs must be equally shaped vectors or matrices",
        ));
    }
    let columns = shape.get(1).copied().unwrap_or(1);
    if columns == 1 {
        let value = coefficient(&actual, &predicted, metric)?;
        return Ok(match metric {
            Metric::Concordance => vec![value].into(),
            Metric::Spearman if shape.len() == 2 => vec![value].into(),
            _ => value.into(),
        });
    }
    let mut a = Vec::with_capacity(shape[0]);
    let mut b = Vec::with_capacity(shape[0]);
    let mut scores = Vec::with_capacity(columns);
    for column in 0..columns {
        a.clear();
        b.clear();
        a.extend(actual.iter().skip(column).step_by(columns).copied());
        b.extend(predicted.iter().skip(column).step_by(columns).copied());
        scores.push(coefficient(&a, &b, metric)?);
    }
    Ok(scores.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluates_separate_columns_and_keeps_the_source_output_shapes() {
        let actual = Value::from(vec![
            vec![1.0, 5.0, 2.0],
            vec![2.0, 5.0, 0.0],
            vec![2.0, 5.0, 4.0],
            vec![4.0, 5.0, 3.0],
        ]);
        let predicted = Value::from(vec![
            vec![3.0, 9.0, -1.0],
            vec![4.0, 7.0, 1.0],
            vec![1.0, 9.0, -2.0],
            vec![2.0, 7.0, 0.0],
        ]);
        let name = "torchmetrics_spearman_corrcoef";
        assert!(supports_name(name));
        let scores = evaluate(name, &actual, &predicted)
            .unwrap()
            .numbers()
            .unwrap();
        let expected = [-0.3162274993503962, 0.0, -0.7999993600005119];
        for (value, expected) in scores.into_iter().zip(expected) {
            assert!((value - expected).abs() < 1e-12);
        }
        let actual = vec![vec![1.0], vec![2.0], vec![2.0], vec![4.0]].into();
        let predicted = vec![vec![3.0], vec![4.0], vec![1.0], vec![2.0]].into();
        assert!(matches!(
            evaluate(name, &actual, &predicted).unwrap(),
            Value::Array(_)
        ));
        assert!(matches!(
            evaluate("torchmetrics_pearson_corrcoef", &actual, &predicted).unwrap(),
            Value::Float(_)
        ));
        assert!(matches!(
            evaluate("torchmetrics_concordance_corrcoef", &actual, &predicted).unwrap(),
            Value::Array(_)
        ));
    }
}
