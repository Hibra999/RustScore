use crate::{Options, Value};
use rustscore_core::correlation::{self, KendallVariant};
use rustscore_core::{MetricError, Result};

mod scipy;

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    if matches!(name, "evaluate_pearsonr" | "evaluate_spearmanr") {
        return scipy::evaluate(name, y_true, y_pred, options);
    }
    let variant = if name == "kendall_rank_corrcoef" {
        match options.text("variant", "b")? {
            "a" => KendallVariant::A,
            "a_with_ties" => KendallVariant::AWithTies,
            "b" => KendallVariant::B,
            "c" => KendallVariant::C,
            _ => {
                return Err(MetricError::new(
                    "Kendall variant must be 'a', 'a_with_ties', 'b', or 'c'",
                ))
            }
        }
    } else {
        KendallVariant::B
    };
    let evaluate_column = |a: &[f64], b: &[f64]| match name {
        "pearson_corrcoef" => correlation::pearson(a, b),
        "spearman_corrcoef" => correlation::spearman(a, b),
        "concordance_corrcoef" => correlation::concordance(a, b, options.boolean("sample", true)?),
        "kendall_rank_corrcoef" => correlation::kendall(a, b, variant),
        _ => Err(MetricError::new(format!("unknown correlation: {name}"))),
    };
    let (shape, actual) = y_true.numeric_array()?;
    let (predicted_shape, predicted) = y_pred.numeric_array()?;
    if shape != predicted_shape || !matches!(shape.len(), 1 | 2) {
        return Err(MetricError::new(
            "correlation inputs must be equally shaped vectors or matrices",
        ));
    }
    if shape.len() == 1 || shape[1] == 1 {
        return evaluate_column(&actual, &predicted).map(Value::from);
    }
    let columns = shape[1];
    (0..columns)
        .map(|column| {
            let a = actual
                .iter()
                .skip(column)
                .step_by(columns)
                .copied()
                .collect::<Vec<_>>();
            let b = predicted
                .iter()
                .skip(column)
                .step_by(columns)
                .copied()
                .collect::<Vec<_>>();
            evaluate_column(&a, &b)
        })
        .collect::<Result<Vec<_>>>()
        .map(Value::from)
}
