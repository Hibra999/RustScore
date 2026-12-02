use crate::{LabelEncoding, Options, Value};
use rustscore_core::nominal::{self, Association};
use rustscore_core::{MetricError, Result};

fn is_missing(value: &Value) -> bool {
    matches!(value, Value::Null) || matches!(value, Value::Float(value) if value.is_nan())
}

fn encode_categories(values: &[Value], replacement: Option<&Value>) -> Result<Vec<Option<i64>>> {
    let values = values.iter().map(|value| {
        if is_missing(value) {
            replacement
        } else {
            Some(value)
        }
    });
    let present: Vec<_> = values.clone().flatten().cloned().collect();
    let labels = LabelEncoding::new(&[&present])?;
    values
        .map(|value| value.map(|value| labels.encode(value)).transpose())
        .collect()
}

fn categorical_column(value: &Value, replacement: Option<&Value>) -> Result<Vec<Option<i64>>> {
    let rows = value.array()?;
    let Some(first_row) = rows.iter().find(|row| matches!(row, Value::Array(_))) else {
        return encode_categories(rows, replacement);
    };
    let width = first_row.array()?.len();
    if width == 0 {
        return Err(MetricError::new(
            "categorical score rows must have at least one column",
        ));
    }
    let mut categories = Vec::with_capacity(rows.len());
    for row in rows {
        if is_missing(row) {
            categories.push(Value::Null);
            continue;
        }
        let row = row.array()?;
        if row.len() != width {
            return Err(MetricError::new(
                "categorical score rows must have equal width",
            ));
        }
        if row.iter().any(is_missing) {
            categories.push(Value::Null);
            continue;
        }
        let (mut best, mut label) = (f64::NEG_INFINITY, 0);
        for (column, value) in row.iter().enumerate() {
            let score = value.number()?;
            if score > best {
                best = score;
                label = column;
            }
        }
        categories.push(Value::from(label));
    }
    encode_categories(&categories, replacement)
}

fn categorical_matrix(value: &Value, replacement: Option<&Value>) -> Result<Vec<Vec<Option<i64>>>> {
    let rows = value
        .array()?
        .iter()
        .map(Value::array)
        .collect::<Result<Vec<_>>>()?;
    let width = rows.first().map_or(0, |row| row.len());
    if width == 0 || rows.iter().any(|row| row.len() != width) {
        return Err(MetricError::new(
            "nominal data must be a nonempty rectangular matrix",
        ));
    }
    (0..width)
        .map(|column| {
            let values = rows
                .iter()
                .map(|row| row[column].clone())
                .collect::<Vec<_>>();
            encode_categories(&values, replacement)
        })
        .collect()
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    if name == "fleiss_kappa" {
        let value = match options.text("mode", "counts")? {
            "counts" => {
                let counts = y_true
                    .array()?
                    .iter()
                    .map(|row| {
                        row.array()?
                            .iter()
                            .map(Value::usize)
                            .collect::<Result<Vec<_>>>()
                    })
                    .collect::<Result<Vec<_>>>()?;
                nominal::fleiss_kappa(&counts)?
            }
            "probs" => {
                let (shape, scores) = y_true.numeric_array()?;
                let [samples, categories, raters] = shape.as_slice() else {
                    return Err(MetricError::new(
                        "ratings scores require sample by category by rater axes",
                    ));
                };
                nominal::fleiss_kappa_from_probabilities(&scores, *samples, *categories, *raters)?
            }
            _ => return Err(MetricError::new("Fleiss mode must be counts or probs")),
        };
        return Ok(value.into());
    }

    let metric = match name {
        "cramers_v" | "cramers_v_matrix" => Association::CramersV {
            bias_correction: options.boolean("bias_correction", true)?,
        },
        "tschuprows_t" | "tschuprows_t_matrix" => Association::TschuprowsT {
            bias_correction: options.boolean("bias_correction", true)?,
        },
        "pearsons_contingency_coefficient" | "pearsons_contingency_coefficient_matrix" => {
            Association::PearsonsContingencyCoefficient
        }
        "theils_u" | "theils_u_matrix" => Association::TheilsU,
        _ => return Err(MetricError::new(format!("unknown nominal metric: {name}"))),
    };
    let replacement = match options.text("nan_strategy", "replace")? {
        "drop" => None,
        "replace" => Some(match options.get("nan_replace_value") {
            Value::Null => &Value::Integer(0),
            missing if is_missing(missing) => {
                return Err(MetricError::new("replacement must be a category"));
            }
            value => value,
        }),
        _ => return Err(MetricError::new("nan_strategy must be replace or drop")),
    };
    if name.ends_with("_matrix") {
        let columns = categorical_matrix(y_true, replacement)?;
        nominal::association_matrix(&columns, metric).map(Value::from)
    } else {
        let x = categorical_column(y_true, replacement)?;
        let y = categorical_column(y_pred, replacement)?;
        nominal::association(&x, &y, metric).map(Value::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_score_rows_and_missing_categories() {
        let x = vec![
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 0.0],
            vec![0.0, 1.0],
        ]
        .into();
        let y = vec![0_i64, 1, 0, 1].into();
        assert_eq!(
            evaluate("theils_u", &x, &y, &Options(&[])).unwrap(),
            Value::Float(1.0)
        );
        let y = vec![
            Value::from(0_i64),
            Value::from(1_i64),
            Value::from(0_i64),
            Value::Float(f64::NAN),
        ]
        .into();
        let options = [("nan_strategy".to_owned(), Value::Text("drop".to_owned()))];
        assert_eq!(
            evaluate("theils_u", &x, &y, &Options(&options)).unwrap(),
            Value::Float(1.0)
        );
        let altered = evaluate("theils_u", &x, &y, &Options(&[]))
            .unwrap()
            .number()
            .unwrap();
        assert!(altered < 1.0);
    }
}
