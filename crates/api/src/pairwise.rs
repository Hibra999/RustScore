use crate::{Options, Value};
use rustscore_core::{pairwise, MetricError, Result};

#[path = "pairwise_sklearn.rs"]
mod sklearn;

fn missing_number(value: &Value) -> Result<f64> {
    match value {
        Value::Null => Ok(f64::NAN),
        Value::Float(value) if value.is_nan() => Ok(*value),
        value => value.number(),
    }
}

fn matrix(value: &Value, allow_missing: bool) -> Result<Vec<Vec<f64>>> {
    if !allow_missing {
        return value.matrix();
    }
    value
        .array()?
        .iter()
        .map(|row| row.array()?.iter().map(missing_number).collect())
        .collect()
}

fn optional_gamma(options: &Options<'_>) -> Result<Option<f64>> {
    match options.get("gamma") {
        Value::Null => Ok(None),
        value => Ok(Some(value.number()?)),
    }
}

pub fn evaluate(name: &str, x: &Value, y: &Value, options: &Options<'_>) -> Result<Value> {
    if sklearn::supports_name(name) {
        return sklearn::evaluate(name, x, y, options);
    }
    let allow_missing = name == "nan_euclidean_distances";
    let x = matrix(x, allow_missing)?;
    let y = match y {
        Value::Null => None,
        y => Some(matrix(y, allow_missing)?),
    };
    let y = y.as_deref();

    if matches!(
        name,
        "paired_euclidean_distances" | "paired_manhattan_distances" | "paired_cosine_distances"
    ) {
        let y = y.ok_or_else(|| MetricError::new("paired distances require a second matrix"))?;
        let distances = match name {
            "paired_euclidean_distances" => pairwise::paired_euclidean_distances(&x, y)?,
            "paired_manhattan_distances" => pairwise::paired_manhattan_distances(&x, y)?,
            _ => pairwise::paired_cosine_distances(&x, y)?,
        };
        return Ok(distances.into());
    }

    let output = match name {
        "euclidean_distances" => {
            pairwise::euclidean_distances(&x, y, options.boolean("squared", false)?)?
        }
        "nan_euclidean_distances" => pairwise::nan_euclidean_distances(
            &x,
            y,
            options.boolean("squared", false)?,
            missing_number(options.get("missing_values"))?,
        )?,
        "haversine_distances" => pairwise::haversine_distances(&x, y)?,
        "manhattan_distances" => pairwise::manhattan_distances(&x, y)?,
        "cosine_similarity" => {
            options.boolean("dense_output", true)?;
            pairwise::cosine_similarity(&x, y)?
        }
        "cosine_distances" => pairwise::cosine_distances(&x, y)?,
        "linear_kernel" => {
            options.boolean("dense_output", true)?;
            pairwise::linear_kernel(&x, y)?
        }
        "polynomial_kernel" => pairwise::polynomial_kernel(
            &x,
            y,
            options.number("degree", 3.0)?,
            optional_gamma(options)?,
            options.number("coef0", 1.0)?,
        )?,
        "sigmoid_kernel" => pairwise::sigmoid_kernel(
            &x,
            y,
            optional_gamma(options)?,
            options.number("coef0", 1.0)?,
        )?,
        "rbf_kernel" => pairwise::rbf_kernel(&x, y, optional_gamma(options)?)?,
        "laplacian_kernel" => pairwise::laplacian_kernel(&x, y, optional_gamma(options)?)?,
        "additive_chi2_kernel" => pairwise::additive_chi2_kernel(&x, y)?,
        "chi2_kernel" => pairwise::chi2_kernel(&x, y, options.number("gamma", 1.0)?)?,
        _ => return Err(MetricError::new(format!("unknown pairwise metric: {name}"))),
    };
    Ok(output.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluates_dense_matrices_and_requires_matching_pairs() {
        let x = Value::from(vec![vec![0.0], vec![3.0]]);
        let y = Value::from(vec![vec![1.0], vec![7.0]]);
        let options = Options(&[("squared".to_owned(), Value::Bool(true))]);
        assert_eq!(
            evaluate("euclidean_distances", &x, &Value::Null, &options).unwrap(),
            Value::from(vec![vec![0.0, 9.0], vec![9.0, 0.0]])
        );
        assert_eq!(
            evaluate("paired_manhattan_distances", &x, &y, &Options(&[])).unwrap(),
            Value::from(vec![1.0, 4.0])
        );
        assert!(evaluate(
            "paired_manhattan_distances",
            &x,
            &Value::Null,
            &Options(&[])
        )
        .is_err());
    }

    #[test]
    fn distinguishes_matrix_missing_elements_from_omitted_y() {
        let x = Value::Array(vec![
            vec![Value::Null, Value::Float(2.0)].into(),
            vec![Value::Float(f64::NAN), Value::Float(3.0)].into(),
        ]);
        let result = evaluate("nan_euclidean_distances", &x, &Value::Null, &Options(&[])).unwrap();
        let first_row = result.array().unwrap()[0].array().unwrap();
        assert_eq!(first_row[0], Value::Float(0.0));
        assert_eq!(first_row[1], Value::Float(2.0_f64.sqrt()));
        assert!(evaluate("euclidean_distances", &x, &Value::Null, &Options(&[])).is_err());
    }
}
