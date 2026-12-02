use super::{matrix, missing_number};
use crate::{Options, Value};
use rustscore_core::pairwise::{self, sklearn::Distance};
use rustscore_core::{MetricError, Result};

pub(super) fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "pairwise_distances"
            | "pairwise_kernels"
            | "paired_distances"
            | "pairwise_distances_argmin"
            | "pairwise_distances_argmin_min"
    )
}

fn distance(metric: &str, options: &Options<'_>) -> Result<Distance> {
    let known_options = match metric {
        "euclidean" | "l2" => &["squared"][..],
        "nan_euclidean" => &["squared", "missing_values"],
        "minkowski" => &["p"],
        _ => &[],
    };
    reject_unexpected(options, &["squared", "missing_values", "p"], known_options)?;
    match metric {
        "euclidean" | "l2" => Ok(Distance::Euclidean {
            squared: options.boolean("squared", false)?,
        }),
        "sqeuclidean" => Ok(Distance::Euclidean { squared: true }),
        "nan_euclidean" => Ok(Distance::NaNEuclidean {
            squared: options.boolean("squared", false)?,
            missing: missing_number(options.get("missing_values"))?,
        }),
        "cityblock" | "manhattan" | "l1" => Ok(Distance::Manhattan),
        "cosine" => Ok(Distance::Cosine),
        "haversine" => Ok(Distance::Haversine),
        "minkowski" => Ok(Distance::Minkowski {
            p: match options.get("p") {
                Value::Float(f64::INFINITY) => f64::INFINITY,
                _ => options.number("p", 2.0)?,
            },
        }),
        "chebyshev" => Ok(Distance::Chebyshev),
        "hamming" => Ok(Distance::Hamming),
        "canberra" => Ok(Distance::Canberra),
        _ => Err(MetricError::new(format!(
            "unsupported dense pairwise distance: {metric}"
        ))),
    }
}

fn reject_unexpected(options: &Options<'_>, parameters: &[&str], allowed: &[&str]) -> Result<()> {
    for parameter in parameters {
        if !allowed.contains(parameter) && !matches!(options.get(parameter), Value::Null) {
            return Err(MetricError::new(format!(
                "unexpected parameter for this metric: {parameter}"
            )));
        }
    }
    Ok(())
}

fn precomputed(
    x: Vec<Vec<f64>>,
    y: Option<&[Vec<f64>]>,
    require_nonnegative: bool,
) -> Result<Value> {
    let columns = y.map_or(x.len(), <[Vec<f64>]>::len);
    let valid_y = y.is_none_or(|y| {
        y.first().is_some_and(|row| !row.is_empty()) && y.iter().all(|row| row.len() == y[0].len())
    });
    if !valid_y || x.is_empty() || columns == 0 || x.iter().any(|row| row.len() != columns) {
        return Err(MetricError::new(
            "precomputed matrix columns must match the number of Y rows, or X rows when Y is omitted",
        ));
    }
    if require_nonnegative && x.iter().flatten().any(|value| *value < 0.0) {
        return Err(MetricError::new(
            "precomputed distances must be nonnegative",
        ));
    }
    Ok(x.into())
}

fn kernels(
    metric: &str,
    x: &[Vec<f64>],
    y: Option<&[Vec<f64>]>,
    options: &Options<'_>,
) -> Result<Value> {
    let filter = options.boolean("filter_params", false)?;
    let allowed: &[&str] = match metric {
        "poly" | "polynomial" => &["gamma", "degree", "coef0"],
        "sigmoid" => &["gamma", "coef0"],
        "rbf" | "laplacian" | "chi2" => &["gamma"],
        "cosine" | "linear" if !filter => &["dense_output"],
        _ => &[],
    };
    if !filter {
        reject_unexpected(
            options,
            &["gamma", "degree", "coef0", "dense_output"],
            allowed,
        )?;
    }
    let gamma = || super::optional_gamma(options);
    let output = match metric {
        "linear" => {
            if !filter {
                options.boolean("dense_output", true)?;
            }
            pairwise::linear_kernel(x, y)?
        }
        "cosine" => {
            if !filter {
                options.boolean("dense_output", true)?;
            }
            pairwise::cosine_similarity(x, y)?
        }
        "poly" | "polynomial" => pairwise::sklearn::polynomial_kernel(
            x,
            y,
            options.number("degree", 3.0)?,
            gamma()?,
            options.number("coef0", 1.0)?,
        )?,
        "sigmoid" => {
            pairwise::sklearn::sigmoid_kernel(x, y, gamma()?, options.number("coef0", 1.0)?)?
        }
        "rbf" | "laplacian" => {
            pairwise::sklearn::exponential_kernel(x, y, gamma()?, metric == "rbf")?
        }
        "additive_chi2" => pairwise::additive_chi2_kernel(x, y)?,
        "chi2" => pairwise::sklearn::chi2_kernel(x, y, options.number("gamma", 1.0)?)?,
        _ => {
            return Err(MetricError::new(format!(
                "unsupported dense pairwise kernel: {metric}"
            )))
        }
    };
    Ok(output.into())
}

pub(super) fn evaluate(name: &str, x: &Value, y: &Value, options: &Options<'_>) -> Result<Value> {
    let kernel = name == "pairwise_kernels";
    let metric = options.text("metric", if kernel { "linear" } else { "euclidean" })?;
    let allow_missing = !kernel && metric == "nan_euclidean";
    let x = matrix(x, allow_missing)?;
    let y = match y {
        Value::Null => None,
        y => Some(matrix(y, allow_missing)?),
    };
    let y = y.as_deref();
    if metric == "precomputed" && (kernel || name == "pairwise_distances") {
        return precomputed(x, y, !kernel);
    }
    if kernel {
        return kernels(metric, &x, y, options);
    }
    if name == "pairwise_distances" {
        return distance(metric, options)?.matrix(&x, y).map(Value::from);
    }
    let y = y.ok_or_else(|| MetricError::new("this metric requires a second matrix"))?;
    if name == "paired_distances" {
        let output = match metric {
            "euclidean" | "l2" => pairwise::paired_euclidean_distances(&x, y)?,
            "manhattan" | "cityblock" | "l1" => pairwise::paired_manhattan_distances(&x, y)?,
            "cosine" => pairwise::paired_cosine_distances(&x, y)?,
            _ => {
                return Err(MetricError::new(format!(
                    "unsupported paired distance: {metric}"
                )))
            }
        };
        return Ok(output.into());
    }
    let (query, candidates) = match options.usize("axis", 1)? {
        0 => (y, x.as_slice()),
        1 => (x.as_slice(), y),
        _ => return Err(MetricError::new("axis must be 0 or 1")),
    };
    if metric == "l2" {
        reject_unexpected(options, &["squared"], &[])?;
    }
    let (indices, distances) = distance(metric, options)?.nearest(query, candidates)?;
    if name == "pairwise_distances_argmin" {
        return Ok(indices.into());
    }
    Ok(Value::Array(vec![indices.into(), distances.into()]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatches_nearest_column_and_validates_precomputed_distances() {
        let x = Value::from(vec![vec![0.0], vec![2.0]]);
        let y = Value::from(vec![vec![1.0], vec![3.0], vec![6.0]]);
        let axis = [("axis".to_owned(), Value::Integer(0))];
        assert_eq!(
            evaluate("pairwise_distances_argmin_min", &x, &y, &Options(&axis)).unwrap(),
            Value::Array(vec![vec![0_i64, 1, 1].into(), vec![1.0, 1.0, 4.0].into()])
        );
        let precomputed = [("metric".to_owned(), Value::Text("precomputed".to_owned()))];
        let x = Value::from(vec![vec![-1.0, 0.5], vec![0.5, 1.0]]);
        assert!(evaluate(
            "pairwise_distances",
            &x,
            &Value::Null,
            &Options(&precomputed)
        )
        .is_err());
        assert_eq!(
            evaluate("pairwise_kernels", &x, &Value::Null, &Options(&precomputed)).unwrap(),
            x
        );
    }
}
