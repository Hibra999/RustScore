use crate::{LabelEncoding, Options, Value};
use rustscore_core::clustering::{self, AmiCompatibility, AverageMethod, Distance};
use rustscore_core::{MetricError, Result};

fn labels(value: &Value) -> Result<Vec<i64>> {
    LabelEncoding::new(&[value.array()?])?.vector(value)
}

fn average_method(options: &Options<'_>, default: &str) -> Result<AverageMethod> {
    match options.text("average_method", default)? {
        "min" => Ok(AverageMethod::Min),
        "geometric" => Ok(AverageMethod::Geometric),
        "arithmetic" => Ok(AverageMethod::Arithmetic),
        "max" => Ok(AverageMethod::Max),
        _ => Err(MetricError::new(
            "average_method must be min, geometric, arithmetic, or max",
        )),
    }
}

fn distance(options: &Options<'_>) -> Result<Distance> {
    match options.text("metric", "euclidean")? {
        "euclidean" => Ok(Distance::Euclidean),
        "sqeuclidean" | "squared_euclidean" => Ok(Distance::SquaredEuclidean),
        "manhattan" | "cityblock" => Ok(Distance::Manhattan),
        "cosine" => Ok(Distance::Cosine),
        "precomputed" => Ok(Distance::Precomputed),
        _ => Err(MetricError::new("metric must be euclidean, sqeuclidean, manhattan, cosine, or precomputed for silhouette")),
    }
}

#[path = "clustering_sklearn_geometry.rs"]
mod sklearn_geometry;
mod torch;

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    if torch::supports_name(name) {
        return torch::evaluate(name, y_true, y_pred, options);
    }
    if sklearn_geometry::supports_name(name) {
        return sklearn_geometry::evaluate(name, y_true, y_pred, options);
    }
    if name == "entropy" {
        return Ok(clustering::entropy(&labels(y_true)?).into());
    }
    if matches!(name, "mutual_information" | "mutual_info_score") {
        if let value @ Value::Array(_) = options.get("contingency") {
            let counts = value
                .array()?
                .iter()
                .map(|row| {
                    row.array()?
                        .iter()
                        .map(Value::usize)
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?;
            return clustering::mutual_information_from_contingency(&counts).map(Value::from);
        } else if !matches!(options.get("contingency"), Value::Null) {
            return Err(MetricError::new("contingency must be a dense count matrix"));
        }
    }
    if matches!(
        name,
        "silhouette_score"
            | "silhouette_samples"
            | "calinski_harabasz_index"
            | "calinski_harabasz_score"
            | "davies_bouldin_index"
            | "davies_bouldin_score"
    ) {
        let features = y_true.matrix()?;
        let labels = labels(y_pred)?;
        let score = match name {
            "silhouette_score" => {
                clustering::silhouette_score(&features, &labels, distance(options)?)?
            }
            "silhouette_samples" => {
                return Ok(
                    clustering::silhouette_samples(&features, &labels, distance(options)?)?.into(),
                )
            }
            "calinski_harabasz_index" | "calinski_harabasz_score" => {
                clustering::calinski_harabasz_index(&features, &labels)?
            }
            _ => clustering::davies_bouldin_index(&features, &labels, distance(options)?)?,
        };
        return Ok(score.into());
    }

    let truth = labels(y_true)?;
    let prediction = labels(y_pred)?;
    let score = match name {
        "contingency_matrix" => {
            return match options.get("eps") {
                Value::Null => Ok(clustering::contingency_matrix(&truth, &prediction)?.into()),
                eps => Ok(clustering::contingency_matrix_with_epsilon(
                    &truth,
                    &prediction,
                    eps.number()?,
                )?
                .into()),
            };
        }
        "pair_confusion_matrix" => {
            let counts = clustering::pair_confusion_matrix(&truth, &prediction)?;
            let rows = counts
                .into_iter()
                .map(|row| {
                    row.into_iter()
                        .map(i64::try_from)
                        .collect::<std::result::Result<Vec<_>, _>>()
                })
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|_| {
                    MetricError::new("pair counts exceed the signed 64-bit integer range")
                })?;
            return Ok(rows.into());
        }
        "rand_score" => clustering::rand_score(&truth, &prediction)?,
        "adjusted_rand_index" | "adjusted_rand_score" => {
            clustering::adjusted_rand_index(&truth, &prediction)?
        }
        "fowlkes_mallows_score" => clustering::fowlkes_mallows_score(&truth, &prediction)?,
        "mutual_information" | "mutual_info_score" => {
            clustering::mutual_information(&truth, &prediction)?
        }
        "normalized_mutual_info_score" | "sklearn_normalized_mutual_info_score" => {
            let sklearn = name == "sklearn_normalized_mutual_info_score";
            let average =
                average_method(options, if sklearn { "arithmetic" } else { "geometric" })?;
            if sklearn && truth.is_empty() && prediction.is_empty() {
                return Ok(1.0.into());
            }
            clustering::normalized_mutual_info_score(&truth, &prediction, average)?
        }
        "adjusted_mutual_info_score" => {
            let compatibility = match options.text("compatibility", "legacy")? {
                "legacy" => AmiCompatibility::Legacy,
                "sklearn" => AmiCompatibility::Sklearn,
                _ => {
                    return Err(MetricError::new(
                        "AMI compatibility must be legacy or sklearn",
                    ))
                }
            };
            clustering::adjusted_mutual_info_score_with_compatibility(
                &truth,
                &prediction,
                average_method(options, "arithmetic")?,
                compatibility,
            )?
        }
        "homogeneity_completeness_v_measure" => {
            return Ok(clustering::homogeneity_completeness_v_measure(
                &truth,
                &prediction,
                options.number("beta", 1.0)?,
            )?
            .to_vec()
            .into());
        }
        "homogeneity_score" => clustering::homogeneity_score(&truth, &prediction)?,
        "completeness_score" => clustering::completeness_score(&truth, &prediction)?,
        "v_measure_score" => {
            clustering::v_measure_score(&truth, &prediction, options.number("beta", 1.0)?)?
        }
        _ => {
            return Err(MetricError::new(format!(
                "unknown clustering metric: {name}"
            )))
        }
    };
    Ok(score.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partitions_may_use_different_label_types_and_sort_independently() {
        let actual = Value::from(vec![0_i64, 0, 1, 1]);
        let predicted = Value::from(vec![
            Value::Text("b".into()),
            Value::Text("b".into()),
            Value::Text("a".into()),
            Value::Text("a".into()),
        ]);
        let options = Options(&[]);
        assert_eq!(
            evaluate("adjusted_rand_index", &actual, &predicted, &options).unwrap(),
            Value::Float(1.0)
        );
        assert_eq!(
            evaluate("contingency_matrix", &actual, &predicted, &options).unwrap(),
            Value::from(vec![vec![0_i64, 2], vec![2, 0]])
        );
    }

    #[test]
    fn clustering_additions_use_explicit_options_and_preserve_published_defaults() {
        let truth = vec![0_i64, 1, 2].into();
        let prediction = vec![0_i64, 1, 1].into();
        let legacy = [("average_method".to_owned(), Value::Text("min".to_owned()))];
        let sklearn = [
            legacy[0].clone(),
            (
                "compatibility".to_owned(),
                Value::Text("sklearn".to_owned()),
            ),
        ];
        assert_eq!(
            evaluate(
                "adjusted_mutual_info_score",
                &truth,
                &prediction,
                &Options(&legacy)
            )
            .unwrap(),
            Value::Float(0.0)
        );
        assert_eq!(
            evaluate(
                "adjusted_mutual_info_score",
                &truth,
                &prediction,
                &Options(&sklearn)
            )
            .unwrap(),
            Value::Float(1.0)
        );
        let counts = vec![vec![2_i64, 0], vec![0, 2]].into();
        let contingency = [("contingency".to_owned(), counts)];
        let mi = evaluate(
            "mutual_info_score",
            &Value::Null,
            &Value::Null,
            &Options(&contingency),
        )
        .unwrap();
        assert_eq!(mi, Value::Float(2.0_f64.ln()));
        let labels = vec![0_i64, 1].into();
        let eps = [("eps".to_owned(), Value::Float(0.5))];
        assert_eq!(
            evaluate("contingency_matrix", &labels, &labels, &Options(&eps)).unwrap(),
            vec![vec![1.5, 0.5], vec![0.5, 1.5]].into()
        );
        assert_eq!(
            evaluate("entropy", &labels, &Value::Null, &Options(&[])).unwrap(),
            Value::Float(2.0_f64.ln())
        );
        assert_eq!(
            evaluate(
                "homogeneity_completeness_v_measure",
                &labels,
                &labels,
                &Options(&[])
            )
            .unwrap(),
            vec![1.0; 3].into()
        );
    }
}
