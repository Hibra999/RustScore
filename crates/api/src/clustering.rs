use crate::{LabelEncoding, Options, Value};
use rustscore_core::clustering::{self, AverageMethod, Distance};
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

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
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
            return Ok(clustering::contingency_matrix(&truth, &prediction)?.into())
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
        "normalized_mutual_info_score" => clustering::normalized_mutual_info_score(
            &truth,
            &prediction,
            average_method(options, "geometric")?,
        )?,
        "adjusted_mutual_info_score" => clustering::adjusted_mutual_info_score(
            &truth,
            &prediction,
            average_method(options, "arithmetic")?,
        )?,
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
}
