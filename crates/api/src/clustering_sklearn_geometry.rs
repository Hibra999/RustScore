use crate::{Options, Value};
use rustscore_core::clustering::{sklearn, Distance};
use rustscore_core::{MetricError, Result};

pub(super) fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "sklearn_silhouette_samples" | "sklearn_silhouette_score" | "sklearn_davies_bouldin_score"
    )
}

fn silhouette_distance(options: &Options<'_>) -> Result<Distance> {
    let metric = options.text("metric", "euclidean")?;
    if !matches!(metric, "euclidean" | "l2") && !matches!(options.get("squared"), Value::Null) {
        return Err(MetricError::new(
            "squared is supported with euclidean or l2",
        ));
    }
    match metric {
        "euclidean" | "l2" => {
            if options.boolean("squared", false)? {
                Ok(Distance::SquaredEuclidean)
            } else {
                Ok(Distance::Euclidean)
            }
        }
        "sqeuclidean" => Ok(Distance::SquaredEuclidean),
        "l1" | "cityblock" | "manhattan" => Ok(Distance::Manhattan),
        "cosine" => Ok(Distance::Cosine),
        "precomputed" => Ok(Distance::Precomputed),
        _ => Err(MetricError::new(format!(
            "unsupported dense silhouette distance: {metric}"
        ))),
    }
}

pub(super) fn evaluate(
    name: &str,
    x: &Value,
    labels: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let features = x.matrix()?;
    let labels = super::labels(labels)?;
    match name {
        "sklearn_silhouette_samples" => {
            sklearn::silhouette_samples(&features, &labels, silhouette_distance(options)?)
                .map(Value::from)
        }
        "sklearn_silhouette_score" => {
            sklearn::silhouette_score(&features, &labels, silhouette_distance(options)?)
                .map(Value::from)
        }
        "sklearn_davies_bouldin_score" => {
            sklearn::davies_bouldin_score(&features, &labels).map(Value::from)
        }
        _ => Err(MetricError::new(format!(
            "unknown sklearn clustering metric: {name}"
        ))),
    }
}
