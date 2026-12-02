//! Dense scikit-learn conventions for unsupervised clustering scores.

use super::{feature_distance, finite_score, Distance, FeatureClusters};
use crate::pairwise::{dot, normalized};
use crate::{MetricError, Result};

/// Sample silhouette coefficients using scikit-learn's dense float64 conventions.
pub fn silhouette_samples(
    features: &[Vec<f64>],
    labels: &[i64],
    distance: Distance,
) -> Result<Vec<f64>> {
    let clusters = FeatureClusters::new(features, labels)?;
    let precomputed = distance == Distance::Precomputed;
    if precomputed
        && (clusters.width != features.len()
            || features.iter().enumerate().any(|(i, row)| {
                row[i] > 100.0 * f64::EPSILON || row.iter().any(|&value| value < 0.0)
            }))
    {
        return Err(MetricError::new(
            "precomputed distances must be square and nonnegative with a zero diagonal within float64 tolerance",
        ));
    }

    let cosine_rows;
    let features = if distance == Distance::Cosine {
        cosine_rows = features
            .iter()
            .map(|row| normalized(row))
            .collect::<Vec<_>>();
        &cosine_rows
    } else {
        features
    };
    let counts: Vec<_> = clusters.members.iter().map(Vec::len).collect();
    let mut sums = vec![0.0; counts.len()];
    let mut result = Vec::with_capacity(features.len());
    for (i, row) in features.iter().enumerate() {
        let own = clusters.assignments[i];
        if counts[own] == 1 {
            result.push(0.0);
            continue;
        }
        sums.fill(0.0);
        for (j, other) in features.iter().enumerate() {
            let value = if precomputed {
                row[j]
            } else if i == j {
                0.0
            } else if distance == Distance::Cosine {
                (1.0 - dot(row, other)).clamp(0.0, 2.0)
            } else {
                feature_distance(row, other, distance)?
            };
            sums[clusters.assignments[j]] += value;
        }
        let within = finite_score(sums[own] / (counts[own] - 1) as f64)?;
        let mut nearest = f64::INFINITY;
        for (cluster, (&sum, &count)) in sums.iter().zip(&counts).enumerate() {
            if cluster != own {
                nearest = nearest.min(finite_score(sum / count as f64)?);
            }
        }
        let scale = within.max(nearest);
        result.push(if scale == 0.0 {
            0.0
        } else {
            (nearest - within) / scale
        });
    }
    Ok(result)
}

/// Mean sample silhouette coefficient on all rows.
pub fn silhouette_score(features: &[Vec<f64>], labels: &[i64], distance: Distance) -> Result<f64> {
    let scores = silhouette_samples(features, labels, distance)?;
    Ok(scores.iter().sum::<f64>() / scores.len() as f64)
}

/// Mean worst scatter-to-separation ratio using only Euclidean distances.
pub fn davies_bouldin_score(features: &[Vec<f64>], labels: &[i64]) -> Result<f64> {
    let distance = Distance::Euclidean;
    let clusters = FeatureClusters::new(features, labels)?;
    let mut centers = Vec::with_capacity(clusters.members.len());
    let mut scatter = Vec::with_capacity(clusters.members.len());
    for members in &clusters.members {
        let center = clusters.centroid(features, members.iter().copied());
        let mut sum = 0.0;
        for &row in members {
            sum += feature_distance(&features[row], &center, distance)?;
        }
        scatter.push(finite_score(sum / members.len() as f64)?);
        centers.push(center);
    }
    if scatter.iter().all(|&value| value <= 1e-8) {
        return Ok(0.0);
    }

    let mut worst = vec![0.0_f64; centers.len()];
    let mut greatest_separation = 0.0_f64;
    for i in 0..centers.len() {
        for j in 0..i {
            let separation = feature_distance(&centers[i], &centers[j], distance)?;
            greatest_separation = greatest_separation.max(separation);
            if separation > 0.0 {
                let ratio = (scatter[i] + scatter[j]) / separation;
                worst[i] = worst[i].max(ratio);
                worst[j] = worst[j].max(ratio);
            }
        }
    }
    if greatest_separation <= 1e-8 {
        return Ok(0.0);
    }
    finite_score(worst.iter().sum::<f64>() / centers.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sklearn_precomputed_silhouette_accepts_asymmetric_rows_and_small_diagonal() {
        let features = [
            vec![0.0, 2.0, 4.0],
            vec![1.0, 1e-15, 4.0],
            vec![3.0, 1.0, 0.0],
        ];
        let scores = silhouette_samples(&features, &[2, 2, 1], Distance::Precomputed).unwrap();
        assert_eq!(scores[0], 0.5);
        assert!((scores[1] - (3.0 - 1e-15) / 4.0).abs() < 1e-15);
        assert_eq!(scores[2], 0.0);

        let mut invalid = features;
        invalid[1][1] = 1e-9;
        assert!(silhouette_samples(&invalid, &[2, 2, 1], Distance::Precomputed).is_err());
    }

    #[test]
    fn sklearn_davies_bouldin_ignores_coincident_centroid_pairs() {
        let features = [vec![-1.0], vec![1.0], vec![-2.0], vec![2.0], vec![4.0]];
        let labels = [0, 0, 1, 1, 2];
        assert_eq!(
            davies_bouldin_score(&features, &labels).unwrap(),
            1.25 / 3.0
        );
        assert_eq!(
            davies_bouldin_score(&features[..4], &labels[..4]).unwrap(),
            0.0
        );
    }
}
