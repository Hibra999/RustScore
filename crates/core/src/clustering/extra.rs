//! Centroid separation, label assignment, and bicluster consensus.

use super::{dense_marginals, expected_information, finite_score, Contingency, FeatureClusters};
use crate::{MetricError, Result};

fn vector_distance(x: &[f64], y: &[f64], p: f64) -> f64 {
    let differences = x.iter().zip(y).map(|(&a, &b)| (a - b).abs());
    if p == 0.0 {
        return differences.filter(|&delta| delta != 0.0).count() as f64;
    }
    let scale = if p < 0.0 {
        differences.clone().fold(f64::INFINITY, f64::min)
    } else {
        differences.clone().fold(0.0, f64::max)
    };
    if scale == 0.0 || scale.is_infinite() || p.is_infinite() {
        return scale;
    }
    scale
        * differences
            .map(|delta| (delta / scale).powf(p))
            .sum::<f64>()
            .powf(1.0 / p)
}

/// Minimum centroid separation divided by the largest distance to an assigned centroid.
/// Uses the TorchMetrics centroid and radius definition of Dunn's index.
pub fn dunn_index(data: &[Vec<f64>], labels: &[i64], p: f64) -> Result<f64> {
    if p.is_nan() {
        return Err(MetricError::new("Dunn norm order must be a number"));
    }
    let labels = FeatureClusters::group(data, labels, true)?;
    let centroids: Vec<_> = labels
        .members
        .iter()
        .map(|rows| labels.centroid(data, rows.iter().copied()))
        .collect();
    let mut min_separation = f64::INFINITY;
    let mut max_radius: f64 = 0.0;
    for (i, center) in centroids.iter().enumerate() {
        for previous in &centroids[..i] {
            min_separation =
                min_separation.min(finite_score(vector_distance(center, previous, p))?);
        }
        for &row in &labels.members[i] {
            max_radius = max_radius.max(finite_score(vector_distance(center, &data[row], p))?);
        }
    }
    Ok(min_separation / max_radius)
}

// Rectangular Hungarian assignment. Each augmentation updates the dual potentials
// and then reverses the shortest augmenting path from an unused column.
fn maximum_assignment(rows: usize, columns: usize, weight: impl Fn(usize, usize) -> f64) -> f64 {
    let transpose = rows > columns;
    let (rows, columns) = (rows.min(columns), rows.max(columns));
    let weight = |row, column| {
        if transpose {
            weight(column, row)
        } else {
            weight(row, column)
        }
    };
    let mut row_dual = vec![0.0; rows + 1];
    let mut column_dual = vec![0.0; columns + 1];
    let mut matched = vec![0; columns + 1];
    let mut previous = vec![0; columns + 1];
    let mut distance = vec![f64::INFINITY; columns + 1];
    let mut used = vec![false; columns + 1];

    for row in 1..=rows {
        matched[0] = row;
        distance.fill(f64::INFINITY);
        used.fill(false);
        let mut column = 0;
        loop {
            used[column] = true;
            let from = matched[column];
            let (mut shift, mut next) = (f64::INFINITY, 0);
            for j in 1..=columns {
                if !used[j] {
                    let reduced = -weight(from - 1, j - 1) - row_dual[from] - column_dual[j];
                    if reduced < distance[j] {
                        distance[j] = reduced;
                        previous[j] = column;
                    }
                    if distance[j] < shift {
                        (shift, next) = (distance[j], j);
                    }
                }
            }
            for j in 0..=columns {
                if used[j] {
                    row_dual[matched[j]] += shift;
                    column_dual[j] -= shift;
                } else {
                    distance[j] -= shift;
                }
            }
            column = next;
            if matched[column] == 0 {
                break;
            }
        }
        while column != 0 {
            let from = previous[column];
            matched[column] = matched[from];
            column = from;
        }
    }
    matched[1..]
        .iter()
        .enumerate()
        .filter(|(_, &row)| row != 0)
        .map(|(column, &row)| weight(row - 1, column))
        .sum()
}

/// Fraction of labels that agree after optimal one-to-one cluster matching.
/// Supplying `num_classes` validates zero-based integer label codes.
pub fn cluster_accuracy(
    truth: &[i64],
    prediction: &[i64],
    num_classes: Option<usize>,
) -> Result<f64> {
    if let Some(classes) = num_classes {
        if classes < 2
            || truth
                .iter()
                .chain(prediction)
                .any(|&code| usize::try_from(code).map_or(true, |code| code >= classes))
        {
            return Err(MetricError::new(
                "num_classes requires at least two classes and zero-based label codes in range",
            ));
        }
    }
    let table = Contingency::new(truth, prediction)?;
    if table.identical_partitions() {
        return Ok(1.0);
    }
    let left: Vec<_> = table.truth.keys().copied().collect();
    let right: Vec<_> = table.prediction.keys().copied().collect();
    let matches = if left.len().max(right.len()) == table.sample_count {
        left.len().min(right.len()) as f64
    } else {
        maximum_assignment(left.len(), right.len(), |i, j| {
            table.joint.get(&(left[i], right[j])).copied().unwrap_or(0) as f64
        })
    };
    Ok(matches / table.sample_count as f64)
}

/// Bicluster row and column membership matrices, one row per bicluster.
pub type Indicators<'a> = (&'a [Vec<bool>], &'a [Vec<bool>]);

/// Maximum sum of matched bicluster Jaccard similarities divided by the larger set's size.
pub fn consensus_score(a: Indicators<'_>, b: Indicators<'_>) -> Result<f64> {
    if a.0.is_empty() || b.0.is_empty() || a.0.len() != a.1.len() || b.0.len() != b.1.len() {
        return Err(MetricError::new(
            "each nonempty bicluster set needs one row and one column indicator per bicluster",
        ));
    }
    for (left, right) in [(a.0, b.0), (a.1, b.1)] {
        let width = left[0].len();
        if width == 0 || left.iter().chain(right).any(|row| row.len() != width) {
            return Err(MetricError::new(
                "indicator matrices must be rectangular and describe the same data dimensions",
            ));
        }
    }
    let area = |rows: &[bool], columns: &[bool]| {
        rows.iter().filter(|&&value| value).count() as f64
            * columns.iter().filter(|&&value| value).count() as f64
    };
    let areas = |(rows, columns): Indicators<'_>| {
        rows.iter()
            .zip(columns)
            .map(|(r, c)| area(r, c))
            .collect::<Vec<_>>()
    };
    let (left_areas, right_areas) = (areas(a), areas(b));
    let overlap =
        |x: &[bool], y: &[bool]| x.iter().zip(y).filter(|(i, j)| **i && **j).count() as f64;
    let mut similarities = Vec::with_capacity(a.0.len());
    for (i, &left_area) in left_areas.iter().enumerate() {
        let mut row = Vec::with_capacity(b.0.len());
        for (j, &right_area) in right_areas.iter().enumerate() {
            let intersection = overlap(&a.0[i], &b.0[j]) * overlap(&a.1[i], &b.1[j]);
            let union = left_area + right_area - intersection;
            if union == 0.0 {
                return Err(MetricError::new(
                    "Jaccard similarity is undefined for two empty biclusters",
                ));
            }
            row.push(intersection / union);
        }
        similarities.push(row);
    }
    let matched = maximum_assignment(a.0.len(), b.0.len(), |i, j| similarities[i][j]);
    Ok(matched / a.0.len().max(b.0.len()) as f64)
}

/// Expected mutual information in nats for random partitions with fixed marginals.
pub fn expected_mutual_information(contingency: &[Vec<usize>], n_samples: usize) -> Result<f64> {
    let (rows, columns, total) = dense_marginals(contingency)?;
    if n_samples != total {
        return Err(MetricError::new(
            "n_samples must match the total contingency count",
        ));
    }
    Ok(expected_information(total, rows.into_iter(), columns.into_iter()).max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assignment_improves_on_greedy_and_handles_rectangular_matrices() {
        let provided = [[3.0, 2.0, 0.0], [2.0, 0.0, 0.0]];
        assert_eq!(maximum_assignment(2, 3, |i, j| provided[i][j]), 4.0);
        assert_eq!(maximum_assignment(3, 2, |i, j| provided[j][i]), 4.0);
        let truth = [0, 0, 0, 0, 0, 1, 1];
        let predicted = [0, 0, 0, 1, 1, 0, 0];
        assert_eq!(
            cluster_accuracy(&truth, &predicted, Some(2)).unwrap(),
            4.0 / 7.0
        );
        assert!(cluster_accuracy(&truth, &predicted, Some(1)).is_err());
    }

    #[test]
    fn radius_dunn_accepts_all_singletons_and_rejects_one_cluster() {
        let data = vec![
            vec![0.0, 0.0],
            vec![0.5, 0.0],
            vec![1.0, 0.0],
            vec![0.5, 1.0],
        ];
        assert_eq!(dunn_index(&data, &[0, 0, 0, 1], 2.0).unwrap(), 2.0);
        assert!(dunn_index(&data, &[0, 1, 2, 3], f64::INFINITY)
            .unwrap()
            .is_infinite());
        assert!(dunn_index(&data, &[0, 0, 0, 0], 2.0).is_err());
    }

    #[test]
    fn emi_uses_only_marginals() {
        let first = expected_mutual_information(&[vec![2, 0], vec![0, 2]], 4).unwrap();
        let second = expected_mutual_information(&[vec![1, 1], vec![1, 1]], 4).unwrap();
        assert!((first - 2.0_f64.ln() / 3.0).abs() < 1e-14);
        assert_eq!(first, second);
        assert!(expected_mutual_information(&[vec![2, 0]], 1).is_err());
    }
}
