use super::{dot, finite, shared_width};
use crate::{MetricError, Result};
use nalgebra::{
    linalg::{SymmetricEigen, SVD},
    DMatrix, DVector,
};

fn centered_value(value: f64, origin: f64, scale: f64) -> f64 {
    let difference = value - origin;
    if difference.is_finite() {
        difference / scale
    } else {
        value / scale - origin / scale
    }
}

// Return a factor A with A A^T equal to the unbiased sample covariance.
// When samples are fewer than coordinates, the centered rows already give a smaller factor.
fn covariance_factor(
    rows: &[Vec<f64>],
    origin: &[f64],
    scale: f64,
) -> Result<(DVector<f64>, DMatrix<f64>)> {
    let width = origin.len();
    let mean = DVector::from_iterator(
        width,
        (0..width).map(|column| {
            rows.iter()
                .map(|row| centered_value(row[column], origin[column], scale) / rows.len() as f64)
                .sum()
        }),
    );
    let normalizer = ((rows.len() - 1) as f64).sqrt();
    let centered = DMatrix::from_fn(rows.len(), width, |row, column| {
        (centered_value(rows[row][column], origin[column], scale) - mean[column]) / normalizer
    });
    if rows.len() <= width {
        return Ok((mean, centered.transpose()));
    }
    let covariance = centered.tr_mul(&centered);
    if let Some(cholesky) = covariance.clone().cholesky() {
        return Ok((mean, cholesky.l()));
    }

    let tolerance = 64.0 * f64::EPSILON * covariance.trace().abs();
    let eigen = SymmetricEigen::try_new(covariance, f64::EPSILON, 128_usize.saturating_mul(width))
        .ok_or_else(|| MetricError::new("covariance eigendecomposition did not converge"))?;
    if eigen
        .eigenvalues
        .iter()
        .any(|value| !value.is_finite() || *value < -tolerance)
    {
        return Err(MetricError::new(
            "sample covariance was not numerically positive semidefinite",
        ));
    }
    let mut factor = eigen.eigenvectors;
    for (mut column, value) in factor.column_iter_mut().zip(eigen.eigenvalues.iter()) {
        column.scale_mut(value.max(0.0).sqrt());
    }
    Ok((mean, factor))
}

/// Fréchet distance squared between Gaussian fits to two sets of precomputed features.
/// Covariance uses the sample correction (`n - 1`). Sample counts may differ.
pub fn frechet_inception_distance(real: &[Vec<f64>], generated: &[Vec<f64>]) -> Result<f64> {
    shared_width(real, generated)?;
    if real == generated {
        return Ok(0.0);
    }
    let scale = real
        .iter()
        .chain(generated)
        .flatten()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok(0.0);
    }
    let origin = &real[0];
    let (real_mean, real_cov) = covariance_factor(real, origin, scale)?;
    let (generated_mean, generated_cov) = covariance_factor(generated, origin, scale)?;
    let mean_gap = (real_mean - generated_mean).norm_squared();
    let trace = real_cov.norm_squared() + generated_cov.norm_squared();
    let cross = real_cov.tr_mul(&generated_cov);
    // The sum of singular values of A^T B equals the covariance square-root trace.
    let iterations = 128_usize.saturating_mul(cross.nrows().min(cross.ncols()));
    let svd = SVD::try_new(cross, false, false, f64::EPSILON, iterations)
        .ok_or_else(|| MetricError::new("covariance cross-product SVD did not converge"))?;
    let covariance_gap = trace - 2.0 * svd.singular_values.sum();
    if !covariance_gap.is_finite() || covariance_gap < -256.0 * f64::EPSILON * trace {
        return Err(MetricError::new(
            "covariance contribution was not numerically nonnegative",
        ));
    }
    finite((mean_gap + covariance_gap.max(0.0)) * scale * scale)
}

fn unit_rows(features: &[Vec<f64>]) -> Vec<Vec<f64>> {
    features
        .iter()
        .filter_map(|row| {
            let scale = row.iter().map(|value| value.abs()).fold(0.0_f64, f64::max);
            if scale == 0.0 {
                return None;
            }
            let mut row: Vec<_> = row.iter().map(|value| value / scale).collect();
            // The TorchMetrics 1.9.0 memorization protocol excludes samples whose row sum is zero.
            if row.iter().sum::<f64>() == 0.0 {
                return None;
            }
            let norm = dot(&row, &row).sqrt();
            row.iter_mut().for_each(|value| *value /= norm);
            Some(row)
        })
        .collect()
}

/// TorchMetrics-style MiFID penalty computed directly from precomputed feature sets.
/// The memorization penalty averages the nearest absolute cosine distance from each real row.
pub fn memorization_informed_frechet_inception_distance(
    real: &[Vec<f64>],
    generated: &[Vec<f64>],
    cosine_distance_eps: f64,
) -> Result<f64> {
    if !(0.0 < cosine_distance_eps && cosine_distance_eps <= 1.0) {
        return Err(MetricError::new("cosine_distance_eps must be in (0, 1]"));
    }
    let fid = frechet_inception_distance(real, generated)?;
    let real_directions = unit_rows(real);
    let generated_directions = unit_rows(generated);
    if real_directions.is_empty() || generated_directions.is_empty() {
        return Err(MetricError::new(
            "each feature set must contain a row with nonzero sum",
        ));
    }
    if fid <= 1e-8 {
        return Ok(0.0);
    }
    let distance = real_directions
        .iter()
        .map(|row| {
            let maximum_similarity = generated_directions
                .iter()
                .map(|other| dot(row, other).abs())
                .fold(0.0_f64, f64::max);
            (1.0 - maximum_similarity.min(1.0)) / real_directions.len() as f64
        })
        .sum::<f64>();
    let penalty = if distance < cosine_distance_eps {
        distance
    } else {
        1.0
    };
    finite(fid / (penalty + 1e-14))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-11 * expected.abs().max(1.0),
            "{actual} != {expected}"
        );
    }

    #[test]
    fn fid_uses_sample_covariance_and_supports_rank_deficiency() {
        let real = vec![vec![0.0], vec![2.0]];
        let generated = vec![vec![1.0], vec![5.0]];
        close(frechet_inception_distance(&real, &generated).unwrap(), 6.0);
        let real = vec![vec![1.0, 0.0], vec![2.0, 0.0], vec![3.0, 0.0]];
        let generated = vec![vec![0.0, 1.0], vec![0.0, 2.0], vec![0.0, 3.0]];
        close(frechet_inception_distance(&real, &generated).unwrap(), 10.0);
        close(
            frechet_inception_distance(&real[..2], &generated[..2]).unwrap(),
            5.5,
        );
    }

    #[test]
    fn fid_matches_closed_form_for_noncommuting_two_dimensional_covariances() {
        let real = vec![
            vec![-1.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0, -2.0],
            vec![0.0, 2.0],
        ];
        let generated = vec![
            vec![1.0, 1.0],
            vec![-1.0, -1.0],
            vec![1.0, 0.0],
            vec![-1.0, 0.0],
        ];
        // For positive 2x2 matrices, Tr(sqrt(AB)) = sqrt(Tr(AB) + 2 sqrt(det(AB))).
        let expected = (16.0 - 4.0 * 10.0_f64.sqrt()) / 3.0;
        close(
            frechet_inception_distance(&real, &generated).unwrap(),
            expected,
        );
        close(
            frechet_inception_distance(&generated, &real).unwrap(),
            expected,
        );
        let shift = |rows: Vec<Vec<f64>>| {
            rows.into_iter()
                .map(|row| row.into_iter().map(|x| x + 1e9).collect())
                .collect::<Vec<_>>()
        };
        close(
            frechet_inception_distance(&shift(real), &shift(generated)).unwrap(),
            expected,
        );
    }

    #[test]
    fn mifid_uses_directional_nearest_cosine_distance_and_matches_its_threshold() {
        let real = vec![vec![1.0, 0.0], vec![2.0, 0.0]];
        let generated = vec![vec![1.0, 0.0], vec![0.0, 2.0]];
        let fid = frechet_inception_distance(&real, &generated).unwrap();
        close(
            memorization_informed_frechet_inception_distance(&real, &generated, 0.1).unwrap(),
            fid / 1e-14,
        );
        close(
            memorization_informed_frechet_inception_distance(&generated, &real, 0.1).unwrap(),
            fid / (1.0 + 1e-14),
        );
        assert_eq!(
            memorization_informed_frechet_inception_distance(&real, &real, 0.1).unwrap(),
            0.0
        );
        assert!(memorization_informed_frechet_inception_distance(
            &[vec![1.0, -1.0], vec![1.0, -1.0]],
            &real,
            0.1,
        )
        .is_err());
    }
}
