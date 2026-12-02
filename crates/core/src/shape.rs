//! Similarity of paired point clouds after centering, rescaling, and alignment.

use crate::{MetricError, Result};
use nalgebra::DMatrix;

pub mod torch;

/// Fits an orthogonal transformation, including reflection, and a scalar dilation.
pub fn procrustes_disparity(
    reference: &[f64],
    prediction: &[f64],
    coordinates: usize,
) -> Result<f64> {
    if coordinates == 0
        || !reference.len().is_multiple_of(coordinates)
        || reference.len() / coordinates < 2
        || reference.len() != prediction.len()
        || reference.iter().chain(prediction).any(|x| !x.is_finite())
    {
        return Err(MetricError::new(
            "point clouds must share a finite shape with at least two points",
        ));
    }
    let actual = standardized(reference, coordinates)?;
    let predicted = standardized(prediction, coordinates)?;
    let (cross, transpose) = if coordinates > actual.nrows() {
        // Factoring the thin row spaces avoids a square matrix in the raw coordinate dimension.
        let left = actual.transpose().qr().r();
        let right = predicted.transpose().qr().r();
        (left * right.transpose(), true)
    } else {
        (actual.transpose() * &predicted, false)
    };
    let decomposition = cross
        .try_svd(!transpose, !transpose, 1e-14, 1000)
        .ok_or_else(|| MetricError::new("Procrustes decomposition failed to converge"))?;
    let scale = decomposition.singular_values.sum();
    if transpose {
        return Ok((1.0 - scale * scale).clamp(0.0, 1.0));
    }
    let rotation = decomposition
        .v_t
        .expect("right vectors requested")
        .transpose()
        * decomposition.u.expect("left vectors requested").transpose();
    Ok((actual - predicted * rotation * scale)
        .norm_squared()
        .min(1.0))
}

fn standardized(points: &[f64], coordinates: usize) -> Result<DMatrix<f64>> {
    let difference =
        |index: usize, factor: f64| points[index] * factor - points[index % coordinates] * factor;
    let factor = if (0..points.len()).any(|i| difference(i, 1.0).is_infinite()) {
        0.5
    } else {
        1.0
    };
    let translated = (0..points.len())
        .map(|i| difference(i, factor))
        .collect::<Vec<_>>();
    let scale = translated.iter().map(|x| x.abs()).fold(0.0, f64::max);
    if scale == 0.0 {
        return Err(MetricError::new(
            "each cloud must contain at least two distinct points",
        ));
    }
    let mut matrix =
        DMatrix::from_row_slice(points.len() / coordinates, coordinates, &translated) / scale;
    for mut column in matrix.column_iter_mut() {
        let center = column.sum() / column.len() as f64;
        column.add_scalar_mut(-center);
    }
    let norm = matrix.norm();
    Ok(matrix / norm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translation_rotation_and_scale_do_not_change_disparity() {
        let source = [0.0, 0.0, 2.0, 0.0, 1.0, 1.0];
        let rotated = [1.0, 2.0, 1.0, 6.0, 3.0, 4.0];
        let changed = [0.0, 0.0, 2.0, 0.0, 1.0, 2.0];
        assert!(procrustes_disparity(&source, &rotated, 2).unwrap() < 1e-28);
        assert!((procrustes_disparity(&source, &changed, 2).unwrap() - 3.0 / 28.0).abs() < 1e-12);
        assert!(procrustes_disparity(&source, &[0.0; 6], 2).is_err());
    }
}
