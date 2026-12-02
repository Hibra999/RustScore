//! Procrustes disparity, scale and rotation with TorchMetrics orientation.

use super::standardized;
use crate::{MetricError, Result};

pub struct ProcrustesFit {
    pub disparity: f64,
    pub scale: f64,
    pub rotation: Vec<Vec<f64>>,
}

/// Fits a dilation and orthogonal rotation or reflection to one point-cloud pair.
/// Transform the standardized prediction by `scale * prediction * rotation.transpose()`.
pub fn procrustes_fit(
    reference: &[f64],
    prediction: &[f64],
    coordinates: usize,
) -> Result<ProcrustesFit> {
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
    let cross = actual.transpose() * &predicted;
    let decomposition = cross
        .try_svd(true, true, 1e-14, 1000)
        .ok_or_else(|| MetricError::new("Procrustes decomposition failed to converge"))?;
    let scale = decomposition.singular_values.sum();
    let rotation = decomposition.u.expect("left vectors requested")
        * decomposition.v_t.expect("right vectors requested");
    let disparity = (actual - predicted * rotation.transpose() * scale).norm_squared();
    let rotation = rotation
        .row_iter()
        .map(|row| row.iter().copied().collect())
        .collect();
    Ok(ProcrustesFit {
        disparity,
        scale,
        rotation,
    })
}
