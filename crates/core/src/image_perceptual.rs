//! Perceptual image scores from explicitly supplied learned model features.

use crate::{MetricError, Result};

pub struct FeatureLayer {
    reference: Vec<f64>,
    prediction: Vec<f64>,
    channels: usize,
    spatial: usize,
}

impl FeatureLayer {
    /// A matching pair of channel-first feature maps of one image each.
    pub fn new(reference: Vec<f64>, prediction: Vec<f64>, channels: usize) -> Result<Self> {
        if channels == 0
            || reference.is_empty()
            || reference.len() != prediction.len()
            || !reference.len().is_multiple_of(channels)
            || reference.iter().chain(&prediction).any(|x| !x.is_finite())
        {
            return Err(MetricError::new(
                "feature maps must have a shared finite, nonempty shape",
            ));
        }
        let spatial = reference.len() / channels;
        Ok(Self {
            reference,
            prediction,
            channels,
            spatial,
        })
    }
}

fn validate_weights(layers: &[FeatureLayer], weights: &[f64]) -> Result<()> {
    if layers.is_empty()
        || weights.len() != layers.iter().map(|l| l.channels).sum::<usize>()
        || weights.iter().any(|w| !w.is_finite())
    {
        return Err(MetricError::new(
            "provide one finite weight per channel across layers",
        ));
    }
    Ok(())
}

/// Standard spatially pooled LPIPS v0.1. Coefficients are in layer/channel order.
pub fn lpips(layers: &[FeatureLayer], weights: &[f64]) -> Result<f64> {
    validate_weights(layers, weights)?;
    let mut score = 0.0;
    let mut channel_offset = 0;
    for layer in layers {
        for i in 0..layer.spatial {
            let positions = |values: &[f64]| normalized_squared_norm(values, i, layer.spatial);
            let (truth_scale, truth_norm) = positions(&layer.reference);
            let (prediction_scale, prediction_norm) = positions(&layer.prediction);
            for c in 0..layer.channels {
                let j = c * layer.spatial + i;
                let a = (layer.reference[j] / truth_scale) / truth_norm;
                let b = (layer.prediction[j] / prediction_scale) / prediction_norm;
                score += weights[channel_offset + c] / layer.spatial as f64 * (a - b).powi(2);
            }
        }
        channel_offset += layer.channels;
    }
    Ok(score)
}

fn normalized_squared_norm(values: &[f64], start: usize, stride: usize) -> (f64, f64) {
    let values = values.iter().skip(start).step_by(stride);
    let scale = values.clone().map(|v| v.abs()).fold(1e-4, f64::max);
    let squared = values.map(|v| (v / scale).powi(2)).sum::<f64>() + (1e-4 / scale).powi(2);
    (scale, squared.sqrt())
}

/// DISTS distance from the input layer and the VGG-16 DISTS feature stages.
pub fn dists(layers: &[FeatureLayer], alpha: &[f64], beta: &[f64]) -> Result<f64> {
    validate_weights(layers, alpha)?;
    validate_weights(layers, beta)?;
    let weight_scale = alpha
        .iter()
        .chain(beta)
        .map(|w| w.abs())
        .fold(0.0, f64::max);
    let weight_sum = alpha
        .iter()
        .chain(beta)
        .map(|w| w / weight_scale)
        .sum::<f64>();
    if !weight_sum.is_finite() || weight_sum == 0.0 {
        return Err(MetricError::new(
            "the total DISTS weight must be nonzero and finite",
        ));
    }
    let mut offset = 0;
    let mut structure_and_texture = 0.0;
    for layer in layers {
        for (a, b) in layer
            .reference
            .chunks_exact(layer.spatial)
            .zip(layer.prediction.chunks_exact(layer.spatial))
        {
            let (texture, structure) = dists_channel(a, b);
            structure_and_texture += (alpha[offset] / weight_scale) / weight_sum * texture
                + (beta[offset] / weight_scale) / weight_sum * structure;
            offset += 1;
        }
    }
    Ok(1.0 - structure_and_texture)
}

fn dists_channel(a: &[f64], b: &[f64]) -> (f64, f64) {
    let scale = a.iter().chain(b).map(|x| x.abs()).fold(1e-3, f64::max);
    let n = a.len() as f64;
    let mean = |values: &[f64]| values.iter().map(|x| (x / scale) / n).sum::<f64>();
    let (mx, my) = (mean(a), mean(b));
    let (vx, vy, covariance) = a
        .iter()
        .zip(b)
        .fold((0.0, 0.0, 0.0), |(vx, vy, c), (x, y)| {
            let dx = x / scale - mx;
            let dy = y / scale - my;
            (vx + dx * dx / n, vy + dy * dy / n, c + dx * dy / n)
        });
    let stabilizer = (1e-3 / scale).powi(2);
    let stabilized = |numerator: f64, denominator: f64| {
        if denominator == 0.0 {
            1.0
        } else {
            (numerator + stabilizer) / (denominator + stabilizer)
        }
    };
    (
        stabilized(2.0 * mx * my, mx * mx + my * my),
        stabilized(2.0 * covariance, vx + vy),
    )
}

/// Normalize two encoder scales, apply linear regressor weights, and rescale its raw output.
pub fn arniqa_regression(
    full: &[f64],
    half: &[f64],
    coefficients: &[f64],
    bias: f64,
    rating_max: f64,
) -> Result<f64> {
    if full.is_empty()
        || full.len() != half.len()
        || full.len().checked_mul(2) != Some(coefficients.len())
        || full
            .iter()
            .chain(half)
            .chain(coefficients)
            .any(|v| !v.is_finite())
        || !bias.is_finite()
        || !rating_max.is_finite()
        || rating_max <= 1.0
    {
        return Err(MetricError::new(
            "encoder vectors and regressor coefficients must match",
        ));
    }
    let dot = |encoded: &[f64], weights: &[f64]| {
        let scale = encoded.iter().map(|v| v.abs()).fold(1e-12, f64::max);
        let norm = encoded
            .iter()
            .map(|v| (v / scale).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1e-12 / scale);
        encoded
            .iter()
            .zip(weights)
            .map(|(x, w)| ((x / scale) / norm) * w)
            .sum::<f64>()
    };
    let (a, b) = coefficients.split_at(full.len());
    Ok((dot(full, a) + dot(half, b) + bias - 1.0) / (rating_max - 1.0))
}

/// Return the mean, sample deviation, and retained path distances in input order.
pub fn perceptual_path_length(
    distances: &[f64],
    epsilon: f64,
    lower: Option<f64>,
    upper: Option<f64>,
) -> Result<(f64, f64, Vec<f64>)> {
    let low = lower.unwrap_or(0.0);
    let high = upper.unwrap_or(1.0);
    if distances.is_empty()
        || distances.iter().any(|v| !v.is_finite() || *v < 0.0)
        || !(0.0..=1.0).contains(&low)
        || !(low..=1.0).contains(&high)
        || !epsilon.is_finite()
        || epsilon <= 0.0
    {
        return Err(MetricError::new(
            "provide nonnegative LPIPS distances, positive epsilon, and ordered quantiles",
        ));
    }
    let mut order = distances.to_vec();
    order.sort_by(f64::total_cmp);
    let quantile = |q: f64| order[((order.len() - 1) as f64 * q).floor() as usize];
    let range = quantile(low)..=quantile(high);
    let retained = distances
        .iter()
        .filter(|value| range.contains(value))
        .map(|v| (v / epsilon) / epsilon)
        .collect::<Vec<_>>();
    if retained.iter().any(|v| !v.is_finite()) {
        return Err(MetricError::new(
            "scaled perceptual distances must be finite",
        ));
    }
    let n = retained.len() as f64;
    let mean = retained.iter().map(|v| v / n).sum::<f64>();
    let scale = retained.iter().copied().fold(0.0, f64::max);
    let sd = if retained.len() == 1 {
        f64::NAN
    } else if scale == 0.0 {
        0.0
    } else {
        let variance = retained
            .iter()
            .map(|x| (x / scale - mean / scale).powi(2) / (n - 1.0))
            .sum::<f64>();
        variance.sqrt() * scale
    };
    Ok((mean, sd, retained))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lpips_and_dists_match_channel_calculations() {
        let features = [FeatureLayer::new(vec![1.0, 0.0], vec![0.0, 1.0], 2).unwrap()];
        assert!((lpips(&features, &[0.25, 0.75]).unwrap() - 1.0 / (1.0 + 1e-8)).abs() < 1e-13);
        assert!(
            (dists(&features, &[1.0, 1.0], &[1.0, 1.0]).unwrap() - 0.5 / (1.0 + 1e-6)).abs()
                < 1e-13
        );
        assert_eq!(
            arniqa_regression(&[3.0, 4.0], &[0.0, 2.0], &[5., 0., 0., 2.], 0.0, 5.0).unwrap(),
            1.0
        );
    }

    #[test]
    fn path_length_matches_quantile_and_order() {
        let (mean, sd, distances) =
            perceptual_path_length(&[9.0, 1.0, 4.0, 16.0], 1.0, Some(0.34), Some(0.67)).unwrap();
        assert_eq!(distances, vec![9., 4.]);
        assert_eq!(mean, 6.5);
        assert!((sd - 5.0 / std::f64::consts::SQRT_2).abs() < 1e-12);
    }
}
