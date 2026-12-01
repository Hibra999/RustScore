//! Metrics for aligned, row-major images with an explicit intensity range.

use crate::{MetricError, Result};

/// Peak signal-to-noise ratio in decibels. Identical images return positive infinity.
pub fn psnr(y_true: &[f64], y_pred: &[f64], data_range: f64) -> Result<f64> {
    validate_images(y_true, y_pred, data_range)?;
    if y_true.iter().any(|&x| x < 0.0 || x > data_range) {
        return Err(MetricError::new(
            "reference image values must be in [0, data_range]",
        ));
    }
    let max_difference = y_true
        .iter()
        .zip(y_pred)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0, f64::max);
    if max_difference == 0.0 {
        return Ok(f64::INFINITY);
    }
    let halve_difference = max_difference.is_infinite();
    let difference = |a: f64, b: f64| {
        if halve_difference {
            a * 0.5 - b * 0.5
        } else {
            a - b
        }
    };
    let scale = if halve_difference {
        y_true
            .iter()
            .zip(y_pred)
            .map(|(&a, &b)| difference(a, b).abs())
            .fold(0.0, f64::max)
    } else {
        max_difference
    };
    let normalized_mse = y_true
        .iter()
        .zip(y_pred)
        .map(|(&a, &b)| (difference(a, b) / scale).powi(2))
        .sum::<f64>()
        / y_true.len() as f64;
    let log_scale = scale.log10() + if halve_difference { 2_f64.log10() } else { 0.0 };
    Ok(20.0 * (data_range.log10() - log_scale) - 10.0 * normalized_mse.log10())
}

/// Structural similarity with a Gaussian window (sigma 1.5) and zero padding.
/// Averages all 2D or 3D spatial positions and, if specified, all channels.
pub fn ssim(
    y_true: &[f64],
    y_pred: &[f64],
    shape: &[usize],
    data_range: f64,
    window_size: usize,
    channel_axis: Option<usize>,
) -> Result<f64> {
    validate_images(y_true, y_pred, data_range)?;
    let spatial_axes = shape
        .len()
        .saturating_sub(usize::from(channel_axis.is_some()));
    let size = shape
        .iter()
        .try_fold(1usize, |size, &axis| size.checked_mul(axis));
    if !(2..=3).contains(&spatial_axes)
        || channel_axis.is_some_and(|axis| axis >= shape.len())
        || size != Some(y_true.len())
    {
        return Err(MetricError::new(
            "image lengths must match a 2D or 3D spatial shape",
        ));
    }
    if window_size == 0 {
        return Err(MetricError::new("window size must be positive"));
    }
    let max_normalized = (f64::MAX / 8.0).sqrt();
    if y_true
        .iter()
        .chain(y_pred)
        .any(|&x| (x / data_range).abs() > max_normalized)
    {
        return Err(MetricError::new(
            "image values are too large relative to data_range",
        ));
    }
    if y_true == y_pred {
        return Ok(1.0);
    }

    let mut spatial_shape = shape.to_vec();
    let (channels, channel_stride) = channel_axis.map_or((1, 1), |axis| {
        let stride = shape[axis + 1..].iter().product();
        (spatial_shape.remove(axis), stride)
    });
    let spatial_len = y_true.len() / channels;
    let window = gaussian_window(window_size);
    let max_axis = spatial_shape.iter().copied().max().unwrap_or(0);
    let mut moments = vec![[0.0; 5]; spatial_len];
    let mut scratch = vec![[0.0; 5]; max_axis];
    let mut score = 0.0;
    for channel in 0..channels {
        for (index, output) in moments.iter_mut().enumerate() {
            let input = (index / channel_stride * channels + channel) * channel_stride
                + index % channel_stride;
            let a = y_true[input] / data_range;
            let b = y_pred[input] / data_range;
            *output = [a, b, a * a, b * b, a * b];
        }
        let mut stride = 1;
        for &axis in spatial_shape.iter().rev() {
            convolve_axis(&mut moments, axis, stride, &window, &mut scratch);
            stride *= axis;
        }
        for &[mean_a, mean_b, square_a, square_b, product] in &moments {
            let variance_a = (square_a - mean_a * mean_a).max(0.0);
            let variance_b = (square_b - mean_b * mean_b).max(0.0);
            let covariance = product - mean_a * mean_b;
            let luminance =
                (2.0 * mean_a * mean_b + 0.0001) / (mean_a * mean_a + mean_b * mean_b + 0.0001);
            let contrast_structure =
                (2.0 * covariance + 0.0009) / (variance_a + variance_b + 0.0009);
            score += luminance * contrast_structure;
        }
    }
    Ok(score / y_true.len() as f64)
}

fn validate_images(y_true: &[f64], y_pred: &[f64], data_range: f64) -> Result<()> {
    if y_true.is_empty() || y_true.len() != y_pred.len() {
        return Err(MetricError::new("images must have the same nonzero length"));
    }
    if !data_range.is_finite() || data_range <= 0.0 {
        return Err(MetricError::new("data_range must be positive and finite"));
    }
    if y_true.iter().chain(y_pred).any(|x| !x.is_finite()) {
        return Err(MetricError::new("image values must be finite"));
    }
    Ok(())
}

fn gaussian_window(size: usize) -> Vec<(isize, f64)> {
    // At sigma 1.5, exact f64 weights are zero past these offsets.
    let left = ((size - 1) / 2).min(58) as isize;
    let right = (size / 2).min(58) as isize;
    let mut window: Vec<_> = (-left..=right)
        .map(|offset| (offset, (-((offset as f64) / 1.5).powi(2) / 2.0).exp()))
        .collect();
    let total = window.iter().map(|&(_, weight)| weight).sum::<f64>();
    for (_, weight) in &mut window {
        *weight /= total;
    }
    window
}

fn convolve_axis(
    moments: &mut [[f64; 5]],
    axis: usize,
    stride: usize,
    window: &[(isize, f64)],
    scratch: &mut [[f64; 5]],
) {
    for block in moments.chunks_exact_mut(axis * stride) {
        for lane in 0..stride {
            for (center, output) in scratch[..axis].iter_mut().enumerate() {
                *output = [0.0; 5];
                for &(offset, weight) in window {
                    let Some(input) = center.checked_add_signed(-offset).filter(|&x| x < axis)
                    else {
                        continue;
                    };
                    for (component, value) in output.iter_mut().zip(block[input * stride + lane]) {
                        *component += value * weight;
                    }
                }
            }
            for (output, values) in block[lane..]
                .iter_mut()
                .step_by(stride)
                .zip(&scratch[..axis])
            {
                *output = *values;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn psnr_handles_exact_matches_and_known_errors() {
        assert_eq!(
            psnr(&[0.0, 255.0], &[0.0, 255.0], 255.0).unwrap(),
            f64::INFINITY
        );
        assert!((psnr(&[0.0, 10.0], &[1.0, 9.0], 10.0).unwrap() - 20.0).abs() < 1e-12);
        assert!(
            (psnr(&[f64::MAX], &[-f64::MAX], f64::MAX).unwrap() + 20.0 * 2_f64.log10()).abs()
                < 1e-12
        );
        assert!(psnr(&[2.0], &[0.0], 1.0).is_err());
    }

    #[test]
    fn ssim_handles_one_pixel_and_explicit_channel_axes() {
        let single = ssim(&[0.0], &[1.0], &[1, 1], 1.0, 1, None).unwrap();
        assert!((single - 0.0001 / 1.0001).abs() < 1e-14);

        let flipped = ssim(&[0.0, 1.0], &[1.0, 0.0], &[1, 2], 1.0, 3, None).unwrap();
        let last = ssim(
            &[0.0, 1.0, 1.0, 1.0],
            &[1.0, 1.0, 0.0, 1.0],
            &[1, 2, 2],
            1.0,
            3,
            Some(2),
        )
        .unwrap();
        let first = ssim(
            &[0.0, 1.0, 1.0, 1.0],
            &[1.0, 0.0, 1.0, 1.0],
            &[2, 1, 2],
            1.0,
            3,
            Some(0),
        )
        .unwrap();
        let expected = (1.0 + flipped) / 2.0;
        assert!((last - expected).abs() < 1e-14);
        assert!((first - expected).abs() < 1e-14);
    }

    #[test]
    fn ssim_checks_shapes_and_windows() {
        assert!(ssim(&[0.0], &[0.0], &[1, 1], 1.0, 0, None).is_err());
        assert!(ssim(&[0.0], &[0.0], &[1, 1], 1.0, 1, Some(2)).is_err());
        assert!(ssim(&[0.0], &[0.0], &[1, 2], 1.0, 1, None).is_err());
        assert_eq!(
            ssim(&[1.0; 8], &[1.0; 8], &[2, 2, 2], 1.0, 3, None).unwrap(),
            1.0
        );
    }

    #[test]
    fn ssim_matches_direct_gaussian_convolution_at_the_edges() {
        let truth = [0.0, 255.0, 127.0, 15.0, 2.0, 18.0];
        let prediction = [255.0, 200.0, 0.0, 4.0, 50.0, 18.0];
        let score = ssim(&truth, &prediction, &[2, 3], 255.0, 11, None).unwrap();
        assert!((score - 0.510_961_303_538_965_2).abs() < 1e-14);
    }
}
