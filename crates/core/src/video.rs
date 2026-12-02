//! Full-reference video comparisons for aligned clips.

use crate::{image, MetricError, Result};

/// PSNR over every sample in a clip, or the mean of individual frame PSNRs.
pub fn video_psnr(
    reference: &[f64],
    prediction: &[f64],
    samples_per_frame: usize,
    data_range: f64,
    frame_mean: bool,
) -> Result<f64> {
    let frames = frame_pairs(reference, prediction, samples_per_frame)?;
    if !frame_mean {
        return image::psnr(reference, prediction, data_range);
    }
    let count = frames.len();
    Ok(frames
        .map(|(actual, predicted)| image::psnr(actual, predicted, data_range))
        .sum::<Result<f64>>()?
        / count as f64)
}

/// Mean frame SSIM for aligned clips sharing one frame shape.
pub fn video_ssim(
    reference: &[f64],
    prediction: &[f64],
    frame_shape: &[usize],
    data_range: f64,
    window_size: usize,
    channel_axis: Option<usize>,
) -> Result<f64> {
    let samples = frame_shape
        .iter()
        .try_fold(1usize, |size, &axis| size.checked_mul(axis))
        .ok_or_else(|| MetricError::new("frame shape is too large"))?;
    let frames = frame_pairs(reference, prediction, samples)?;
    let count = frames.len();
    Ok(frames
        .map(|(actual, predicted)| {
            image::ssim(
                actual,
                predicted,
                frame_shape,
                data_range,
                window_size,
                channel_axis,
            )
        })
        .sum::<Result<f64>>()?
        / count as f64)
}

/// Arithmetic mean of scores produced by the same upstream VMAF model.
pub fn vmaf_mean(frame_scores: &[f64]) -> Result<f64> {
    if frame_scores.is_empty() || frame_scores.iter().any(|score| !score.is_finite()) {
        return Err(MetricError::new("VMAF needs nonempty, finite frame scores"));
    }
    Ok(frame_scores
        .iter()
        .map(|score| score / frame_scores.len() as f64)
        .sum())
}

fn frame_pairs<'a>(
    reference: &'a [f64],
    prediction: &'a [f64],
    samples: usize,
) -> Result<impl ExactSizeIterator<Item = (&'a [f64], &'a [f64])>> {
    if samples == 0
        || reference.is_empty()
        || reference.len() != prediction.len()
        || !reference.len().is_multiple_of(samples)
    {
        return Err(MetricError::new(
            "clips must have the same nonempty frame shape",
        ));
    }
    Ok(reference
        .chunks_exact(samples)
        .zip(prediction.chunks_exact(samples)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_psnr_distinguishes_sample_and_frame_pooling() {
        assert!(
            (video_psnr(&[0.0, 0.0], &[0.1, 0.2], 1, 1.0, false).unwrap() - 10.0 * 40.0f64.log10())
                .abs()
                < 1e-12
        );
        assert!(
            (video_psnr(&[0.0, 0.0], &[0.1, 0.2], 1, 1.0, true).unwrap() - 10.0 * 50.0f64.log10())
                .abs()
                < 1e-12
        );
        assert!(video_psnr(&[0.0], &[], 1, 1.0, false).is_err());
        assert!(vmaf_mean(&[f64::NAN]).is_err());
    }
}
