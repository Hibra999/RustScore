//! Peak signal-to-noise ratios with explicit intensity limits and pooling axes.

use crate::vision::DataRange;
use crate::{MetricError, Result};

#[derive(Clone, Copy, Default)]
struct SquaredError {
    max_abs: f64,
    scaled: f64,
}

impl SquaredError {
    fn add(&mut self, value: f64) {
        if value > self.max_abs {
            self.scaled = 1.0 + self.scaled * (self.max_abs / value).powi(2);
            self.max_abs = value;
        } else if value > 0.0 {
            self.scaled += (value / self.max_abs).powi(2);
        }
    }
}

/// Returns scores and their remaining axis dimensions in row-major order.
pub fn psnr_by_axes(
    reference: &[f64],
    prediction: &[f64],
    shape: &[usize],
    axes: &[usize],
    range: DataRange,
    base: f64,
) -> Result<(Vec<f64>, Vec<usize>)> {
    let len = shape
        .iter()
        .try_fold(1usize, |size, &dim| size.checked_mul(dim));
    if shape.is_empty()
        || reference.is_empty()
        || len != Some(reference.len())
        || reference.len() != prediction.len()
        || reference.iter().chain(prediction).any(|v| !v.is_finite())
        || !base.is_finite()
        || base <= 0.0
        || base == 1.0
    {
        return Err(MetricError::new(
            "PSNR needs matching finite tensors and a valid logarithm base",
        ));
    }
    let log_range = match range {
        DataRange::Fixed(value) if value.is_finite() && value > 0.0 => value.ln(),
        DataRange::Clamp([low, high]) if low.is_finite() && high.is_finite() && low < high => {
            log_difference(high, low)
        }
        _ => {
            return Err(MetricError::new(
                "data_range must be positive or contain ordered bounds",
            ))
        }
    };
    let clip = |value: f64| match range {
        DataRange::Clamp([lo, hi]) => value.clamp(lo, hi),
        DataRange::Fixed(_) => value,
    };
    let factor = if reference
        .iter()
        .zip(prediction)
        .any(|(&a, &b)| (clip(a) - clip(b)).is_infinite())
    {
        0.5
    } else {
        1.0
    };
    let mut pooled = vec![axes.is_empty(); shape.len()];
    for &axis in axes {
        if axis >= shape.len() || pooled[axis] {
            return Err(MetricError::new("pooling axes must be valid and unique"));
        }
        pooled[axis] = true;
    }
    let mut remaining = Vec::new();
    let mut coordinates = Vec::new();
    let mut stride = reference.len();
    for (&dim, pooled) in shape.iter().zip(pooled) {
        stride /= dim;
        if !pooled {
            remaining.push(dim);
            coordinates.push((stride, dim));
        }
    }
    let groups = remaining.iter().product::<usize>();
    let length = reference.len() / groups;
    let mut error = vec![SquaredError::default(); groups];
    for (i, (&a, &b)) in reference.iter().zip(prediction).enumerate() {
        let group = coordinates.iter().fold(0usize, |index, &(stride, dim)| {
            index * dim + (i / stride) % dim
        });
        error[group].add((clip(a) * factor - clip(b) * factor).abs());
    }
    let output = error
        .into_iter()
        .map(|err| {
            let log_error =
                2.0 * (err.max_abs.ln() - factor.ln()) + (err.scaled / length as f64).ln();
            10.0 * (2.0 * log_range - log_error) / base.ln()
        })
        .collect();
    Ok((output, remaining))
}

fn log_difference(high: f64, low: f64) -> f64 {
    let width = high - low;
    if width.is_infinite() {
        (high * 0.5 - low * 0.5).ln() + std::f64::consts::LN_2
    } else {
        width.ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_psnr_clips_and_pools_requested_axes() {
        let (scores, shape) = psnr_by_axes(
            &[0.0, 0.0, 1.0, 1.0],
            &[0.2, 0.2, 1.1, 1.1],
            &[2, 2],
            &[1],
            DataRange::Clamp([0.0, 1.0]),
            10.0,
        )
        .unwrap();
        assert_eq!(shape, vec![2]);
        assert!((scores[0] - 10.0 * 25.0f64.log10()).abs() < 1e-13);
        assert_eq!(scores[1], f64::INFINITY);
        let full_range = DataRange::Clamp([-f64::MAX, f64::MAX]);
        let all = psnr_by_axes(&[-f64::MAX], &[f64::MAX], &[1], &[], full_range, 10.0).unwrap();
        assert!((all.0[0]).abs() < 1e-12);
    }
}
