//! Reference-based audio quality metrics, expressed in decibels.

use crate::{MetricError, Result};

fn validate_signals(reference: &[f64], prediction: &[f64]) -> Result<()> {
    if reference.is_empty()
        || reference.len() != prediction.len()
        || reference
            .iter()
            .chain(prediction)
            .any(|sample| !sample.is_finite())
    {
        return Err(MetricError::new(
            "audio signals must have equal nonempty shapes and finite samples",
        ));
    }
    Ok(())
}

fn normalize(signal: &[f64], scale: f64, frames: usize, zero_mean: bool) -> Vec<f64> {
    if !zero_mean {
        return signal.iter().map(|sample| sample / scale).collect();
    }
    let mut output = Vec::with_capacity(signal.len());
    for source in signal.chunks_exact(frames) {
        let offset = source[0] / scale;
        let mean = source
            .iter()
            .map(|sample| sample / scale - offset)
            .sum::<f64>()
            / frames as f64;
        output.extend(source.iter().map(|sample| sample / scale - offset - mean));
    }
    output
}

fn log_stabilized_energy(energy: f64, log_epsilon: f64) -> f64 {
    if energy == 0.0 {
        return log_epsilon;
    }
    let log_energy = energy.ln();
    let larger = log_energy.max(log_epsilon);
    let smaller = log_energy.min(log_epsilon);
    larger + (smaller - larger).exp().ln_1p()
}

fn energy_ratio(
    reference: &[f64],
    prediction: &[f64],
    frames: usize,
    zero_mean: bool,
    scale_invariant: bool,
    epsilon: f64,
) -> Result<f64> {
    validate_signals(reference, prediction)?;
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Err(MetricError::new("epsilon must be finite and nonnegative"));
    }
    if frames == 0 || !reference.len().is_multiple_of(frames) {
        return Err(MetricError::new(
            "audio speaker rows must have a common positive time length",
        ));
    }

    let amplitude = reference
        .iter()
        .chain(prediction)
        .map(|sample| sample.abs())
        .fold(epsilon.sqrt(), f64::max);
    let scale = if amplitude == 0.0 { 1.0 } else { amplitude };
    let reference = normalize(reference, scale, frames, zero_mean);
    let prediction = normalize(prediction, scale, frames, zero_mean);
    let log_epsilon = epsilon.ln() - 2.0 * scale.ln();
    let scale_factor = if scale_invariant {
        let stable_epsilon = log_epsilon.exp();
        let power = reference.iter().map(|sample| sample * sample).sum::<f64>();
        let cross = reference
            .iter()
            .zip(&prediction)
            .map(|(a, b)| a * b)
            .sum::<f64>();
        if power == 0.0 {
            0.0
        } else {
            (cross + stable_epsilon) / (power + stable_epsilon)
        }
    } else {
        1.0
    };
    let (mut signal, mut noise) = (0.0, 0.0);
    for (&target, &estimated) in reference.iter().zip(&prediction) {
        let target = target * scale_factor;
        signal += target * target;
        let residual = estimated - target;
        noise += residual * residual;
    }
    Ok((10.0 / std::f64::consts::LN_10)
        * (log_stabilized_energy(signal, log_epsilon) - log_stabilized_energy(noise, log_epsilon)))
}

/// Signal-to-noise ratio from reference and residual energies.
pub fn signal_noise_ratio(
    reference: &[f64],
    prediction: &[f64],
    zero_mean: bool,
    epsilon: f64,
) -> Result<f64> {
    energy_ratio(
        reference,
        prediction,
        reference.len(),
        zero_mean,
        false,
        epsilon,
    )
}

/// SI-SDR using the least-squares rescaling of the reference signal.
pub fn scale_invariant_signal_distortion_ratio(
    reference: &[f64],
    prediction: &[f64],
    zero_mean: bool,
    epsilon: f64,
) -> Result<f64> {
    energy_ratio(
        reference,
        prediction,
        reference.len(),
        zero_mean,
        true,
        epsilon,
    )
}

/// SI-SNR is SI-SDR on centered signals, as in TorchMetrics.
pub fn scale_invariant_signal_noise_ratio(
    reference: &[f64],
    prediction: &[f64],
    epsilon: f64,
) -> Result<f64> {
    scale_invariant_signal_distortion_ratio(reference, prediction, true, epsilon)
}

/// Aggregate aligned `(speaker, time)` rows with a single optional scale factor.
pub fn source_aggregated_signal_distortion_ratio(
    reference: &[f64],
    prediction: &[f64],
    frames: usize,
    scale_invariant: bool,
    zero_mean: bool,
    epsilon: f64,
) -> Result<f64> {
    energy_ratio(
        reference,
        prediction,
        frames,
        zero_mean,
        scale_invariant,
        epsilon,
    )
}

/// SI-SDR over flattened `(frequency, time, [real, imaginary])` planes.
pub fn complex_scale_invariant_signal_noise_ratio(
    reference: &[f64],
    prediction: &[f64],
    frequencies: usize,
    frames: usize,
    zero_mean: bool,
    epsilon: f64,
) -> Result<f64> {
    let expected = frequencies
        .checked_mul(frames)
        .and_then(|size| size.checked_mul(2));
    if expected != Some(reference.len()) {
        return Err(MetricError::new(
            "complex audio arrays must have a real and imaginary sample at each frequency and time",
        ));
    }
    scale_invariant_signal_distortion_ratio(reference, prediction, zero_mean, epsilon)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-11,
            "{actual} differs from {expected}"
        );
    }

    fn direct_ratio(reference: &[f64], prediction: &[f64], zero_mean: bool, project: bool) -> f64 {
        let center = |samples: &[f64]| {
            let mean = if zero_mean {
                samples.iter().sum::<f64>() / samples.len() as f64
            } else {
                0.0
            };
            samples
                .iter()
                .map(|sample| sample - mean)
                .collect::<Vec<_>>()
        };
        let reference = center(reference);
        let prediction = center(prediction);
        let epsilon = f64::EPSILON;
        let scale = if project {
            (reference
                .iter()
                .zip(&prediction)
                .map(|(a, b)| a * b)
                .sum::<f64>()
                + epsilon)
                / (reference.iter().map(|sample| sample.powi(2)).sum::<f64>() + epsilon)
        } else {
            1.0
        };
        let signal = reference
            .iter()
            .map(|sample| (sample * scale).powi(2))
            .sum::<f64>();
        let residual = reference
            .iter()
            .zip(&prediction)
            .map(|(a, b)| (a * scale - b).powi(2))
            .sum::<f64>();
        10.0 * ((signal + epsilon) / (residual + epsilon)).log10()
    }

    #[test]
    fn real_variants_match_direct_formulas() {
        let t = [3.0, -0.5, 2.0, 7.0];
        let p = [2.5, 0.0, 2.0, 8.0];
        close(
            signal_noise_ratio(&t, &p, false, f64::EPSILON).unwrap(),
            direct_ratio(&t, &p, false, false),
        );
        close(
            signal_noise_ratio(&t, &p, true, f64::EPSILON).unwrap(),
            direct_ratio(&t, &p, true, false),
        );
        close(
            scale_invariant_signal_noise_ratio(&t, &p, f64::EPSILON).unwrap(),
            direct_ratio(&t, &p, true, true),
        );
        close(
            scale_invariant_signal_distortion_ratio(&t, &p, false, f64::EPSILON).unwrap(),
            direct_ratio(&t, &p, false, true),
        );
    }

    #[test]
    fn source_aggregation_projects_jointly_and_centers_each_source() {
        let t = [10.0, 11.0, 9.0, 20.0, 22.0, 18.0];
        let p = [3.0, 5.0, 1.0, 40.0, 41.0, 39.0];
        let centered_t = [0.0, 1.0, -1.0, 0.0, 2.0, -2.0];
        let centered_p = [0.0, 2.0, -2.0, 0.0, 1.0, -1.0];
        for project in [true, false] {
            let actual =
                source_aggregated_signal_distortion_ratio(&t, &p, 3, project, true, f64::EPSILON)
                    .unwrap();
            close(
                actual,
                direct_ratio(&centered_t, &centered_p, false, project),
            );
        }
        assert!(
            source_aggregated_signal_distortion_ratio(&t, &p, 4, true, false, f64::EPSILON)
                .is_err()
        );
    }

    #[test]
    fn complex_sisnr_matches_real_flattened_projection() {
        let t = [1.0, 0.0, 0.0, 1.0];
        let p = [0.5, 0.1, 0.0, 1.2];
        for zero_mean in [true, false] {
            let result =
                complex_scale_invariant_signal_noise_ratio(&t, &p, 1, 2, zero_mean, f64::EPSILON)
                    .unwrap();
            close(result, direct_ratio(&t, &p, zero_mean, true));
        }
        assert!(
            complex_scale_invariant_signal_noise_ratio(&t, &p, 2, 2, false, f64::EPSILON).is_err()
        );
    }

    #[test]
    fn silent_and_large_signals_keep_a_well_defined_epsilon() {
        assert_eq!(
            signal_noise_ratio(&[0.0], &[0.0], false, f64::EPSILON).unwrap(),
            0.0
        );
        assert!(signal_noise_ratio(&[0.0], &[0.0], false, 0.0)
            .unwrap()
            .is_nan());
        assert_eq!(
            signal_noise_ratio(&[1.0], &[1.0], false, 0.0).unwrap(),
            f64::INFINITY
        );
        close(
            signal_noise_ratio(&[1e200], &[-1e200], false, f64::EPSILON).unwrap(),
            -10.0 * 4.0_f64.log10(),
        );
        assert!(signal_noise_ratio(&[1e200], &[1e200], false, f64::EPSILON)
            .unwrap()
            .is_finite());
        assert!(signal_noise_ratio(&[f64::NAN], &[1.0], false, f64::EPSILON).is_err());
    }
}
