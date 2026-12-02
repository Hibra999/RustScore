//! Filtered signal-to-distortion ratio with a direct symmetric Toeplitz solver.

use crate::{MetricError, Result};

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn unit_signal(input: &[f64], zero_mean: bool) -> Vec<f64> {
    let scale = input.iter().map(|value| value.abs()).fold(0.0, f64::max);
    if scale == 0.0 {
        return input.to_vec();
    }
    let offset = input[0] / scale;
    let mean = if zero_mean {
        input
            .iter()
            .map(|sample| sample / scale - offset)
            .sum::<f64>()
            / input.len() as f64
    } else {
        0.0
    };
    let mut output: Vec<_> = if zero_mean {
        input
            .iter()
            .map(|sample| sample / scale - offset - mean)
            .collect()
    } else {
        input.iter().map(|sample| sample / scale).collect()
    };
    let norm = dot(&output, &output).sqrt().max(1e-6 / scale);
    if norm > 0.0 {
        output.iter_mut().for_each(|sample| *sample /= norm);
    }
    output
}

fn circular_correlation(left: &[f64], right: &[f64], lag: usize, period: usize) -> f64 {
    let length = left.len();
    let forward = if lag < length {
        dot(&left[..length - lag], &right[lag..])
    } else {
        0.0
    };
    let wrapped_lag = period - lag;
    let wrapped = if wrapped_lag < length {
        dot(&left[wrapped_lag..], &right[..length - wrapped_lag])
    } else {
        0.0
    };
    forward + wrapped
}

fn solve_toeplitz(correlation: &[f64], target: &[f64]) -> Result<Vec<f64>> {
    let length = correlation.len();
    let diagonal = correlation[0];
    let invalid = || {
        MetricError::new("SDR distortion filter system is singular; consider positive load_diag")
    };
    if diagonal <= 0.0 || !diagonal.is_finite() {
        return Err(invalid());
    }
    let mut solution = vec![0.0; length];
    solution[0] = target[0] / diagonal;
    let mut reflection = vec![0.0; length];
    let mut extended = vec![0.0; length];
    if length > 1 {
        reflection[0] = correlation[1] / diagonal;
    }
    for k in 1..length {
        let lags = &correlation[1..=k];
        let pivot = diagonal - dot(lags, &reflection[..k]);
        if pivot <= 0.0 || !pivot.is_finite() {
            return Err(invalid());
        }
        // Extending the symmetric Toeplitz block reverses its reflection vector.
        let projected = lags
            .iter()
            .rev()
            .zip(&solution[..k])
            .map(|(a, b)| a * b)
            .sum::<f64>();
        let last = (target[k] - projected) / pivot;
        for j in 0..k {
            solution[j] -= last * reflection[k - 1 - j];
        }
        solution[k] = last;

        if k + 1 < length {
            let projected = lags
                .iter()
                .rev()
                .zip(&reflection[..k])
                .map(|(a, b)| a * b)
                .sum::<f64>();
            let last = (correlation[k + 1] - projected) / pivot;
            for j in 0..k {
                extended[j] = reflection[j] - last * reflection[k - 1 - j];
            }
            extended[k] = last;
            std::mem::swap(&mut reflection, &mut extended);
        }
    }
    if solution.iter().any(|value| !value.is_finite()) {
        return Err(invalid());
    }
    Ok(solution)
}

/// Filtered BSS Eval SDR from autocorrelation and cross-correlation.
pub fn signal_distortion_ratio(
    reference: &[f64],
    prediction: &[f64],
    filter_length: usize,
    zero_mean: bool,
    load_diag: Option<f64>,
) -> Result<f64> {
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
    let load_diag = load_diag.unwrap_or(0.0);
    if filter_length == 0 || !load_diag.is_finite() || load_diag < 0.0 {
        return Err(MetricError::new(
            "filter_length must be positive and load_diag must be finite and nonnegative",
        ));
    }
    let period = reference
        .len()
        .checked_mul(2)
        .and_then(|value| (value - 1).checked_next_power_of_two())
        .ok_or_else(|| MetricError::new("audio signal exceeds the supported correlation length"))?;
    let reference = unit_signal(reference, zero_mean);
    let prediction = unit_signal(prediction, zero_mean);
    let length = period.min(filter_length);
    let mut autocorrelation: Vec<_> = (0..length)
        .map(|lag| circular_correlation(&reference, &reference, lag, period))
        .collect();
    let cross_correlation: Vec<_> = (0..length)
        .map(|lag| circular_correlation(&reference, &prediction, lag, period))
        .collect();
    autocorrelation[0] += load_diag;
    let solution = solve_toeplitz(&autocorrelation, &cross_correlation)?;
    let coherence = dot(&cross_correlation, &solution).clamp(0.0, 1.0);
    Ok(10.0 * (coherence / (1.0 - coherence)).log10())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filtered_sdr_matches_independent_fft_and_dense_solve() {
        let t = [1.0, 2.0, 3.0, 0.0];
        let p = [2.1, 0.9, -1.0, 1.6];
        for (length, centering, load_diag, expected) in [
            (2, false, None, -8.28714636477882),
            (4, true, Some(0.2), 2.934249482798945),
            (8, true, Some(0.001), 30.233452930074627),
            (999, true, Some(0.001), 30.233452930074627),
        ] {
            let actual = signal_distortion_ratio(&t, &p, length, centering, load_diag).unwrap();
            assert!(
                (actual - expected).abs() < 1e-9,
                "{actual} differs from {expected}"
            );
        }
    }

    #[test]
    fn regularization_handles_silent_reference() {
        let target = [0.0; 4];
        let prediction = [1.0, 0.0, 2.0, 0.0];
        assert!(signal_distortion_ratio(&target, &prediction, 4, false, None).is_err());
        assert_eq!(
            signal_distortion_ratio(&target, &prediction, 4, false, Some(1e-6)).unwrap(),
            f64::NEG_INFINITY
        );
        assert!(signal_distortion_ratio(&target, &prediction, 0, false, Some(1e-6)).is_err());
    }
}
