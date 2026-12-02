//! Classical and extended short-time objective intelligibility (STOI).

use crate::{MetricError, Result};
use std::borrow::Cow;
use std::f64::consts::{PI, TAU};

const FS: usize = 10_000;
const FRAME: usize = 256;
const HOP: usize = FRAME / 2;
const FFT: usize = 512;
const BANDS: usize = 15;
const WINDOW: usize = 30;
const EPS: f64 = f64::EPSILON;

fn gcd(mut left: usize, mut right: usize) -> usize {
    while right != 0 {
        (left, right) = (right, left % right);
    }
    left
}

fn bessel_zero(x: f64) -> f64 {
    let squared = 0.25 * x * x;
    let (mut sum, mut term) = (1.0, 1.0);
    for order in 1..=30 {
        term *= squared / f64::from(order * order);
        sum += term;
    }
    sum
}

struct Polyphase {
    up: usize,
    down: usize,
    coefficients: Vec<f64>,
}

impl Polyphase {
    fn for_sample_rate(fs: usize) -> Result<Self> {
        let divisor = gcd(FS, fs);
        let (up, down) = (FS / divisor, fs / divisor);
        let cutoff = 0.5 / up.max(down) as f64;
        let half = (52.0 / (28.714 * (cutoff / 10.0))).ceil() as usize;
        let length = half
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| {
                MetricError::new("STOI sample rate ratio requires an oversized filter")
            })?;
        let beta = 0.1102 * (60.0 - 8.7);
        let normalizer = bessel_zero(beta);
        let mut coefficients = Vec::new();
        coefficients
            .try_reserve_exact(length)
            .map_err(|_| MetricError::new("STOI sample rate ratio requires an oversized filter"))?;
        for i in 0..length {
            let lag = i as f64 - half as f64;
            let position = lag / half as f64;
            let kaiser =
                bessel_zero(beta * (1.0 - position * position).max(0.0).sqrt()) / normalizer;
            let theta = PI * (2.0 * cutoff * lag);
            let sinc = if theta == 0.0 {
                1.0
            } else {
                theta.sin() / theta
            };
            coefficients.push(2.0 * up as f64 * cutoff * sinc * kaiser);
        }
        let sum = coefficients.iter().sum::<f64>();
        coefficients
            .iter_mut()
            .for_each(|coefficient| *coefficient = *coefficient / sum * up as f64);
        Ok(Self {
            up,
            down,
            coefficients,
        })
    }

    fn resample(&self, signal: &[f64]) -> Result<Vec<f64>> {
        let (up, down) = (self.up as u128, self.down as u128);
        let output_length = usize::try_from((signal.len() as u128 * up).div_ceil(down))
            .map_err(|_| MetricError::new("STOI resampled length exceeds the supported range"))?;
        let last_tap = (self.coefficients.len() - 1) as u128;
        let mut output = Vec::new();
        output
            .try_reserve_exact(output_length)
            .map_err(|_| MetricError::new("STOI resampled length exceeds the supported range"))?;
        for i in 0..output_length {
            // Center the FIR on each output timestamp, with zero extension at both ends.
            let center = i as u128 * down + last_tap / 2;
            let first = center.saturating_sub(last_tap).div_ceil(up);
            let last = (center / up).min(signal.len() as u128 - 1);
            let mut sample = 0.0;
            for index in first..=last {
                sample +=
                    signal[index as usize] * self.coefficients[(center - index * up) as usize];
            }
            output.push(sample);
        }
        Ok(output)
    }
}

fn norm(signal: &[f64]) -> f64 {
    signal
        .iter()
        .map(|sample| sample * sample)
        .sum::<f64>()
        .sqrt()
}

fn hann() -> [f64; FRAME] {
    std::array::from_fn(|i| (1.0 - (TAU * (i + 1) as f64 / (FRAME + 1) as f64).cos()) * 0.5)
}

fn remove_silence(
    reference: &[f64],
    prediction: &[f64],
    hann: &[f64; FRAME],
) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
    let starts = (0..reference.len().saturating_sub(FRAME)).step_by(HOP);
    let energies: Vec<_> = starts
        .clone()
        .map(|i| {
            let samples: [f64; FRAME] = std::array::from_fn(|j| reference[i + j] * hann[j]);
            20.0 * (norm(&samples) + EPS).log10()
        })
        .collect();
    if energies.iter().any(|value| !value.is_finite()) {
        return Err(MetricError::new(
            "STOI frame energy exceeds the finite numeric range",
        ));
    }
    let maximum = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let kept: Vec<_> = starts
        .zip(energies)
        .filter_map(|(start, energy)| (energy > maximum - 40.0).then_some(start))
        .collect();
    if kept.len() <= WINDOW {
        return Ok(None);
    }
    let mut clean = vec![0.0; (kept.len() - 1) * HOP + FRAME];
    let mut degraded = vec![0.0; clean.len()];
    for (destination, source) in kept.into_iter().enumerate() {
        for j in 0..FRAME {
            clean[destination * HOP + j] += reference[source + j] * hann[j];
            degraded[destination * HOP + j] += prediction[source + j] * hann[j];
        }
    }
    Ok(Some((clean, degraded)))
}

struct Spectrum {
    twiddles: [(f64, f64); FFT / 2],
    octaves: [(usize, usize); BANDS],
}

impl Spectrum {
    fn new() -> Self {
        let bin = |frequency: f64| (frequency * FFT as f64 / FS as f64).round() as usize;
        Self {
            twiddles: std::array::from_fn(|i| {
                let (sine, cosine) = (-TAU * i as f64 / FFT as f64).sin_cos();
                (cosine, sine)
            }),
            octaves: std::array::from_fn(|i| {
                let i = i as f64;
                (
                    bin(150.0 * 2.0_f64.powf((2.0 * i - 1.0) / 6.0)),
                    bin(150.0 * 2.0_f64.powf((2.0 * i + 1.0) / 6.0)),
                )
            }),
        }
    }

    fn bands(&self, frame: &[f64], hann: &[f64; FRAME]) -> [f64; BANDS] {
        let mut spectrum = [(0.0, 0.0); FFT];
        for (i, (&sample, &window)) in frame.iter().zip(hann).enumerate() {
            let bit_reversed = i.reverse_bits() >> (usize::BITS - FFT.trailing_zeros());
            spectrum[bit_reversed].0 = sample * window;
        }
        for power in 1..=FFT.trailing_zeros() {
            let length = 1 << power;
            let half = length / 2;
            for chunk in spectrum.chunks_exact_mut(length) {
                for i in 0..half {
                    let (cosine, sine) = self.twiddles[i * FFT / length];
                    let (real, imaginary) = chunk[half + i];
                    let part = (
                        real * cosine - imaginary * sine,
                        real * sine + imaginary * cosine,
                    );
                    let (previous_real, previous_imaginary) = chunk[i];
                    chunk[i] = (previous_real + part.0, previous_imaginary + part.1);
                    chunk[half + i] = (previous_real - part.0, previous_imaginary - part.1);
                }
            }
        }
        self.octaves.map(|(first, last)| {
            spectrum[first..last]
                .iter()
                .map(|&(real, imaginary)| real * real + imaginary * imaginary)
                .sum::<f64>()
                .sqrt()
        })
    }

    fn analyze(&self, signal: &[f64], hann: &[f64; FRAME]) -> Vec<[f64; BANDS]> {
        (0..signal.len() - FRAME)
            .step_by(HOP)
            .map(|i| self.bands(&signal[i..i + FRAME], hann))
            .collect()
    }
}

fn band_correlation(
    reference: &[[f64; BANDS]],
    prediction: &[[f64; BANDS]],
    band: usize,
    clip: f64,
) -> f64 {
    let mut target: [f64; WINDOW] = std::array::from_fn(|i| reference[i][band]);
    let mut estimated: [f64; WINDOW] = std::array::from_fn(|i| prediction[i][band]);
    let gain = norm(&target) / (norm(&estimated) + EPS);
    for i in 0..WINDOW {
        estimated[i] = (gain * estimated[i]).min(clip * target[i]);
    }
    let target_mean = target.iter().sum::<f64>() / WINDOW as f64;
    let estimate_mean = estimated.iter().sum::<f64>() / WINDOW as f64;
    for i in 0..WINDOW {
        target[i] -= target_mean;
        estimated[i] -= estimate_mean;
    }
    let target_norm = norm(&target) + EPS;
    let estimate_norm = norm(&estimated) + EPS;
    target
        .iter()
        .zip(&estimated)
        .map(|(x, y)| (x / target_norm) * (y / estimate_norm))
        .sum()
}

fn normalize_centered(values: &mut [f64]) {
    if values.iter().all(|value| *value == values[0]) {
        values.fill(0.0);
        return;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    for value in &mut *values {
        *value -= mean;
    }
    let scale = norm(values);
    if scale == 0.0 {
        values.fill(0.0);
    } else {
        for value in values {
            *value /= scale;
        }
    }
}

fn normalized_segment(window: &[[f64; BANDS]]) -> [[f64; BANDS]; WINDOW] {
    let mut values = [[0.0; BANDS]; WINDOW];
    for band in 0..BANDS {
        let mut values_in_band: [f64; WINDOW] = std::array::from_fn(|frame| window[frame][band]);
        normalize_centered(&mut values_in_band);
        for (frame, value) in values.iter_mut().zip(values_in_band) {
            frame[band] = value;
        }
    }
    for frame in &mut values {
        normalize_centered(frame);
    }
    values
}

fn extended_correlation(reference: &[[f64; BANDS]], prediction: &[[f64; BANDS]]) -> f64 {
    normalized_segment(reference)
        .into_iter()
        .flatten()
        .zip(normalized_segment(prediction).into_iter().flatten())
        .map(|(reference, prediction)| reference * prediction)
        .sum()
}

/// Classical STOI with Octave-compatible FIR resampling and third-octave bands.
/// Fewer than 30 post-silence STFT frames return the pystoi sentinel 1e-5.
pub fn short_time_objective_intelligibility(
    reference: &[f64],
    prediction: &[f64],
    fs: usize,
) -> Result<f64> {
    intelligibility(reference, prediction, fs, false)
}

/// Extended STOI with deterministic row and column normalization.
/// A constant row or column contributes zeros, with no random jitter.
pub fn extended_short_time_objective_intelligibility(
    reference: &[f64],
    prediction: &[f64],
    fs: usize,
) -> Result<f64> {
    intelligibility(reference, prediction, fs, true)
}

fn intelligibility(
    reference: &[f64],
    prediction: &[f64],
    fs: usize,
    extended: bool,
) -> Result<f64> {
    if fs == 0
        || reference.is_empty()
        || reference.len() != prediction.len()
        || reference
            .iter()
            .chain(prediction)
            .any(|value| !value.is_finite())
    {
        return Err(MetricError::new(
            "STOI needs a positive sample rate and equal nonempty finite signals",
        ));
    }
    let (reference, prediction) = if fs == FS {
        (Cow::Borrowed(reference), Cow::Borrowed(prediction))
    } else {
        let filter = Polyphase::for_sample_rate(fs)?;
        (
            Cow::Owned(filter.resample(reference)?),
            Cow::Owned(filter.resample(prediction)?),
        )
    };
    let hann = hann();
    let Some((reference, prediction)) = remove_silence(&reference, &prediction, &hann)? else {
        return Ok(1e-5);
    };
    let spectrum = Spectrum::new();
    let clean = spectrum.analyze(&reference, &hann);
    let degraded = spectrum.analyze(&prediction, &hann);
    if clean
        .iter()
        .chain(&degraded)
        .flatten()
        .any(|value| !value.is_finite())
    {
        return Err(MetricError::new(
            "STOI spectral energy exceeds the finite numeric range",
        ));
    }
    let clip = 1.0 + 10.0_f64.powf(15.0 / 20.0);
    let mut total = 0.0;
    for (clean_window, degraded_window) in clean.windows(WINDOW).zip(degraded.windows(WINDOW)) {
        if extended {
            total += extended_correlation(clean_window, degraded_window);
        } else {
            for band in 0..BANDS {
                total += band_correlation(clean_window, degraded_window, band, clip);
            }
        }
    }
    let normalized_length = if extended { WINDOW } else { BANDS };
    let score = total / ((clean.len() - WINDOW + 1) * normalized_length) as f64;
    if !score.is_finite() {
        return Err(MetricError::new(
            "STOI spectral energy exceeds the finite numeric range",
        ));
    }
    Ok(score)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(n: usize) -> (Vec<f64>, Vec<f64>) {
        (0..n)
            .map(|i| {
                let reference = if i / 851 % 4 == 1 {
                    0.0
                } else {
                    (((37 * i + 11) % 1009) as f64 - 504.0) / 504.0 * ((i / 271) % 5 + 1) as f64
                        / 5.0
                };
                let noise = (((83 * i + 19) % 127) as f64 - 63.0) / 63.0;
                (reference, reference * 0.9 + noise * 0.23)
            })
            .unzip()
    }

    #[test]
    fn matches_pystoi_0_4_1_at_native_and_resampled_rates() {
        for (n, fs, expected) in [
            (8000, 10000, 0.9688400724814837),
            (12800, 16000, 0.9777064045360732),
            (35280, 44100, 0.9471694229127899),
            (6400, 8000, 0.9569627749845617),
        ] {
            let (reference, prediction) = wave(n);
            let actual = short_time_objective_intelligibility(&reference, &prediction, fs).unwrap();
            assert!(
                (actual - expected).abs() < 1e-10,
                "{fs} Hz: {actual} differs from {expected}"
            );
            let perfect = short_time_objective_intelligibility(&reference, &reference, fs).unwrap();
            assert!((perfect - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn extended_matches_pystoi_on_nondegenerate_waveforms() {
        for (n, fs, expected) in [
            (6400, 8000, 0.706703589396247),
            (8000, 10000, 0.7721573478956195),
            (12800, 16000, 0.8659627164590061),
            (35280, 44100, 0.8806317901833326),
        ] {
            let (reference, prediction) = wave(n);
            let actual =
                extended_short_time_objective_intelligibility(&reference, &prediction, fs).unwrap();
            assert!(
                (actual - expected).abs() < 1e-10,
                "{fs}: {actual} differs from {expected}"
            );
        }
        let (reference, _) = wave(8000);
        assert_eq!(
            extended_short_time_objective_intelligibility(&reference, &[0.0; 8000], FS).unwrap(),
            0.0
        );
        assert_eq!(
            extended_short_time_objective_intelligibility(&reference[..300], &[0.0; 300], FS)
                .unwrap(),
            1e-5
        );
    }

    #[test]
    fn short_silent_and_invalid_inputs() {
        let (reference, prediction) = wave(300);
        assert_eq!(
            short_time_objective_intelligibility(&reference, &prediction, FS).unwrap(),
            1e-5
        );
        assert_eq!(
            short_time_objective_intelligibility(&[0.0; 5000], &[0.0; 5000], FS).unwrap(),
            0.0
        );
        assert!(short_time_objective_intelligibility(&reference, &prediction[..299], FS).is_err());
        assert!(short_time_objective_intelligibility(&reference, &prediction, 0).is_err());
    }
}
