//! Time-domain speech-to-reverberation modulation energy ratio (SRMR).

use crate::{MetricError, Result};
use nalgebra::Complex;
use std::f64::consts::{PI, TAU};

const CHANNELS: usize = 8;
const EAR_Q: f64 = 9.26449;
const MIN_BANDWIDTH: f64 = 24.7;
type Complex64 = Complex<f64>;

pub struct SrmrOptions {
    pub fs: usize,
    pub n_cochlear_filters: usize,
    pub low_freq: f64,
    pub min_cf: f64,
    pub max_cf: Option<f64>,
    pub norm: bool,
}

struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
}

impl Biquad {
    fn filter(&self, input: &[f64], output: &mut [f64], clamp: bool) {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
        for (&x, out) in input.iter().zip(output.iter_mut()) {
            let feedforward = self.b[0] * x + self.b[1] * x1 + self.b[2] * x2;
            let y = feedforward - (self.a[0] * y1 + self.a[1] * y2);
            *out = y;
            (x1, x2, y1, y2) = (x, x1, y, y1);
        }
        if clamp {
            output
                .iter_mut()
                .for_each(|value| *value = value.clamp(-1.0, 1.0));
        }
    }
}

struct AcousticChannel {
    sections: [Biquad; 4],
    gain: f64,
    erb: f64,
}

fn unit_circle(angle: f64) -> Complex64 {
    let (sine, cosine) = angle.sin_cos();
    Complex::new(cosine, sine)
}

fn acoustic_channel(center: f64, fs: f64) -> AcousticChannel {
    let dt = 1.0 / fs;
    let erb = center / EAR_Q + MIN_BANDWIDTH;
    let decay = (-1.019 * TAU * erb * dt).exp();
    let angle = TAU * center * dt;
    let (sin, cos) = angle.sin_cos();
    let wide = (3.0 + 2.0_f64.powf(1.5)).sqrt();
    let narrow = (3.0 - 2.0_f64.powf(1.5)).sqrt();
    let zeros = [
        cos + wide * sin,
        cos - wide * sin,
        cos + narrow * sin,
        cos - narrow * sin,
    ];
    let sections = zeros.map(|zero| Biquad {
        b: [dt, -dt * decay * zero, 0.0],
        a: [-2.0 * decay * cos, decay * decay],
    });
    // Evaluate the four sections' transfer function at their common center frequency.
    let shift = unit_circle(-angle);
    let denominator =
        Complex::new(1.0, 0.0) + shift * sections[0].a[0] + shift * shift * sections[0].a[1];
    let gain = sections
        .iter()
        .map(|section| {
            ((Complex::new(section.b[0], 0.0) + shift * section.b[1]) / denominator).norm()
        })
        .product();
    AcousticChannel {
        sections,
        gain,
        erb,
    }
}

fn fft_radix_two(values: &mut [Complex64], roots: &[Complex64], inverse: bool) {
    let shift = usize::BITS - values.len().trailing_zeros();
    for index in 0..values.len() {
        let reversed = index.reverse_bits() >> shift;
        if index < reversed {
            values.swap(index, reversed);
        }
    }
    for exponent in 1..=values.len().trailing_zeros() {
        let width = 1 << exponent;
        let half = width / 2;
        let stride = values.len() / width;
        for group in values.chunks_exact_mut(width) {
            for index in 0..half {
                let root = roots[index * stride];
                let phase = if inverse { root.conj() } else { root };
                let lower = phase * group[index + half];
                let upper = group[index];
                group[index] = upper + lower;
                group[index + half] = upper - lower;
            }
        }
    }
    if inverse {
        let length = values.len() as f64;
        for value in values {
            *value /= length;
        }
    }
}

struct FourierPlan {
    chirp: Vec<Complex64>,
    kernel: Vec<Complex64>,
    roots: Vec<Complex64>,
}

impl FourierPlan {
    fn new(n: usize) -> Result<Self> {
        let size = n
            .checked_mul(2)
            .and_then(|length| (length - 1).checked_next_power_of_two())
            .ok_or_else(|| MetricError::new("SRMR FFT length is too large"))?;
        let roots = (0..size / 2)
            .map(|index| unit_circle(-TAU * index as f64 / size as f64))
            .collect::<Vec<_>>();
        let period = n as u128 * 2;
        let chirp = (0..n)
            .map(|index| {
                let i = index as u128;
                unit_circle(-PI * ((i * i) % period) as f64 / n as f64)
            })
            .collect::<Vec<_>>();
        let mut kernel = vec![Complex::default(); size];
        kernel[0] = chirp[0].conj();
        for (index, &phase) in chirp.iter().enumerate().skip(1) {
            kernel[index] = phase.conj();
            kernel[size - index] = phase.conj();
        }
        fft_radix_two(&mut kernel, &roots, false);
        Ok(Self {
            chirp,
            kernel,
            roots,
        })
    }

    fn transform(&self, signal: &mut [Complex64], scratch: &mut [Complex64], inverse: bool) {
        // Bluestein's convolution preserves the requested (possibly non-power-of-two) length.
        scratch.fill(Complex::default());
        for ((scratch, &sample), &phase) in scratch.iter_mut().zip(signal.iter()).zip(&self.chirp) {
            let value = if inverse { sample.conj() } else { sample };
            *scratch = value * phase;
        }
        fft_radix_two(scratch, &self.roots, false);
        for (value, &kernel) in scratch.iter_mut().zip(&self.kernel) {
            *value *= kernel;
        }
        fft_radix_two(scratch, &self.roots, true);
        let n = signal.len() as f64;
        for ((signal, &value), &phase) in signal.iter_mut().zip(scratch.iter()).zip(&self.chirp) {
            let product = value * phase;
            *signal = if inverse { product.conj() / n } else { product };
        }
    }

    fn analytic_envelope(
        &self,
        wave: &[f64],
        analytic: &mut [Complex64],
        scratch: &mut [Complex64],
    ) {
        analytic.fill(Complex::default());
        for (value, &sample) in analytic.iter_mut().zip(wave) {
            value.re = sample;
        }
        self.transform(analytic, scratch, false);
        let nyquist = analytic.len() / 2;
        for value in &mut analytic[1..nyquist] {
            *value *= 2.0;
        }
        analytic[nyquist + 1..].fill(Complex::default());
        self.transform(analytic, scratch, true);
    }
}

pub fn speech_reverberation_modulation_energy_ratio(
    wave: &[f64],
    options: &SrmrOptions,
) -> Result<f64> {
    let fs = options.fs as f64;
    let high = fs / 2.0;
    let max_cf = options
        .max_cf
        .unwrap_or(if options.norm { 30.0 } else { 128.0 });
    let valid = |value: f64| value.is_finite() && value > 0.0 && value < high;
    if options.n_cochlear_filters == 0
        || !valid(options.low_freq)
        || !valid(options.min_cf)
        || !valid(max_cf)
        || options.min_cf > max_cf
        || wave.iter().any(|sample| !sample.is_finite())
    {
        return Err(MetricError::new(
            "SRMR requires finite signals and positive ordered filter frequencies below Nyquist",
        ));
    }
    let width = (0.256 * fs).ceil() as usize;
    let hop = (0.064 * fs).ceil() as usize;
    if wave.len() < width {
        return Err(MetricError::new(
            "SRMR requires one 256 ms modulation-energy frame",
        ));
    }
    let frames = (wave.len() - width) / hop + 1;
    let fft_length = wave
        .len()
        .div_ceil(16)
        .checked_mul(16)
        .ok_or_else(|| MetricError::new("SRMR FFT length is too large"))?;
    let plan = FourierPlan::new(fft_length)?;
    let mut analytic = vec![Complex::default(); fft_length];
    let mut scratch = vec![Complex::default(); plan.kernel.len()];
    let mut envelope = vec![0.0; wave.len()];
    let mut filtered = vec![0.0; wave.len()];
    let window = (0..width)
        .map(|index| 0.54 - 0.46 * (TAU * index as f64 / (width + 1) as f64).cos())
        .collect::<Vec<_>>();
    let level = wave.iter().map(|value| value.abs()).fold(1.0, f64::max);
    let normalized_input = wave.iter().map(|sample| sample / level).collect::<Vec<_>>();

    let mut center = options.min_cf;
    let spacing = (max_cf / center).powf(1.0 / (CHANNELS - 1) as f64);
    let modulation: [(Biquad, f64); CHANNELS] = std::array::from_fn(|_| {
        let w = (PI * center / fs).tan();
        let b = w / 2.0;
        let a0 = 1.0 + b + w * w;
        let cut = center - b * fs / TAU;
        center *= spacing;
        (
            Biquad {
                b: [b / a0, 0.0, -b / a0],
                a: [(2.0 * w * w - 2.0) / a0, (1.0 - b + w * w) / a0],
            },
            cut,
        )
    });

    let n = options.n_cochlear_filters;
    let energy_length = n
        .checked_mul(CHANNELS)
        .and_then(|len| len.checked_mul(frames))
        .ok_or_else(|| MetricError::new("SRMR energy dimensions are too large"))?;
    let mut energies = Vec::new();
    energies
        .try_reserve_exact(energy_length)
        .map_err(|_| MetricError::new("SRMR energy dimensions are too large"))?;
    let base = EAR_Q * MIN_BANDWIDTH;
    let log_spacing = (options.low_freq + base).ln() - (high + base).ln();
    let mut bandwidths = Vec::with_capacity(n);
    for index in 1..=n {
        let center = (index as f64 / n as f64 * log_spacing).exp() * (high + base) - base;
        let acoustic = acoustic_channel(center, fs);
        if acoustic.gain <= 0.0 || !acoustic.gain.is_finite() {
            return Err(MetricError::new(
                "SRMR acoustic filter gain is outside the finite range",
            ));
        }
        bandwidths.push(acoustic.erb);
        envelope.copy_from_slice(&normalized_input);
        for section in acoustic.sections {
            section.filter(&envelope, &mut filtered, true);
            std::mem::swap(&mut filtered, &mut envelope);
        }
        for sample in &mut envelope {
            *sample /= acoustic.gain;
        }
        plan.analytic_envelope(&envelope, &mut analytic, &mut scratch);
        for (destination, &sample) in envelope.iter_mut().zip(&analytic) {
            *destination = sample.norm();
        }
        for (filter, _) in &modulation {
            filter.filter(&envelope, &mut filtered, false);
            for frame in 0..frames {
                let start = frame * hop;
                let energy = filtered[start..start + width]
                    .iter()
                    .zip(&window)
                    .map(|(sample, window)| (sample * window).powi(2))
                    .sum::<f64>();
                energies.push(energy);
            }
        }
    }

    let by_acoustic = CHANNELS * frames;
    if options.norm {
        let mut means = vec![0.0; by_acoustic];
        for channel in energies.chunks_exact(by_acoustic) {
            for (mean, &energy) in means.iter_mut().zip(channel) {
                *mean += energy / n as f64;
            }
        }
        let peak = means.into_iter().fold(0.0, f64::max);
        for energy in &mut energies {
            *energy = energy.clamp(peak * 0.001, peak);
        }
    }
    let mean_energies = energies
        .chunks_exact(frames)
        .map(|bins| bins.iter().sum::<f64>() / frames as f64)
        .collect::<Vec<_>>();
    let total = mean_energies.iter().sum::<f64>();
    if total == 0.0 || !total.is_finite() {
        return Err(MetricError::new(
            "SRMR requires a positive finite modulation energy",
        ));
    }
    let mut cumulative = 0.0;
    let energies_by_channel = mean_energies.as_chunks::<CHANNELS>().0;
    let bandwidth = energies_by_channel
        .iter()
        .rev()
        .zip(bandwidths.into_iter().rev())
        .find_map(|(bins, bandwidth)| {
            cumulative += bins.iter().sum::<f64>() * 100.0 / total;
            (cumulative > 90.0).then_some(bandwidth)
        })
        .ok_or_else(|| MetricError::new("SRMR could not locate 90% of modulation energy"))?;
    let bands = modulation[4..]
        .iter()
        .take_while(|(_, cutoff)| bandwidth >= *cutoff)
        .count();
    if bands == 0 {
        return Err(MetricError::new(
            "SRMR effective bandwidth is below the fifth modulation cutoff",
        ));
    }
    let (mut low_energy, mut high_energy) = (0.0, 0.0);
    for bins in energies_by_channel {
        low_energy += bins[..4].iter().sum::<f64>();
        high_energy += bins[4..4 + bands].iter().sum::<f64>();
    }
    Ok(low_energy / high_energy)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                (((37 * i + 11) % 1009) as f64 - 504.0) / 504.0 * ((i / 271) % 5 + 1) as f64 / 4.0
            })
            .collect()
    }

    #[test]
    fn srmr_matches_frozen_torchmetrics_slow_path() {
        for (n, fs, filters, low, min_cf, max_cf, norm, expected) in [
            (
                7001,
                8000,
                23,
                125.0,
                4.0,
                None,
                false,
                6.348300946843272_f64,
            ),
            (
                10019,
                16000,
                23,
                125.0,
                4.0,
                None,
                false,
                3.3493659992208777,
            ),
            (10019, 16000, 23, 125.0, 4.0, None, true, 0.6839701073404327),
            (
                15901,
                44100,
                16,
                100.0,
                5.0,
                Some(96.0),
                true,
                0.38437171937290227,
            ),
            (48, 125, 4, 15.0, 2.0, Some(16.0), false, 0.5891053566465577),
        ] {
            let options = SrmrOptions {
                fs,
                n_cochlear_filters: filters,
                low_freq: low,
                min_cf,
                max_cf,
                norm,
            };
            let result = speech_reverberation_modulation_energy_ratio(&wave(n), &options).unwrap();
            assert!(
                (result - expected).abs() < 1e-8 * expected.abs().max(1.0),
                "{fs}: {result} differs from {expected}"
            );
        }
    }

    #[test]
    fn srmr_rejects_silent_and_short_audio() {
        let options = SrmrOptions {
            fs: 8000,
            n_cochlear_filters: 23,
            low_freq: 125.0,
            min_cf: 4.0,
            max_cf: None,
            norm: false,
        };
        assert!(speech_reverberation_modulation_energy_ratio(&[0.0; 2500], &options).is_err());
        assert!(speech_reverberation_modulation_energy_ratio(&[0.0; 128], &options).is_err());
    }
}
