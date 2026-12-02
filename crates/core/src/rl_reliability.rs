//! Offline and unfiltered online reinforcement-learning reliability statistics.

use crate::{MetricError, Result};

#[derive(Clone, Copy)]
pub struct Curve<'a> {
    pub timesteps: &'a [f64],
    pub rewards: &'a [f64],
}

#[derive(Clone, Copy)]
pub enum Baseline {
    None,
    Scalar(f64),
    MedianPerformance,
    CurveRange,
}

pub fn offline(curves: &[Curve<'_>], baseline: Baseline, alpha: f64) -> Result<Vec<Vec<f64>>> {
    validate(curves, baseline, alpha)?;
    if matches!(baseline, Baseline::CurveRange) {
        return Err(MetricError::new(
            "offline baseline must be median_perf, none, or a number",
        ));
    }
    let mut outputs = (0..6)
        .map(|_| Vec::with_capacity(curves.len()))
        .collect::<Vec<_>>();
    for curve in curves {
        let rewards = curve.rewards;
        let median_perf = median(rewards);
        let divisor = match baseline {
            Baseline::None => 1.0,
            Baseline::Scalar(value) => value,
            Baseline::MedianPerformance => median_perf,
            Baseline::CurveRange => unreachable!(),
        };
        let dispersion_divisor = if matches!(baseline, Baseline::Scalar(0.0)) {
            1.0
        } else {
            divisor
        };
        let normalized = rewards
            .iter()
            .map(|reward| reward / divisor)
            .collect::<Vec<_>>();
        for (output, value) in outputs.iter_mut().zip([
            mad(rewards) / dispersion_divisor,
            iqr(rewards) / dispersion_divisor,
            sample_std(rewards) / dispersion_divisor,
            cvar(&normalized, alpha, false),
            cvar(&normalized, alpha, true),
            median_perf,
        ]) {
            output.push(value);
        }
    }
    Ok(outputs)
}

pub struct OnlineOptions<'a> {
    pub baseline: Baseline,
    pub alpha: f64,
    pub eval_points: &'a [f64],
    pub window_size: f64,
    pub window_size_trimmed: f64,
}

pub enum OnlineOutput {
    Scores(Vec<f64>),
    RunsByPoint(Vec<Vec<f64>>),
}

pub fn online(curves: &[Curve<'_>], options: OnlineOptions<'_>) -> Result<Vec<OnlineOutput>> {
    validate(curves, options.baseline, options.alpha)?;
    if matches!(options.baseline, Baseline::MedianPerformance) {
        return Err(MetricError::new(
            "online baseline must be curve_range, none, or a number",
        ));
    }
    if options.eval_points.is_empty()
        || options.eval_points.iter().any(|v| !v.is_finite())
        || [options.window_size, options.window_size_trimmed]
            .iter()
            .any(|v| !v.is_finite() || *v < 1.0)
    {
        return Err(MetricError::new(
            "online metrics require finite evaluation points and window sizes of at least one",
        ));
    }
    if curves
        .iter()
        .any(|curve| curve.timesteps.len() < 2 || curve.timesteps.windows(2).any(|t| t[0] >= t[1]))
    {
        return Err(MetricError::new(
            "online curves require at least two strictly increasing timesteps",
        ));
    }
    let divisors = curves
        .iter()
        .map(|curve| match options.baseline {
            Baseline::CurveRange => quantile(&sorted(curve.rewards), 0.95) - curve.rewards[0],
            Baseline::Scalar(value) if value != 0.0 => value,
            _ => 1.0,
        })
        .collect::<Vec<_>>();
    let across_divisor = median(&divisors);
    let n = curves.len();
    let points = options.eval_points;
    let (mut iqr_within, mut mad_within, mut std_within, mut median_perf) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    let (mut lower_diff, mut lower_drawdown, mut lower_raw, mut max_drawdown) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    let (mut upper_diff, mut upper_drawdown, mut upper_raw) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    let mut high_frequency_energy = Vec::with_capacity(n);
    let mut aligned = (0..points.len())
        .map(|_| Vec::with_capacity(n))
        .collect::<Vec<_>>();
    let mut normalized_aligned = (0..points.len())
        .map(|_| Vec::with_capacity(n))
        .collect::<Vec<_>>();
    let lower_alpha = 0.05; // Evaluate only forwards alpha to LowerCVaROnRaw among the online lower-tail metrics.

    for (curve, &divisor) in curves.iter().zip(&divisors) {
        let raw = curve.rewards;
        high_frequency_energy.push(energy_fraction_above_zero(raw));
        let normalized = raw
            .iter()
            .map(|reward| reward / divisor)
            .collect::<Vec<_>>();
        let raw_diffs = differences(curve.timesteps, raw);
        let normalized_diffs = differences(curve.timesteps, &normalized);
        let drawdown = drawdowns(&normalized);
        lower_diff.push(cvar(&normalized_diffs, lower_alpha, false));
        lower_drawdown.push(cvar(&drawdown, lower_alpha, false));
        lower_raw.push(cvar(&normalized, options.alpha, false));
        max_drawdown.push(drawdowns(raw).into_iter().fold(0.0, f64::max));
        upper_diff.push(cvar(&normalized_diffs, options.alpha, true));
        upper_drawdown.push(cvar(&drawdown, options.alpha, true));
        upper_raw.push(cvar(&normalized, options.alpha, true));

        let (mut run_iqr, mut run_mad, mut run_std, mut run_median) = (
            Vec::with_capacity(points.len()),
            Vec::with_capacity(points.len()),
            Vec::with_capacity(points.len()),
            Vec::with_capacity(points.len()),
        );
        for (index, &point) in points.iter().enumerate() {
            let detrended = trailing_window(
                &curve.timesteps[1..],
                &raw_diffs,
                point,
                options.window_size_trimmed,
            )?;
            run_iqr.push(iqr(detrended) / divisor);
            run_mad.push(mad(detrended) / divisor);
            run_std.push(sample_std(detrended) / divisor);
            run_median.push(median(trailing_window(
                curve.timesteps,
                raw,
                point,
                options.window_size,
            )?));
            let sample_index = nearest(curve.timesteps, point, options.window_size)?;
            aligned[index].push(raw[sample_index]);
            normalized_aligned[index].push(normalized[sample_index]);
        }
        iqr_within.push(run_iqr);
        mad_within.push(run_mad);
        std_within.push(run_std);
        median_perf.push(run_median);
    }

    let lower_across = normalized_aligned
        .iter()
        .map(|values| cvar(values, lower_alpha, false))
        .collect();
    let upper_across = normalized_aligned
        .iter()
        .map(|values| cvar(values, options.alpha, true))
        .collect();
    let iqr_across = aligned
        .iter()
        .map(|values| iqr(values) / across_divisor)
        .collect();
    let mad_across = aligned
        .iter()
        .map(|values| mad(values) / across_divisor)
        .collect();
    let std_across = aligned
        .iter()
        .map(|values| sample_std(values) / across_divisor)
        .collect();
    use OnlineOutput::{RunsByPoint, Scores};
    Ok(vec![
        Scores(high_frequency_energy),
        RunsByPoint(iqr_within),
        Scores(iqr_across),
        Scores(lower_diff),
        Scores(lower_drawdown),
        Scores(lower_across),
        Scores(lower_raw),
        Scores(mad_across),
        RunsByPoint(mad_within),
        Scores(max_drawdown),
        Scores(std_across),
        RunsByPoint(std_within),
        Scores(upper_across),
        Scores(upper_diff),
        Scores(upper_drawdown),
        Scores(upper_raw),
        RunsByPoint(median_perf),
    ])
}

fn energy_fraction_above_zero(rewards: &[f64]) -> f64 {
    // The numerator and denominator select the same bins at cutoff zero.
    // A signal with only DC and Nyquist terms has no power in positive-frequency bins.
    let period = if rewards.len().is_multiple_of(2) {
        2
    } else {
        1
    };
    if rewards
        .iter()
        .enumerate()
        .any(|(index, &value)| value != rewards[index % period])
    {
        1.0
    } else {
        f64::NAN
    }
}

fn differences(timesteps: &[f64], rewards: &[f64]) -> Vec<f64> {
    timesteps
        .windows(2)
        .zip(rewards.windows(2))
        .map(|(t, y)| (y[1] - y[0]) / (t[1] - t[0]))
        .collect()
}

fn drawdowns(rewards: &[f64]) -> Vec<f64> {
    let mut peak = f64::NEG_INFINITY;
    rewards
        .iter()
        .map(|&reward| {
            peak = if reward.is_nan() || peak.is_nan() {
                f64::NAN
            } else {
                peak.max(reward)
            };
            peak - reward
        })
        .collect()
}

fn trailing_window<'a>(
    timesteps: &[f64],
    rewards: &'a [f64],
    point: f64,
    width: f64,
) -> Result<&'a [f64]> {
    let start = timesteps.partition_point(|time| *time < point - width + 1.0);
    let end = timesteps.partition_point(|time| *time <= point);
    if start >= end {
        return Err(MetricError::new(format!(
            "no observations in the trailing window at {point}"
        )));
    }
    Ok(&rewards[start..end])
}

fn nearest(timesteps: &[f64], point: f64, width: f64) -> Result<usize> {
    let right = timesteps.partition_point(|time| *time < point);
    let index = if right == 0
        || (right < timesteps.len() && timesteps[right] - point < point - timesteps[right - 1])
    {
        right
    } else {
        right - 1
    };
    if (timesteps[index] - point).abs() >= width / 2.0 {
        return Err(MetricError::new(format!(
            "no observations in the centered window at {point}"
        )));
    }
    Ok(index)
}

fn validate(curves: &[Curve<'_>], baseline: Baseline, alpha: f64) -> Result<()> {
    if curves.is_empty()
        || curves.iter().any(|curve| {
            curve.timesteps.len() != curve.rewards.len()
                || curve.rewards.is_empty()
                || curve
                    .timesteps
                    .iter()
                    .chain(curve.rewards)
                    .any(|value| !value.is_finite())
        })
    {
        return Err(MetricError::new(
            "require at least one curve with paired, nonempty finite timesteps and rewards",
        ));
    }
    if !(0.0..=1.0).contains(&alpha) {
        return Err(MetricError::new("alpha must be in [0, 1]"));
    }
    if matches!(baseline, Baseline::Scalar(value) if !value.is_finite()) {
        return Err(MetricError::new("numeric baseline must be finite"));
    }
    Ok(())
}

fn sorted(values: &[f64]) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(|left, right| {
        left.is_nan()
            .cmp(&right.is_nan())
            .then_with(|| left.total_cmp(right))
    });
    sorted
}

fn quantile(sorted: &[f64], probability: f64) -> f64 {
    let position = probability * (sorted.len() - 1) as f64;
    let lower_index = position.floor() as usize;
    let upper_index = position.ceil() as usize;
    if lower_index == upper_index {
        sorted[lower_index]
    } else {
        let upper_weight = position - lower_index as f64;
        (1.0 - upper_weight) * sorted[lower_index] + upper_weight * sorted[upper_index]
    }
}

fn median(values: &[f64]) -> f64 {
    let sorted = sorted(values);
    if sorted.last().is_none_or(|value| value.is_nan()) {
        f64::NAN
    } else {
        quantile(&sorted, 0.5)
    }
}

fn mad(values: &[f64]) -> f64 {
    let center = median(values);
    let deviations = values
        .iter()
        .map(|value| (value - center).abs())
        .collect::<Vec<_>>();
    median(&deviations)
}

fn iqr(values: &[f64]) -> f64 {
    let sorted = sorted(values);
    if sorted.last().is_none_or(|value| value.is_nan()) {
        f64::NAN
    } else {
        quantile(&sorted, 0.75) - quantile(&sorted, 0.25)
    }
}

fn sample_std(values: &[f64]) -> f64 {
    let count = values.len() as f64;
    let center = values.iter().sum::<f64>() / count;
    (values
        .iter()
        .map(|value| (value - center).powi(2))
        .sum::<f64>()
        / (count - 1.0))
        .sqrt()
}

fn cvar(values: &[f64], alpha: f64, upper: bool) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let sorted = sorted(values);
    let threshold = quantile(&sorted, if upper { 1.0 - alpha } else { alpha });
    let mut total = 0.0;
    let mut selected = 0;
    for &value in values {
        if (upper && value >= threshold) || (!upper && value <= threshold) {
            total += value;
            selected += 1;
        }
    }
    total / selected as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (&value, &reference) in actual.iter().zip(expected) {
            assert!((value - reference).abs() < 1e-12, "{value} != {reference}");
        }
    }

    #[test]
    fn google_offline_reference() {
        let curves = [
            Curve {
                timesteps: &[3., 7., 9., 10.],
                rewards: &[10., 20., 30., 40.],
            },
            Curve {
                timesteps: &[1., 2., 9., 15.],
                rewards: &[-8., -4., -2., -2.],
            },
            Curve {
                timesteps: &[0., 2., 10.],
                rewards: &[1., 3., 9.],
            },
        ];
        let expected = [
            [0.4, -1. / 3., 2. / 3.],
            [0.6, -1., 4. / 3.],
            [0.5163977794943222, -0.9428090415820635, 1.3877773329774221],
            [0.4, 2. / 3., 1. / 3.],
            [1.6, 8. / 3., 3.],
            [25., -3., 3.],
        ];
        for (row, expected) in offline(&curves, Baseline::MedianPerformance, 0.25)
            .unwrap()
            .iter()
            .zip(expected)
        {
            close(row, &expected);
        }
        let negative = offline(&curves, Baseline::Scalar(-2.0), 0.25).unwrap();
        close(&negative[3], &[-20., 1., -4.5]);
        close(&negative[4], &[-5., 4., -0.5]);
        let zero_median = [Curve {
            timesteps: &[0., 1., 2.],
            rewards: &[-1., 0., 1.],
        }];
        let scores = offline(&zero_median, Baseline::MedianPerformance, 0.05).unwrap();
        assert!(scores[0][0].is_infinite() && scores[3][0].is_nan() && scores[4][0].is_nan());
    }

    #[test]
    fn google_online_reference_without_filter() {
        let curves = [
            Curve {
                timesteps: &[0., 1., 2., 4., 6., 7., 8.],
                rewards: &[1., 2., 2., 5., 4., 6., 3.],
            },
            Curve {
                timesteps: &[0., 1., 3., 4., 6., 7.],
                rewards: &[2., 5., 3., 5., 7., 4.],
            },
            Curve {
                timesteps: &[0., 2., 3., 5., 6., 8.],
                rewards: &[4., 3., 2., 0., 1., 1.],
            },
        ];
        let scores = online(
            &curves,
            OnlineOptions {
                baseline: Baseline::CurveRange,
                alpha: 0.35,
                eval_points: &[4., 6.],
                window_size: 5.,
                window_size_trimmed: 4.,
            },
        )
        .unwrap();
        let expected: [&[f64]; 17] = [
            &[1., 1., 1.],
            &[
                0.15957446808510642,
                0.21276595744680854,
                0.4444444444444444,
                1. / 3.,
                -1.,
                -4.,
            ],
            &[1. / 3., 2. / 3.],
            &[-0.6382978723404257, -2. / 3., -4.],
            &[0., 0., 0.],
            &[-8., -4.],
            &[0.3546099290780142, 0.5555555555555556, -14.],
            &[0., 2. / 3.],
            &[
                0.10638297872340427,
                0.21276595744680854,
                2. / 9.,
                2. / 9.,
                -1.,
                0.,
            ],
            &[3., 3., 4.],
            &[0.38490017945975047, 2. / 3.],
            &[
                0.16250268421829223,
                0.3008965026325735,
                0.46259244432580726,
                0.33945005147821034,
                -std::f64::consts::SQRT_2,
                -4.618802153517007,
            ],
            &[1.1111111111111112, 1.5555555555555556],
            &[0.37234042553191504, 0.5555555555555556, 4.],
            &[0.12158054711246204, 0.5555555555555556, 4.],
            &[1.0638297872340428, 1.2592592592592593, -8. / 3.],
            &[2., 4., 4., 5., 3., 1.5],
        ];
        assert_eq!(scores.len(), expected.len());
        for (output, expected) in scores.into_iter().zip(expected) {
            match output {
                OnlineOutput::Scores(values) => close(&values, expected),
                OnlineOutput::RunsByPoint(values) => close(&values.concat(), expected),
            }
        }
        assert!(energy_fraction_above_zero(&[1., 2., 1., 2.]).is_nan());
        assert!(energy_fraction_above_zero(&[1., 1., 1.]).is_nan());
    }
}
