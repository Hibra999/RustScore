//! Deterministic batch regression metrics with TorchMetrics definitions.

use crate::{MetricError, Result};

fn validate_pair(truth: &[f64], pred: &[f64]) -> Result<()> {
    if truth.is_empty()
        || truth.len() != pred.len()
        || truth.iter().chain(pred).any(|v| !v.is_finite())
    {
        return Err(MetricError::new(
            "expected same-shape nonempty finite inputs",
        ));
    }
    Ok(())
}

pub fn continuous_ranked_probability_score(truth: &[f64], forecasts: &[Vec<f64>]) -> Result<f64> {
    let members = forecasts.first().map_or(0, Vec::len);
    if truth.len() != forecasts.len()
        || members < 2
        || truth.iter().any(|v| !v.is_finite())
        || forecasts
            .iter()
            .any(|row| row.len() != members || row.iter().any(|v| !v.is_finite()))
    {
        return Err(MetricError::new(
            "CRPS requires one target per forecast row and at least two finite ensemble members",
        ));
    }
    let members = members as f64;
    let mut sorted = Vec::with_capacity(members as usize);
    let mut total = 0.0;
    for (&target, row) in truth.iter().zip(forecasts) {
        sorted.clear();
        sorted.extend_from_slice(row);
        sorted.sort_unstable_by(f64::total_cmp);
        let deviation = sorted
            .iter()
            .map(|value| (value - target).abs() / members)
            .sum::<f64>();
        // Every gap belongs to all pairs with members on opposite sides of it.
        let spread = sorted
            .windows(2)
            .enumerate()
            .map(|(index, pair)| {
                let left = (index + 1) as f64 / members;
                (pair[1] - pair[0]) * left * (1.0 - left)
            })
            .sum::<f64>();
        total += deviation - spread;
    }
    Ok(total / truth.len() as f64)
}

pub fn critical_success_index(
    truth: &[f64],
    pred: &[f64],
    shape: &[usize],
    threshold: f64,
    keep_dim: Option<usize>,
) -> Result<Vec<f64>> {
    validate_pair(truth, pred)?;
    if shape
        .iter()
        .try_fold(1usize, |n, axis| n.checked_mul(*axis))
        != Some(truth.len())
        || threshold.is_nan()
    {
        return Err(MetricError::new(
            "CSI requires a matching shape and numeric threshold",
        ));
    }
    let (groups, stride) = match keep_dim {
        Some(dim) if dim >= shape.len() => {
            return Err(MetricError::new("keep_sequence_dim is out of bounds"))
        }
        Some(dim) if shape.len() > 1 => (shape[dim], shape[dim + 1..].iter().product()),
        _ => (1, 1),
    };
    let mut counts = vec![(0usize, 0usize); groups];
    for (index, (&y, &p)) in truth.iter().zip(pred).enumerate() {
        let matches = &mut counts[(index / stride) % groups];
        let target = y >= threshold;
        let forecast = p >= threshold;
        matches.0 += usize::from(target && forecast);
        matches.1 += usize::from(target || forecast);
    }
    Ok(counts
        .into_iter()
        .map(|(hits, union)| {
            if union == 0 {
                0.0
            } else {
                hits as f64 / union as f64
            }
        })
        .collect())
}

#[derive(Clone, Copy)]
pub enum Divergence {
    KullbackLeibler,
    JensenShannon,
}

pub fn distribution_divergence(
    kind: Divergence,
    p: &[Vec<f64>],
    q: &[Vec<f64>],
    log_prob: bool,
) -> Result<Vec<f64>> {
    let categories = p.first().map_or(0, Vec::len);
    let valid = |value: f64| {
        if log_prob {
            value.is_finite() || value == f64::NEG_INFINITY
        } else {
            value.is_finite() && value >= 0.0
        }
    };
    if p.len() != q.len()
        || categories == 0
        || p.iter()
            .chain(q)
            .any(|row| row.len() != categories || row.iter().any(|value| !valid(*value)))
    {
        return Err(MetricError::new(
            "divergence requires matching nonempty matrices of probabilities or log probabilities",
        ));
    }
    Ok(p.iter()
        .zip(q)
        .map(|(p, q)| {
            if log_prob {
                p.iter()
                    .zip(q)
                    .map(|(&p, &q)| match kind {
                        Divergence::KullbackLeibler => p.exp() * (p - q),
                        Divergence::JensenShannon => {
                            let center = p.max(q);
                            let mixture = if center.is_finite() {
                                center + (-((p - q).abs())).exp().ln_1p() - std::f64::consts::LN_2
                            } else {
                                center
                            };
                            0.5 * (p.exp() * (p - mixture) + q.exp() * (q - mixture))
                        }
                    })
                    .sum()
            } else {
                let p_sum = p.iter().sum::<f64>();
                let q_sum = q.iter().sum::<f64>();
                p.iter()
                    .zip(q)
                    .map(|(&p, &q)| {
                        let p = p / p_sum;
                        let q = q / q_sum;
                        let xlog_ratio =
                            |a: f64, b: f64| if a == 0.0 { 0.0 } else { a * (a / b).ln() };
                        match kind {
                            Divergence::KullbackLeibler => xlog_ratio(p, q),
                            Divergence::JensenShannon => {
                                let mixture = (p + q) / 2.0;
                                0.5 * (xlog_ratio(p, mixture) + xlog_ratio(q, mixture))
                            }
                        }
                    })
                    .sum()
            }
        })
        .collect())
}

pub fn minkowski_distance(truth: &[f64], pred: &[f64], p: f64) -> Result<f64> {
    validate_pair(truth, pred)?;
    if p.is_nan() || p < 1.0 {
        return Err(MetricError::new("Minkowski p must be at least one"));
    }
    Ok(truth
        .iter()
        .zip(pred)
        .map(|(y, p_hat)| (y - p_hat).abs().powf(p))
        .sum::<f64>()
        .powf(1.0 / p))
}

#[derive(Clone, Copy)]
pub enum Normalization {
    Mean,
    Range,
    Std,
    L2,
}

pub fn normalized_root_mean_squared_error(
    truth: &[f64],
    pred: &[f64],
    outputs: usize,
    normalization: Normalization,
) -> Result<Vec<f64>> {
    validate_pair(truth, pred)?;
    let rows = row_count(truth, outputs)?;
    Ok((0..outputs)
        .map(|column| {
            let target = || truth.iter().skip(column).step_by(outputs).copied();
            let errors = target().zip(pred.iter().skip(column).step_by(outputs));
            let rss = errors.map(|(y, p)| (y - p).powi(2)).sum::<f64>();
            let mean = || target().sum::<f64>() / rows;
            let denom = match normalization {
                Normalization::Mean => mean(),
                Normalization::Range => {
                    let (min, max) = target()
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), y| {
                            (min.min(y), max.max(y))
                        });
                    max - min
                }
                Normalization::Std => {
                    let mean = mean();
                    (target().map(|y| (y - mean).powi(2)).sum::<f64>() / rows).sqrt()
                }
                Normalization::L2 => target().map(|y| y * y).sum::<f64>().sqrt(),
            };
            (rss / rows).sqrt() / denom
        })
        .collect())
}

fn row_count(truth: &[f64], outputs: usize) -> Result<f64> {
    if outputs == 0 || !truth.len().is_multiple_of(outputs) {
        return Err(MetricError::new("num_outputs must divide the input length"));
    }
    Ok((truth.len() / outputs) as f64)
}

pub fn relative_squared_error(
    truth: &[f64],
    pred: &[f64],
    outputs: usize,
    squared: bool,
) -> Result<f64> {
    validate_pair(truth, pred)?;
    let rows = row_count(truth, outputs)?;
    let scores = (0..outputs).map(|column| {
        let mut total = 0.0;
        let mut total_squared = 0.0;
        let mut error = 0.0;
        for (&y, &p) in truth.iter().zip(pred).skip(column).step_by(outputs) {
            total += y;
            total_squared += y * y;
            error += (y - p).powi(2);
        }
        let score = error / (total_squared - total * total / rows).max(f64::EPSILON);
        if squared {
            score
        } else {
            score.sqrt()
        }
    });
    Ok(scores.sum::<f64>() / outputs as f64)
}

pub fn weighted_mean_absolute_percentage_error(truth: &[f64], pred: &[f64]) -> Result<f64> {
    validate_pair(truth, pred)?;
    let absolute_error = truth
        .iter()
        .zip(pred)
        .map(|(y, p)| (y - p).abs())
        .sum::<f64>();
    let scale = truth.iter().map(|y| y.abs()).sum::<f64>();
    Ok(absolute_error / scale.max(1.17e-6))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(value: f64, expected: f64) {
        assert!(
            (value - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "{value} != {expected}"
        );
    }

    #[test]
    fn torch_forecast_and_distance_oracles() {
        let ensemble = [vec![3.0, 1.0, 2.0], vec![1.0, 2.0, 2.0]];
        close(
            continuous_ranked_probability_score(&[2.0, 4.0], &ensemble).unwrap(),
            1.1666666666666667,
        );
        let truth = [0., 1., 4., 4., 4., 0.];
        let pred = [0., 4., 5., 6., 1., 0.];
        for (axis, scores) in [
            (None, vec![0.5]),
            (Some(0), vec![0.5, 0.5]),
            (Some(1), vec![1., 0., 1.]),
        ] {
            assert_eq!(
                critical_success_index(&truth, &pred, &[2, 3], 4., axis).unwrap(),
                scores
            );
        }
        assert_eq!(
            critical_success_index(&truth[..3], &pred[..3], &[3], 4., Some(0)).unwrap(),
            [0.5]
        );
        let cube_true = [truth, pred].concat();
        let cube_pred = [pred, truth].concat();
        assert_eq!(
            critical_success_index(&cube_true, &cube_pred, &[2, 2, 3], 4., Some(1)).unwrap(),
            [0.5, 0.5]
        );
        close(
            minkowski_distance(&truth, &pred, 3.0).unwrap(),
            3.9790572078963917,
        );
        assert_eq!(
            minkowski_distance(&truth, &pred, f64::INFINITY).unwrap(),
            1.0
        );
    }

    #[test]
    fn torch_distribution_oracles() {
        let p = [vec![2., 1., 1.], vec![0., 2., 6.]];
        let q = [vec![1., 1., 2.], vec![4., 2., 2.]];
        let ln2 = std::f64::consts::LN_2;
        let p_log = [vec![-ln2, -ln2]];
        let q_log = [vec![-2.0 * ln2, 0.75_f64.ln()]];
        let p_log_zero = [vec![0.0, f64::NEG_INFINITY]];
        let disjoint = [vec![1.0, 0.0], vec![0.0, 1.0]];
        for (kind, expected, log_expected) in [
            (
                Divergence::KullbackLeibler,
                [0.17328679513998632, 0.8239592165010823],
                0.14384103622589045,
            ),
            (
                Divergence::JensenShannon,
                [0.04247475919884931, 0.2386928131105548],
                0.03382207556860525,
            ),
        ] {
            for (value, expected) in distribution_divergence(kind, &p, &q, false)
                .unwrap()
                .into_iter()
                .zip(expected)
            {
                close(value, expected);
            }
            close(
                distribution_divergence(kind, &p_log, &q_log, true).unwrap()[0],
                log_expected,
            );
            assert!(distribution_divergence(kind, &p_log_zero, &q_log, true).unwrap()[0].is_nan());
        }
        assert_eq!(
            distribution_divergence(
                Divergence::KullbackLeibler,
                &disjoint[..1],
                &disjoint[1..],
                false
            )
            .unwrap(),
            [f64::INFINITY]
        );
        close(
            distribution_divergence(
                Divergence::JensenShannon,
                &disjoint[..1],
                &disjoint[1..],
                false,
            )
            .unwrap()[0],
            ln2,
        );
    }

    #[test]
    fn torch_normalized_error_oracles() {
        let truth = [1., 4., 3., -2., 8., -5.];
        let pred = [2., 3., 2., 0., 10., -4.];
        for (normalization, single, multiple) in [
            (
                Normalization::Mean,
                0.9428090415820635,
                [
                    std::f64::consts::FRAC_1_SQRT_2 * 0.5,
                    -std::f64::consts::SQRT_2,
                ],
            ),
            (
                Normalization::Range,
                0.10878565864408424,
                [0.20203050891044216, 0.15713484026367724],
            ),
            (
                Normalization::Std,
                0.33725965639160566,
                [0.4803844614152615, 0.37796447300922725],
            ),
            (
                Normalization::L2,
                0.12964074471043288,
                [0.1643989873053573, 0.21081851067789195],
            ),
        ] {
            close(
                normalized_root_mean_squared_error(&truth, &pred, 1, normalization).unwrap()[0],
                single,
            );
            for (value, expected) in
                normalized_root_mean_squared_error(&truth, &pred, 2, normalization)
                    .unwrap()
                    .into_iter()
                    .zip(multiple)
            {
                close(value, expected);
            }
        }
        close(
            relative_squared_error(&truth, &pred, 2, true).unwrap(),
            0.18681318681318682,
        );
        close(
            relative_squared_error(&truth, &pred, 2, false).unwrap(),
            0.4291744672122443,
        );
        assert_eq!(
            relative_squared_error(&[1., 1.], &[0., 2.], 1, true).unwrap(),
            9007199254740992.0
        );
        close(
            weighted_mean_absolute_percentage_error(&truth, &pred).unwrap(),
            0.34782608695652173,
        );
        close(
            weighted_mean_absolute_percentage_error(&[0., 0.], &[0., 1.]).unwrap(),
            854700.8547008546,
        );
    }
}
