//! Paired agreement and statistical comparisons of prediction outputs.

use crate::{MetricError, Result};

/// Exact paired agreement of two finite collections of labels.
pub fn prediction_agreement<T: PartialEq>(first: &[T], second: &[T]) -> Result<f64> {
    if first.len() != second.len() || first.is_empty() {
        return Err(MetricError::new(
            "compare two equally sized nonempty prediction sets",
        ));
    }
    let equal = first.iter().zip(second).filter(|(a, b)| a == b).count();
    Ok(equal as f64 / first.len() as f64)
}

/// Paired McNemar chi-square statistic without a continuity correction, and its p-value.
pub fn mcnemar<T: PartialEq>(first: &[T], second: &[T], reference: &[T]) -> Result<[f64; 2]> {
    if first.len() != second.len() || first.len() != reference.len() || reference.is_empty() {
        return Err(MetricError::new(
            "McNemar needs equally sized nonempty paired predictions and labels",
        ));
    }
    let mut discordant = [0usize; 2];
    for ((a, b), truth) in first.iter().zip(second).zip(reference) {
        let actual = a == truth;
        let predicted = b == truth;
        if actual != predicted {
            discordant[usize::from(predicted)] += 1;
        }
    }
    let [b, c] = discordant;
    if b + c == 0 {
        return Err(MetricError::new(
            "McNemar requires at least one disagreement in correctness",
        ));
    }
    let statistic = (b as f64 - c as f64).powi(2) / (b + c) as f64;
    Ok([statistic, libm::erfc((statistic * 0.5).sqrt())])
}

/// Two-sided Wilcoxon signed-rank test with SciPy's automatic method selection.
pub fn wilcoxon(first: &[f64], second: &[f64]) -> Result<[f64; 2]> {
    if first.len() != second.len() || first.is_empty() {
        return Err(MetricError::new(
            "Wilcoxon needs equally sized nonempty pairs",
        ));
    }
    if first.iter().chain(second).any(|x| !x.is_finite()) {
        return Err(MetricError::new("Wilcoxon scores must be finite"));
    }
    let already_paired = |(a, b): (&f64, &f64)| a - b;
    let factor = if first
        .iter()
        .zip(second)
        .map(already_paired)
        .any(f64::is_infinite)
    {
        0.5
    } else {
        1.0
    };
    let mut differences = first
        .iter()
        .zip(second)
        .filter_map(|(a, b)| {
            let difference = a * factor - b * factor;
            (difference != 0.0).then_some(difference)
        })
        .collect::<Vec<_>>();
    differences.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    let mut ranks = Vec::with_capacity(differences.len());
    let mut plus = 0.0;
    let mut tie_correction = 0.0;
    let mut start = 0;
    while start < differences.len() {
        let end =
            start + differences[start..].partition_point(|x| x.abs() == differences[start].abs());
        let count = (end - start) as f64;
        let rank_twice = start + end + 1;
        tie_correction += count * (count - 1.0) * (count + 1.0);
        for &d in &differences[start..end] {
            let value = rank_twice as f64 * 0.5;
            if d > 0.0 {
                plus += value;
            }
            ranks.push(rank_twice);
        }
        start = end;
    }
    let n = differences.len() as f64;
    let total = n * (n + 1.0) * 0.5;
    let statistic = plus.min(total - plus);
    let exact = first.len() <= 13
        || first.len() <= 50 && first.len() == differences.len() && tie_correction == 0.0;
    let p_value = if exact {
        exact_two_sided(&ranks, (2.0 * plus) as usize)
    } else {
        let variance = (n * (n + 1.0) * (2.0 * n + 1.0) - tie_correction * 0.5) / 24.0;
        libm::erfc((plus - total * 0.5).abs() / (2.0 * variance).sqrt())
    };
    Ok([statistic, p_value])
}

fn exact_two_sided(ranks: &[usize], observed: usize) -> f64 {
    let total = ranks.iter().sum::<usize>();
    let mut probability = vec![0.0; total + 1];
    probability[0] = 1.0;
    let mut seen = 0;
    for &rank in ranks {
        for index in (0..=seen).rev() {
            let half = probability[index] * 0.5;
            probability[index] = half;
            probability[index + rank] += half;
        }
        seen += rank;
    }
    let lower = probability[..=observed].iter().sum::<f64>();
    let upper = probability[observed..].iter().sum::<f64>();
    (2.0 * lower.min(upper)).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_tests_match_reference_fixtures() {
        assert_eq!(
            prediction_agreement(&[0, 1, 1], &[0, 1, 2]).unwrap(),
            2.0 / 3.0
        );
        let [stat, p] = mcnemar(&[1, 0, 0], &[0, 1, 1], &[1, 0, 0]).unwrap();
        assert_eq!(stat, 3.0);
        assert!((p - 0.08326451666355042).abs() < 1e-14);
        assert!(mcnemar(&[1, 0], &[1, 0], &[1, 0]).is_err());
        assert_eq!(
            wilcoxon(&[2., 1., -1., -3., 0.], &[0.; 5]).unwrap(),
            [4.5, 1.]
        );
        assert_eq!(wilcoxon(&[0.; 4], &[0.; 4]).unwrap(), [0., 1.]);
        assert!(wilcoxon(&[0.; 22], &[0.; 22]).unwrap()[1].is_nan());
        let [stat, p] = wilcoxon(&[1.; 24], &[0.; 24]).unwrap();
        assert_eq!(stat, 0.0);
        assert!((p - 9.633570086430965e-7).abs() < 1e-16);
    }
}
