//! Correlation and agreement scores for paired observations.

use crate::{MetricError, Result};

pub mod scipy;
pub mod torch;

fn validate(a: &[f64], b: &[f64]) -> Result<()> {
    if a.len() != b.len() || a.len() < 2 || a.iter().chain(b).any(|v| !v.is_finite()) {
        return Err(MetricError::new(
            "correlations need at least two paired finite observations",
        ));
    }
    Ok(())
}

fn centered(input: &[f64]) -> Vec<f64> {
    let anchor = input[0];
    let factor = if input.iter().any(|&value| (value - anchor).is_infinite()) {
        0.5
    } else {
        1.0
    };
    let delta = |value: f64| value * factor - anchor * factor;
    let scale = input
        .iter()
        .map(|&value| delta(value).abs())
        .fold(0.0, f64::max);
    if scale == 0.0 {
        return vec![0.0; input.len()];
    }
    let mean = input
        .iter()
        .map(|&value| (delta(value) / scale) / input.len() as f64)
        .sum::<f64>();
    input
        .iter()
        .map(|&value| delta(value) / scale - mean)
        .collect()
}

fn centered_sums(a: &[f64], b: &[f64]) -> (f64, f64, f64) {
    a.iter()
        .zip(b)
        .fold((0.0, 0.0, 0.0), |(xx, yy, xy), (&x, &y)| {
            (xx + x * x, yy + y * y, xy + x * y)
        })
}

pub fn pearson(a: &[f64], b: &[f64]) -> Result<f64> {
    validate(a, b)?;
    let (xx, yy, xy) = centered_sums(&centered(a), &centered(b));
    Ok((xy / (xx.sqrt() * yy.sqrt())).clamp(-1.0, 1.0))
}

fn order(values: &[f64]) -> Vec<usize> {
    let mut indices = (0..values.len()).collect::<Vec<_>>();
    indices.sort_unstable_by(|&left, &right| values[left].total_cmp(&values[right]));
    indices
}

fn ranks(values: &[f64]) -> Vec<f64> {
    let mut result = vec![0.0; values.len()];
    let indices = order(values);
    let mut start = 0;
    while start < indices.len() {
        let end =
            start + indices[start..].partition_point(|&i| values[i] == values[indices[start]]);
        let rank = (start as f64 + (end - 1) as f64) * 0.5;
        for &i in &indices[start..end] {
            result[i] = rank;
        }
        start = end;
    }
    result
}

pub fn spearman(a: &[f64], b: &[f64]) -> Result<f64> {
    validate(a, b)?;
    pearson(&ranks(a), &ranks(b))
}

/// Lin's concordance with sample covariance by default and optional population covariance.
pub fn concordance(a: &[f64], b: &[f64], sample: bool) -> Result<f64> {
    validate(a, b)?;
    let scale = a
        .iter()
        .chain(b)
        .map(|value| value.abs())
        .fold(0.0, f64::max);
    if scale == 0.0 {
        return Ok(f64::NAN);
    }
    let size = a.len() as f64;
    let x = a.iter().map(|value| value / scale).collect::<Vec<_>>();
    let y = b.iter().map(|value| value / scale).collect::<Vec<_>>();
    let x_mean = x.iter().map(|value| value / size).sum::<f64>();
    let y_mean = y.iter().map(|value| value / size).sum::<f64>();
    let x = x
        .into_iter()
        .map(|value| value - x_mean)
        .collect::<Vec<_>>();
    let y = y
        .into_iter()
        .map(|value| value - y_mean)
        .collect::<Vec<_>>();
    let (xx, yy, xy) = centered_sums(&x, &y);
    if sample && (xx == 0.0 || yy == 0.0) {
        return Ok(f64::NAN);
    }
    let denominator = xx + yy + (size - f64::from(u8::from(sample))) * (x_mean - y_mean).powi(2);
    Ok((2.0 * xy / denominator).clamp(-1.0, 1.0))
}

#[derive(Clone, Copy)]
pub enum KendallVariant {
    A,
    AWithTies,
    B,
    C,
}

/// Kendall ordinal association with exact tie accounting and O(n log n) counting.
pub fn kendall(a: &[f64], b: &[f64], variant: KendallVariant) -> Result<f64> {
    validate(a, b)?;
    let n = a.len();
    let (rank_b, ties_b, unique_b) = groups(b, &order(b));
    let indices = order(a);
    let (_, ties_a, unique_a) = groups(a, &indices);
    let mut seen = vec![0usize; unique_b + 1];
    let (mut concordant, mut discordant) = (0.0, 0.0);
    let mut start = 0;
    while start < n {
        let end = start + indices[start..].partition_point(|&i| a[i] == a[indices[start]]);
        for &i in &indices[start..end] {
            let rank = rank_b[i];
            concordant += prefix_count(&seen, rank - 1) as f64;
            discordant += (start - prefix_count(&seen, rank)) as f64;
        }
        for &i in &indices[start..end] {
            let mut rank = rank_b[i];
            while rank < seen.len() {
                seen[rank] += 1;
                rank += 1 << rank.trailing_zeros();
            }
        }
        start = end;
    }
    let pairs = pair_count(n);
    let scale = match variant {
        KendallVariant::A => concordant + discordant,
        KendallVariant::AWithTies => pairs,
        KendallVariant::B => ((pairs - ties_a) * (pairs - ties_b)).sqrt(),
        KendallVariant::C => {
            let groups = unique_a.min(unique_b) as f64;
            (n as f64).powi(2) * (groups - 1.0) / (2.0 * groups)
        }
    };
    Ok(((concordant - discordant) / scale).clamp(-1.0, 1.0))
}

fn groups(values: &[f64], indices: &[usize]) -> (Vec<usize>, f64, usize) {
    let mut ranks = vec![0; values.len()];
    let (mut ties, mut n_groups, mut start) = (0.0, 0, 0);
    while start < indices.len() {
        let end =
            start + indices[start..].partition_point(|&i| values[i] == values[indices[start]]);
        n_groups += 1;
        ties += pair_count(end - start);
        for &i in &indices[start..end] {
            ranks[i] = n_groups;
        }
        start = end;
    }
    (ranks, ties, n_groups)
}

fn prefix_count(tree: &[usize], mut index: usize) -> usize {
    let mut count = 0;
    while index > 0 {
        count += tree[index];
        index &= index - 1;
    }
    count
}

fn pair_count(size: usize) -> f64 {
    size as f64 * (size.saturating_sub(1) as f64) * 0.5
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn correlations_scale_and_handle_ties() {
        let a = [1.0, 2.0, 2.0, 4.0];
        let b = [3.0, 4.0, 1.0, 2.0];
        assert!((spearman(&a, &b).unwrap() + 0.31622776601683794).abs() < 1e-12);
        assert!((kendall(&a, &b, KendallVariant::B).unwrap() + 1.0 / 30.0f64.sqrt()).abs() < 1e-12);
        assert!((pearson(&[-1e308, 1e308], &[1e308, -1e308]).unwrap() + 1.0).abs() < 1e-15);
        assert!(kendall(&a, &[0.0; 4], KendallVariant::B).unwrap().is_nan());
    }
}
