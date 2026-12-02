//! Generative image metrics on precomputed features or classifier outputs.

use crate::{MetricError, Result};

mod frechet;

pub use frechet::{frechet_inception_distance, memorization_informed_frechet_inception_distance};

fn dimensions(rows: &[Vec<f64>], min_samples: usize) -> Result<usize> {
    let columns = rows.first().map_or(0, Vec::len);
    if rows.len() < min_samples || columns == 0 {
        return Err(MetricError::new(format!(
            "expected at least {min_samples} sample rows and one feature column"
        )));
    }
    if rows
        .iter()
        .any(|row| row.len() != columns || row.iter().any(|value| !value.is_finite()))
    {
        return Err(MetricError::new(
            "feature rows must have equal width and finite values",
        ));
    }
    Ok(columns)
}

fn shared_width(real: &[Vec<f64>], generated: &[Vec<f64>]) -> Result<usize> {
    let width = dimensions(real, 2)?;
    if width != dimensions(generated, 2)? {
        return Err(MetricError::new(
            "both feature matrices must have the same column count",
        ));
    }
    Ok(width)
}

fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(MetricError::new("metric exceeds the finite f64 range"))
    }
}

fn mean_std(values: &[f64], sample: bool) -> Result<[f64; 2]> {
    let mean = finite(values.iter().map(|value| value / values.len() as f64).sum())?;
    let deviation = if values.len() == 1 {
        0.0
    } else {
        let scale = ((values.len() - usize::from(sample)) as f64).sqrt();
        finite(
            values
                .iter()
                .fold(0.0_f64, |norm, value| norm.hypot((value - mean) / scale)),
        )?
    };
    Ok([mean, deviation])
}

// SplitMix64 supplies a stable seedable stream for the small sampling API.
struct Sampling(u64);

impl Sampling {
    fn index(&mut self, upper: usize) -> usize {
        let upper = upper as u64;
        let cutoff = upper.wrapping_neg() % upper;
        loop {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
            let mut bits = self.0;
            bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d049bb133111eb);
            bits ^= bits >> 31;
            if bits >= cutoff {
                return (bits % upper) as usize;
            }
        }
    }

    fn permute_prefix(&mut self, indices: &mut [usize], count: usize) {
        for index in 0..count {
            let offset = self.index(indices.len() - index);
            indices.swap(index, index + offset);
        }
    }
}

/// Polynomial kernel parameters and optional resampling for KID.
#[derive(Clone, Copy, Debug)]
pub struct KidOptions {
    pub degree: i32,
    pub gamma: Option<f64>,
    pub coef: f64,
    pub subsets: usize,
    pub subset_size: Option<usize>,
    pub seed: u64,
}

impl Default for KidOptions {
    fn default() -> Self {
        Self {
            degree: 3,
            gamma: None,
            coef: 1.0,
            subsets: 1,
            subset_size: None,
            seed: 0,
        }
    }
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(&left, &right)| left * right)
        .sum()
}

fn kid_score(
    real: &[Vec<f64>],
    generated: &[Vec<f64>],
    real_indices: &[usize],
    generated_indices: &[usize],
    kernel: impl Fn(&[f64], &[f64]) -> f64,
) -> Result<f64> {
    let within = |features: &[Vec<f64>], indices: &[usize]| {
        let count = indices.len() as f64;
        let scale = 2.0 / (count * (count - 1.0));
        let mut total = 0.0;
        for (position, &left) in indices.iter().enumerate() {
            for &right in &indices[position + 1..] {
                total += kernel(&features[left], &features[right]) * scale;
            }
        }
        total
    };
    let mut cross = 0.0;
    let scale = 2.0 / (real_indices.len() as f64 * generated_indices.len() as f64);
    for &left in real_indices {
        for &right in generated_indices {
            cross += kernel(&real[left], &generated[right]) * scale;
        }
    }
    finite(within(real, real_indices) + within(generated, generated_indices) - cross)
}

/// Unbiased polynomial MMD squared on feature rows, returning `[mean, population_std]`.
/// With a subset size, each subset is sampled independently without replacement per group.
pub fn kernel_inception_distance(
    real: &[Vec<f64>],
    generated: &[Vec<f64>],
    options: KidOptions,
) -> Result<[f64; 2]> {
    let width = shared_width(real, generated)?;
    let gamma = options.gamma.unwrap_or_else(|| 1.0 / width as f64);
    if options.degree < 1
        || !gamma.is_finite()
        || gamma <= 0.0
        || !options.coef.is_finite()
        || options.coef < 0.0
    {
        return Err(MetricError::new(
            "KID requires a positive degree and gamma and a nonnegative coef",
        ));
    }
    if options.subsets == 0 {
        return Err(MetricError::new("subsets must be positive"));
    }
    let kernel = |left: &[f64], right: &[f64]| {
        (gamma * dot(left, right) + options.coef).powi(options.degree)
    };
    let mut real_indices: Vec<_> = (0..real.len()).collect();
    let mut generated_indices: Vec<_> = (0..generated.len()).collect();
    let Some(size) = options.subset_size else {
        return Ok([
            kid_score(real, generated, &real_indices, &generated_indices, kernel)?,
            0.0,
        ]);
    };
    if size < 2 || size > real.len().min(generated.len()) {
        return Err(MetricError::new(
            "subset_size must be at least two and no larger than either sample count",
        ));
    }
    if size == real.len() && size == generated.len() {
        return Ok([
            kid_score(real, generated, &real_indices, &generated_indices, kernel)?,
            0.0,
        ]);
    }
    let mut sampling = Sampling(options.seed);
    let mut scores = Vec::new();
    scores
        .try_reserve_exact(options.subsets)
        .map_err(|_| MetricError::new("cannot allocate KID subset results"))?;
    for _ in 0..options.subsets {
        if size < real_indices.len() {
            sampling.permute_prefix(&mut real_indices, size);
        }
        if size < generated_indices.len() {
            sampling.permute_prefix(&mut generated_indices, size);
        }
        scores.push(kid_score(
            real,
            generated,
            &real_indices[..size],
            &generated_indices[..size],
            kernel,
        )?);
    }
    mean_std(&scores, false)
}

fn probabilities(row: &[f64], from_logits: bool) -> Result<Vec<f64>> {
    let mut values = if from_logits {
        let highest = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        row.iter()
            .map(|&value| (value - highest).exp())
            .collect::<Vec<_>>()
    } else {
        if row.iter().any(|value| !(0.0..=1.0).contains(value)) {
            return Err(MetricError::new(
                "classifier probabilities must lie in [0, 1]",
            ));
        }
        row.to_vec()
    };
    let sum = values.iter().sum::<f64>();
    if !from_logits && (sum - 1.0).abs() > 1e-6 {
        return Err(MetricError::new(
            "each classifier probability row must sum to one",
        ));
    }
    for value in &mut values {
        *value /= sum;
    }
    Ok(values)
}

/// Inception Score on precomputed logits or probabilities.
/// Returns `[mean, sample_std]` over balanced splits. A single split has deviation zero.
/// A seed shuffles input rows before splitting. With no seed, splits follow input order.
pub fn inception_score(
    scores: &[Vec<f64>],
    from_logits: bool,
    splits: usize,
    seed: Option<u64>,
) -> Result<[f64; 2]> {
    let width = dimensions(scores, 1)?;
    if splits == 0 || splits > scores.len() {
        return Err(MetricError::new(
            "splits must be between one and the sample count",
        ));
    }
    let inputs = scores
        .iter()
        .map(|row| probabilities(row, from_logits))
        .collect::<Result<Vec<_>>>()?;
    let mut indices: Vec<_> = (0..scores.len()).collect();
    if let Some(seed) = seed {
        Sampling(seed).permute_prefix(&mut indices, scores.len());
    }
    let mut results = Vec::with_capacity(splits);
    let (base, remainder) = (scores.len() / splits, scores.len() % splits);
    let mut start = 0;
    for split in 0..splits {
        let count = base + usize::from(split < remainder);
        let indices = &indices[start..start + count];
        let mut marginal = vec![0.0; width];
        for &index in indices {
            for (&value, average) in inputs[index].iter().zip(&mut marginal) {
                *average += value / count as f64;
            }
        }
        let mut divergence = 0.0;
        for &index in indices {
            for (&value, &average) in inputs[index].iter().zip(&marginal) {
                if value > 0.0 && average > 0.0 {
                    divergence += value * (value.ln() - average.ln()) / count as f64;
                }
            }
        }
        results.push(finite(divergence.max(0.0).exp())?);
        start += count;
    }
    mean_std(&results, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kid_excludes_diagonals_and_supports_unequal_samples() {
        let real = vec![vec![0.0], vec![1.0]];
        let generated = vec![vec![1.0], vec![2.0]];
        assert_eq!(
            kernel_inception_distance(&real, &generated, KidOptions::default()).unwrap(),
            [9.5, 0.0]
        );
        assert_eq!(
            kernel_inception_distance(&real, &real, KidOptions::default()).unwrap(),
            [-3.5, 0.0]
        );
        let generated = vec![vec![1.0], vec![2.0], vec![3.0]];
        let result = kernel_inception_distance(
            &real,
            &generated,
            KidOptions {
                degree: 1,
                ..KidOptions::default()
            },
        )
        .unwrap();
        assert!((result[0] - 5.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn kid_subset_sampling_is_reproducible() {
        let real = vec![vec![0.0], vec![1.0], vec![2.0]];
        let generated = vec![vec![1.0], vec![2.0], vec![4.0]];
        let options = KidOptions {
            subset_size: Some(2),
            subsets: 8,
            seed: 23,
            ..KidOptions::default()
        };
        let first = kernel_inception_distance(&real, &generated, options).unwrap();
        assert_eq!(
            first,
            kernel_inception_distance(&real, &generated, options).unwrap()
        );
        assert!(first[1] > 0.0);
        assert!(kernel_inception_distance(
            &real,
            &generated,
            KidOptions {
                subset_size: Some(1),
                ..options
            }
        )
        .is_err());
    }

    #[test]
    fn inception_accepts_logits_and_zero_probabilities() {
        let probabilities = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        assert_eq!(
            inception_score(&probabilities, false, 1, None).unwrap(),
            [2.0, 0.0]
        );
        assert_eq!(
            inception_score(&probabilities, false, 2, Some(1)).unwrap(),
            [1.0, 0.0]
        );
        let logits = vec![vec![1000.0, 999.0], vec![-10.0, -11.0]];
        assert_eq!(inception_score(&logits, true, 1, None).unwrap(), [1.0, 0.0]);
        assert!(inception_score(&[vec![0.1, 0.0]], false, 1, None).is_err());
        assert!(inception_score(&logits, true, 3, None).is_err());
    }
}
