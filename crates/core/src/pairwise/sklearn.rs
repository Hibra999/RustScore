//! Dense scikit-learn pairwise dispatch and nearest row reductions.

use super::{dot, euclidean, haversine, manhattan, nan_euclidean, normalized, Matrices, Rows};
use crate::{MetricError, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Distance {
    Euclidean { squared: bool },
    NaNEuclidean { squared: bool, missing: f64 },
    Manhattan,
    Haversine,
    Cosine,
    Minkowski { p: f64 },
    Chebyshev,
    Hamming,
    Canberra,
}

impl Distance {
    fn checked_matrices<'a>(self, x: &'a Rows, y: Option<&'a Rows>) -> Result<Matrices<'a>> {
        let input = if let Self::NaNEuclidean { missing, .. } = self {
            if missing.is_infinite() {
                return Err(MetricError::new("missing_values must be NaN or finite"));
            }
            Matrices::new(
                x,
                y,
                |value| value.is_finite() || (missing.is_nan() && value.is_nan()),
                "input matrices must contain finite numbers or the selected missing marker",
            )?
        } else {
            Matrices::finite(x, y)?
        };
        match self {
            Self::Haversine if input.features != 2 => {
                Err(MetricError::new("haversine requires exactly two features"))
            }
            Self::Minkowski { p } if p.is_nan() || p <= 0.0 => {
                Err(MetricError::new("Minkowski p must be positive"))
            }
            _ => Ok(input),
        }
    }

    fn between(self, a: &[f64], b: &[f64]) -> f64 {
        let pairs = || a.iter().zip(b);
        match self {
            Self::Euclidean { squared: false } => euclidean(a, b, 1.0),
            Self::Euclidean { squared: true } => euclidean(a, b, 1.0).powi(2),
            Self::NaNEuclidean { squared, missing } => nan_euclidean(a, b, squared, missing),
            Self::Manhattan => manhattan(a, b, 1.0),
            Self::Haversine => haversine(a, b),
            Self::Cosine => (1.0 - dot(a, b)).clamp(0.0, 2.0),
            Self::Minkowski { p } if p.is_finite() => {
                let differences = pairs().map(|(a, b)| (a - b).abs());
                let max = differences.clone().fold(0.0, f64::max);
                if max == 0.0 || max.is_infinite() {
                    return max;
                }
                max * differences
                    .map(|delta| (delta / max).powf(p))
                    .sum::<f64>()
                    .powf(p.recip())
            }
            Self::Minkowski { .. } | Self::Chebyshev => {
                pairs().map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
            }
            Self::Hamming => pairs().filter(|(a, b)| a != b).count() as f64 / a.len() as f64,
            Self::Canberra => pairs()
                .filter(|(a, b)| **a != 0.0 || **b != 0.0)
                .map(|(a, b)| (a - b).abs() / (a.abs() + b.abs()))
                .sum(),
        }
    }

    fn use_rows<T>(
        self,
        x: &Rows,
        y: Option<&Rows>,
        process: impl FnOnce(&Rows, &Rows, bool) -> T,
    ) -> Result<T> {
        let input = self.checked_matrices(x, y)?;
        if self != Self::Cosine {
            return Ok(process(input.x, input.y, input.same));
        }
        let left: Vec<_> = input.x.iter().map(|row| normalized(row)).collect();
        if input.same {
            return Ok(process(&left, &left, true));
        }
        let right: Vec<_> = input.y.iter().map(|row| normalized(row)).collect();
        Ok(process(&left, &right, false))
    }

    /// Distance from every row of X to every row of Y, or to X itself.
    pub fn matrix(self, x: &Rows, y: Option<&Rows>) -> Result<Vec<Vec<f64>>> {
        self.use_rows(x, y, |x, y, same| {
            x.iter()
                .enumerate()
                .map(|(i, a)| {
                    y.iter()
                        .enumerate()
                        .map(|(j, b)| {
                            if same && i == j && !matches!(self, Self::NaNEuclidean { .. }) {
                                0.0
                            } else {
                                self.between(a, b)
                            }
                        })
                        .collect()
                })
                .collect()
        })
    }

    /// Return the first closest candidate per query, without making a distance matrix.
    pub fn nearest(self, query: &Rows, candidates: &Rows) -> Result<(Vec<usize>, Vec<f64>)> {
        let distance = |a: &[f64], b: &[f64]| {
            if matches!(self, Self::Euclidean { .. }) {
                return a
                    .iter()
                    .zip(b)
                    .map(|(left, right)| (left - right).powi(2))
                    .sum();
            }
            self.between(a, b)
        };
        self.use_rows(query, Some(candidates), |query, candidates, _| {
            query
                .iter()
                .map(|row| {
                    let mut best = (0, distance(row, &candidates[0]));
                    for (index, candidate) in candidates.iter().enumerate().skip(1) {
                        if best.1.is_nan() {
                            break;
                        }
                        let current = distance(row, candidate);
                        if current < best.1 || current.is_nan() {
                            best = (index, current);
                        }
                    }
                    if self == (Self::Euclidean { squared: false }) {
                        best.1 = best.1.sqrt();
                    }
                    best
                })
                .unzip()
        })
    }
}

/// Polynomial kernel with the finite parameters of scikit-learn's dispatcher.
pub fn polynomial_kernel(
    x: &Rows,
    y: Option<&Rows>,
    degree: f64,
    gamma: Option<f64>,
    coef0: f64,
) -> Result<Vec<Vec<f64>>> {
    let input = Matrices::finite(x, y)?;
    let gamma = gamma.unwrap_or(1.0 / input.features as f64);
    if !degree.is_finite() || !gamma.is_finite() || !coef0.is_finite() {
        return Err(MetricError::new("degree, gamma, and coef0 must be finite"));
    }
    Ok(super::polynomial_scores(&input, degree, gamma, coef0))
}

/// Sigmoid kernel with the finite parameters of scikit-learn's dispatcher.
pub fn sigmoid_kernel(
    x: &Rows,
    y: Option<&Rows>,
    gamma: Option<f64>,
    coef0: f64,
) -> Result<Vec<Vec<f64>>> {
    let input = Matrices::finite(x, y)?;
    let gamma = gamma.unwrap_or(1.0 / input.features as f64);
    if !gamma.is_finite() || !coef0.is_finite() {
        return Err(MetricError::new("gamma and coef0 must be finite"));
    }
    Ok(super::sigmoid_scores(&input, gamma, coef0))
}

/// RBF or Laplacian kernel; finite negative gamma reverses the exponential decay.
pub fn exponential_kernel(
    x: &Rows,
    y: Option<&Rows>,
    gamma: Option<f64>,
    rbf: bool,
) -> Result<Vec<Vec<f64>>> {
    let Some(gamma) = gamma.filter(|gamma| *gamma < 0.0) else {
        return if rbf {
            super::rbf_kernel(x, y, gamma)
        } else {
            super::laplacian_kernel(x, y, gamma)
        };
    };
    if !gamma.is_finite() {
        return Err(MetricError::new("gamma must be finite"));
    }
    let input = Matrices::finite(x, y)?;
    Ok(input.pairwise(|left, right| {
        let distance = if rbf {
            euclidean(left, right, 1.0).powi(2)
        } else {
            manhattan(left, right, 1.0)
        };
        (-gamma * distance).exp()
    }))
}

/// Chi-square kernel with the finite gamma accepted by scikit-learn's dispatcher.
pub fn chi2_kernel(x: &Rows, y: Option<&Rows>, gamma: f64) -> Result<Vec<Vec<f64>>> {
    if !gamma.is_finite() {
        return Err(MetricError::new("gamma must be finite"));
    }
    super::chi2_kernel_finite(x, y, gamma)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_uses_first_tie_and_preserves_first_nan() {
        let query = [vec![0.0, f64::NAN], vec![2.0, 2.0]];
        let candidates = [vec![1.0, 1.0], vec![f64::NAN, 2.0], vec![1.0, 1.0]];
        let metric = Distance::NaNEuclidean {
            squared: false,
            missing: f64::NAN,
        };
        let (index, distance) = metric.nearest(&query, &candidates).unwrap();
        assert_eq!(index, vec![1, 1]);
        assert!(distance[0].is_nan());
        assert_eq!(distance[1], 0.0);
        let ties = [vec![0.0, 1.0], vec![1.0, 0.0]];
        let (index, distance) = Distance::Manhattan
            .nearest(&[vec![0.0, 0.0]], &ties)
            .unwrap();
        assert_eq!((index, distance), (vec![0], vec![1.0]));
    }
}
