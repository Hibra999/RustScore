//! Association coefficients for categorical observations and multi-rater agreement.

use crate::{MetricError, Result};
use std::collections::BTreeMap;

/// Nominal association computed for a pair of categorical variables.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Association {
    CramersV { bias_correction: bool },
    PearsonsContingencyCoefficient,
    TheilsU,
    TschuprowsT { bias_correction: bool },
}

#[derive(Default)]
struct Contingency {
    n: usize,
    rows: BTreeMap<i64, usize>,
    cols: BTreeMap<i64, usize>,
    counts: BTreeMap<(i64, i64), usize>,
}

impl Contingency {
    fn new(x: &[Option<i64>], y: &[Option<i64>]) -> Result<Self> {
        if x.is_empty() || x.len() != y.len() {
            return Err(MetricError::new(
                "categorical variables must have the same nonzero length",
            ));
        }
        let mut table = Self::default();
        for (&left, &right) in x.iter().zip(y) {
            if let (Some(a), Some(b)) = (left, right) {
                table.n += 1;
                *table.rows.entry(a).or_default() += 1;
                *table.cols.entry(b).or_default() += 1;
                *table.counts.entry((a, b)).or_default() += 1;
            }
        }
        Ok(table)
    }

    fn phi_squared(&self, yates: bool) -> f64 {
        if self.n == 0 {
            return f64::NAN;
        }
        if self.rows.len() <= 1 || self.cols.len() <= 1 {
            return 0.0;
        }
        if yates && self.rows.len() == 2 && self.cols.len() == 2 {
            let mut sum = 0.0;
            for (&left, &row_mass) in &self.rows {
                for (&right, &col_mass) in &self.cols {
                    let expected = row_mass as f64 * (col_mass as f64 / self.n as f64);
                    let count = self.counts.get(&(left, right)).copied().unwrap_or(0) as f64;
                    sum += ((count - expected).abs() - 0.5).max(0.0).powi(2) / expected;
                }
            }
            return sum / self.n as f64;
        }
        // Expanding chi-square avoids storing or visiting cells with zero counts.
        let ratio = self
            .counts
            .iter()
            .map(|(&(left, right), &count)| {
                (count as f64 / self.rows[&left] as f64) * (count as f64 / self.cols[&right] as f64)
            })
            .sum::<f64>();
        (ratio - 1.0).max(0.0)
    }

    fn directional_theil(&self) -> (f64, f64) {
        if self.n == 0 {
            return (0.0, 0.0);
        }
        let n = self.n as f64;
        let information = self
            .counts
            .iter()
            .map(|(&(left, right), &count)| {
                let count = count as f64;
                count / n
                    * ((count * n) / (self.rows[&left] as f64 * self.cols[&right] as f64)).ln()
            })
            .sum::<f64>();
        let normalized = |marginals: &BTreeMap<i64, usize>| {
            if marginals.len() < 2 {
                0.0
            } else {
                let entropy = marginals
                    .values()
                    .map(|&count| {
                        let p = count as f64 / n;
                        -p * p.ln()
                    })
                    .sum::<f64>();
                (information / entropy).clamp(0.0, 1.0)
            }
        };
        (normalized(&self.rows), normalized(&self.cols))
    }

    fn score(&self, association: Association) -> f64 {
        let (cramer, corrected) = match association {
            Association::TheilsU => return self.directional_theil().0,
            Association::PearsonsContingencyCoefficient => {
                let phi = self.phi_squared(false);
                return (phi / (1.0 + phi)).sqrt();
            }
            Association::CramersV { bias_correction } => (true, bias_correction),
            Association::TschuprowsT { bias_correction } => (false, bias_correction),
        };
        if self.rows.len() <= 1 || self.cols.len() <= 1 {
            return f64::NAN;
        }
        let mut phi = self.phi_squared(corrected);
        let mut rows = (self.rows.len() - 1) as f64;
        let mut cols = (self.cols.len() - 1) as f64;
        if corrected {
            let samples = (self.n - 1) as f64;
            phi = (phi - rows * cols / samples).max(0.0);
            rows -= rows * rows / samples;
            cols -= cols * cols / samples;
        }
        let denominator = if cramer {
            rows.min(cols)
        } else {
            (rows * cols).sqrt()
        };
        if denominator <= 0.0 {
            return f64::NAN;
        }
        (phi / denominator).sqrt().clamp(0.0, 1.0)
    }
}

/// Compute a nominal coefficient. Drop paired observations if either category is missing.
/// Theil's U measures the first variable conditioned on the second.
pub fn association(x: &[Option<i64>], y: &[Option<i64>], metric: Association) -> Result<f64> {
    Ok(Contingency::new(x, y)?.score(metric))
}

/// Evaluate all pairs of categorical columns, with ones on the matrix diagonal.
pub fn association_matrix(
    columns: &[Vec<Option<i64>>],
    metric: Association,
) -> Result<Vec<Vec<f64>>> {
    let height = columns.first().map_or(0, Vec::len);
    if height == 0 || columns.iter().any(|column| column.len() != height) {
        return Err(MetricError::new(
            "nominal data must be a nonempty rectangular matrix",
        ));
    }
    let width = columns.len();
    let mut matrix = vec![vec![1.0; width]; width];
    for i in 0..width {
        for j in i + 1..width {
            let table = Contingency::new(&columns[i], &columns[j])?;
            if metric == Association::TheilsU {
                (matrix[i][j], matrix[j][i]) = table.directional_theil();
            } else {
                let score = table.score(metric);
                matrix[i][j] = score;
                matrix[j][i] = score;
            }
        }
    }
    Ok(matrix)
}

/// Fleiss kappa from rows of category counts, using the TorchMetrics denominator guard.
/// The largest row sum supplies the rater count, including for unequal row sums.
pub fn fleiss_kappa(ratings: &[Vec<usize>]) -> Result<f64> {
    let categories = ratings.first().map_or(0, Vec::len);
    if categories == 0 || ratings.iter().any(|row| row.len() != categories) {
        return Err(MetricError::new(
            "ratings must be a nonempty rectangular count matrix",
        ));
    }
    let mut raters = 0;
    for row in ratings {
        let count = row
            .iter()
            .try_fold(0_usize, |total, &count| total.checked_add(count))
            .ok_or_else(|| MetricError::new("rater count exceeds the supported integer range"))?;
        raters = raters.max(count);
    }
    if raters < 2 {
        return Ok(f64::NAN);
    }
    let raters = raters as f64;
    let samples = ratings.len() as f64;
    let mut marginals = vec![0.0; categories];
    let mut agreement = 0.0;
    for row in ratings {
        let mut squares = 0.0;
        for (marginal, &count) in marginals.iter_mut().zip(row) {
            let count = count as f64;
            *marginal += (count / raters) / samples;
            squares += count.powi(2);
        }
        agreement += ((squares - raters) / (raters * (raters - 1.0))) / samples;
    }
    let chance = marginals
        .iter()
        .map(|probability| probability.powi(2))
        .sum::<f64>();
    Ok((agreement - chance) / (1.0 - chance + 1e-5))
}

/// Fleiss kappa from a row-major sample-by-category-by-rater score tensor.
/// For each sample and rater, use the first category with the highest finite score.
pub fn fleiss_kappa_from_probabilities(
    scores: &[f64],
    samples: usize,
    categories: usize,
    raters: usize,
) -> Result<f64> {
    if samples == 0
        || categories == 0
        || raters == 0
        || samples
            .checked_mul(categories)
            .and_then(|size| size.checked_mul(raters))
            != Some(scores.len())
        || scores.iter().any(|score| !score.is_finite())
    {
        return Err(MetricError::new(
            "expected finite scores in a nonempty sample by category by rater tensor",
        ));
    }
    let mut ratings = vec![vec![0; categories]; samples];
    for (counts, grid) in ratings
        .iter_mut()
        .zip(scores.chunks_exact(categories * raters))
    {
        for rater in 0..raters {
            let mut winner = 0;
            for category in 1..categories {
                if grid[category * raters + rater] > grid[winner * raters + rater] {
                    winner = category;
                }
            }
            counts[winner] += 1;
        }
    }
    fleiss_kappa(&ratings)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels(values: &[i64]) -> Vec<Option<i64>> {
        values.iter().copied().map(Some).collect()
    }

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn nominal_coefficients_match_contingency_formulas() {
        let x = labels(&[0, 0, 0, 0, 1, 1, 1, 1]);
        let y = labels(&[0, 0, 0, 1, 0, 1, 1, 1]);
        close(
            association(
                &x,
                &y,
                Association::CramersV {
                    bias_correction: false,
                },
            )
            .unwrap(),
            0.5,
        );
        close(
            association(
                &x,
                &y,
                Association::TschuprowsT {
                    bias_correction: false,
                },
            )
            .unwrap(),
            0.5,
        );
        close(
            association(&x, &y, Association::PearsonsContingencyCoefficient).unwrap(),
            0.2_f64.sqrt(),
        );
        close(
            association(
                &x,
                &x,
                Association::CramersV {
                    bias_correction: true,
                },
            )
            .unwrap(),
            (47.0_f64 / 96.0).sqrt(),
        );
        close(
            association(
                &x,
                &x,
                Association::TschuprowsT {
                    bias_correction: true,
                },
            )
            .unwrap(),
            (47.0_f64 / 96.0).sqrt(),
        );
    }

    #[test]
    fn theil_is_directional_and_missing_is_pairwise() {
        let x = labels(&[0, 0, 0, 0, 1, 1, 1, 1]);
        let y = labels(&[0, 0, 1, 1, 2, 2, 2, 2]);
        let matrix = association_matrix(&[x, y], Association::TheilsU).unwrap();
        close(matrix[0][1], 1.0);
        close(matrix[1][0], 2.0 / 3.0);
        let a = [Some(0), None, Some(1), None];
        let b = [Some(1), Some(0), Some(0), None];
        close(association(&a, &b, Association::TheilsU).unwrap(), 1.0);
        close(
            association(&[None; 4], &b, Association::TheilsU).unwrap(),
            0.0,
        );
        assert!(
            association(&[None; 4], &b, Association::PearsonsContingencyCoefficient)
                .unwrap()
                .is_nan()
        );
    }

    #[test]
    fn fleiss_supports_reported_counts_and_score_tensors() {
        let ratings = vec![vec![3, 0], vec![0, 3], vec![2, 1]];
        let expected = 22.0 / (40.0 + 81.0e-5);
        close(fleiss_kappa(&ratings).unwrap(), expected);
        let scores = [
            1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0,
            1.0,
        ];
        close(
            fleiss_kappa_from_probabilities(&scores, 3, 2, 3).unwrap(),
            expected,
        );
        let uneven = vec![vec![2, 0], vec![0, 1]];
        close(fleiss_kappa(&uneven).unwrap(), -0.0625 / (0.6875 + 1e-5));
        assert!(fleiss_kappa(&[vec![1, 0]]).unwrap().is_nan());
    }
}
