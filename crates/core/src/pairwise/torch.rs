//! TorchMetrics pairwise conventions for reductions and diagonals.

use super::{dot, euclidean, manhattan, Matrices, Rows};
use crate::{MetricError, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Metric {
    Cosine,
    Euclidean,
    Linear,
    Manhattan,
    Minkowski { exponent: f64 },
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Reduction {
    #[default]
    None,
    Sum,
    Mean,
}

#[derive(Debug, PartialEq)]
pub enum Output {
    Matrix(Vec<Vec<f64>>),
    Reduced(Vec<f64>),
}

pub(crate) fn unit_rows(rows: &Rows) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|row| {
            let scale = row.iter().map(|value| value.abs()).fold(0.0, f64::max);
            let norm = row
                .iter()
                .map(|value| (value / scale).powi(2))
                .sum::<f64>()
                .sqrt();
            row.iter().map(|value| (value / scale) / norm).collect()
        })
        .collect()
}

fn minkowski(left: &[f64], right: &[f64], exponent: f64) -> f64 {
    if exponent == 1.0 {
        return manhattan(left, right, 1.0);
    }
    if exponent == 2.0 {
        return euclidean(left, right, 1.0);
    }
    let differences = left.iter().zip(right).map(|(&a, &b)| (a - b).abs());
    let scale = differences.clone().fold(0.0, f64::max);
    if scale == 0.0 || scale.is_infinite() {
        return scale;
    }
    scale
        * differences
            .map(|delta| (delta / scale).powf(exponent))
            .sum::<f64>()
            .powf(exponent.recip())
}

/// Evaluate dense pairwise row scores. The default diagonal mask applies when `y` is omitted.
/// A reduction yields one value per row of `x`, including any zeros from masking.
pub fn evaluate(
    x: &Rows,
    y: Option<&Rows>,
    metric: Metric,
    reduction: Reduction,
    zero_diagonal: Option<bool>,
) -> Result<Output> {
    if let Metric::Minkowski { exponent } = metric {
        if !exponent.is_finite() || exponent < 1.0 {
            return Err(MetricError::new(
                "Minkowski exponent must be finite and at least one",
            ));
        }
    }
    let input = Matrices::finite(x, y)?;
    let zero_diagonal = zero_diagonal.unwrap_or(y.is_none());
    let (left_unit, right_unit);
    let (left_rows, right_rows) = if metric == Metric::Cosine {
        left_unit = unit_rows(input.x);
        if input.same {
            (left_unit.as_slice(), left_unit.as_slice())
        } else {
            right_unit = unit_rows(input.y);
            (left_unit.as_slice(), right_unit.as_slice())
        }
    } else {
        (input.x, input.y)
    };

    let rows = left_rows.iter().enumerate().map(|(i, left)| {
        right_rows.iter().enumerate().map(move |(j, right)| {
            if zero_diagonal && i == j {
                return 0.0;
            }
            match metric {
                Metric::Cosine | Metric::Linear => dot(left, right),
                Metric::Euclidean => euclidean(left, right, 1.0),
                Metric::Manhattan => manhattan(left, right, 1.0),
                Metric::Minkowski { exponent } => minkowski(left, right, exponent),
            }
        })
    });
    Ok(match reduction {
        Reduction::None => Output::Matrix(rows.map(Iterator::collect).collect()),
        Reduction::Sum => Output::Reduced(rows.map(Iterator::sum).collect()),
        Reduction::Mean => {
            let count = right_rows.len() as f64;
            Output::Reduced(rows.map(|row| row.sum::<f64>() / count).collect())
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_rectangular_diagonal_before_reduction() {
        let x = [vec![1.0], vec![2.0]];
        let y = [vec![3.0], vec![4.0], vec![5.0]];
        assert_eq!(
            evaluate(&x, Some(&y), Metric::Linear, Reduction::Sum, Some(true)).unwrap(),
            Output::Reduced(vec![9.0, 16.0])
        );
        assert_eq!(
            evaluate(&x, None, Metric::Linear, Reduction::None, None).unwrap(),
            Output::Matrix(vec![vec![0.0, 2.0], vec![2.0, 0.0]])
        );
    }

    #[test]
    fn cosine_uses_direction_of_small_vectors_and_preserves_undefined_zero_norm() {
        let x = [vec![1e-170, 0.0], vec![0.0, 0.0]];
        let Output::Matrix(result) =
            evaluate(&x, None, Metric::Cosine, Reduction::None, Some(false)).unwrap()
        else {
            panic!("the default output is a matrix");
        };
        assert_eq!(result[0][0], 1.0);
        assert!(result[0][1].is_nan());
    }
}
