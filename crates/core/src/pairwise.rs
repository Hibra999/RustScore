//! Dense pairwise distances and kernels.

use crate::{MetricError, Result};

pub mod sklearn;
pub mod torch;

type Rows = [Vec<f64>];

struct Matrices<'a> {
    x: &'a Rows,
    y: &'a Rows,
    features: usize,
    same: bool,
}

impl<'a> Matrices<'a> {
    fn new(
        x: &'a Rows,
        y: Option<&'a Rows>,
        valid: impl Fn(f64) -> bool,
        value_error: &str,
    ) -> Result<Self> {
        let y = y.unwrap_or(x);
        let same = std::ptr::eq(x, y);
        let features = x.first().map_or(0, Vec::len);
        if features == 0 || y.is_empty() {
            return Err(MetricError::new(
                "input matrices must have at least one row and feature",
            ));
        }
        for row in x
            .iter()
            .chain(y.iter().take(if same { 0 } else { y.len() }))
        {
            if row.len() != features {
                return Err(MetricError::new(
                    "input matrices must be rectangular and have the same feature count",
                ));
            }
            if row.iter().copied().any(|value| !valid(value)) {
                return Err(MetricError::new(value_error));
            }
        }
        Ok(Self {
            x,
            y,
            features,
            same,
        })
    }

    fn finite(x: &'a Rows, y: Option<&'a Rows>) -> Result<Self> {
        Self::new(
            x,
            y,
            f64::is_finite,
            "input matrices must contain finite numbers",
        )
    }

    fn pairwise(&self, metric: impl Fn(&[f64], &[f64]) -> f64) -> Vec<Vec<f64>> {
        self.x
            .iter()
            .map(|a| self.y.iter().map(|b| metric(a, b)).collect())
            .collect()
    }

    fn paired(&self, metric: impl Fn(&[f64], &[f64]) -> f64) -> Result<Vec<f64>> {
        if self.x.len() != self.y.len() {
            return Err(MetricError::new(
                "paired input matrices must have the same row count",
            ));
        }
        Ok(self
            .x
            .iter()
            .zip(self.y)
            .map(|(a, b)| metric(a, b))
            .collect())
    }
}

pub(crate) fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .fold(0.0, |sum, (&left, &right)| left.mul_add(right, sum))
}

fn scaled_difference(left: f64, right: f64, scale: f64) -> f64 {
    if scale == 0.0 {
        return 0.0;
    }
    let difference = left - right;
    if difference.is_finite() {
        difference * scale
    } else if scale < 1.0 {
        left * scale - right * scale
    } else {
        difference
    }
}

fn euclidean(left: &[f64], right: &[f64], scale: f64) -> f64 {
    left.iter().zip(right).fold(0.0, |norm, (&a, &b)| {
        norm.hypot(scaled_difference(a, b, scale))
    })
}

fn manhattan(left: &[f64], right: &[f64], scale: f64) -> f64 {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| scaled_difference(a, b, scale).abs())
        .sum()
}

fn gamma_or_default(gamma: Option<f64>, default: f64) -> Result<f64> {
    let gamma = gamma.unwrap_or(default);
    if gamma < 0.0 || !gamma.is_finite() {
        return Err(MetricError::new("gamma must be nonnegative and finite"));
    }
    Ok(gamma)
}

fn shifted_dot(left: &[f64], right: &[f64], gamma: f64, coef0: f64) -> f64 {
    if gamma == 0.0 {
        coef0
    } else {
        gamma.mul_add(dot(left, right), coef0)
    }
}

pub(crate) fn normalized(row: &[f64]) -> Vec<f64> {
    let scale = row.iter().map(|value| value.abs()).fold(0.0, f64::max);
    if scale == 0.0 {
        return row.to_vec();
    }
    let scaled_norm = row
        .iter()
        .map(|value| (value / scale).powi(2))
        .sum::<f64>()
        .sqrt();
    // Match scikit-learn's normalization of dense float64 rows with near-zero norm.
    if scale * scaled_norm < 10.0 * f64::EPSILON {
        return row.to_vec();
    }
    row.iter()
        .map(|value| (value / scale) / scaled_norm)
        .collect()
}

/// Euclidean distances, optionally squared.
pub fn euclidean_distances(x: &Rows, y: Option<&Rows>, squared: bool) -> Result<Vec<Vec<f64>>> {
    Ok(Matrices::finite(x, y)?.pairwise(|left, right| {
        let distance = euclidean(left, right, 1.0);
        if squared {
            distance.powi(2)
        } else {
            distance
        }
    }))
}

/// Euclidean distances over features present in both rows, scaled by their coverage.
/// Pairs with no shared features return NaN.
pub fn nan_euclidean_distances(
    x: &Rows,
    y: Option<&Rows>,
    squared: bool,
    missing_values: f64,
) -> Result<Vec<Vec<f64>>> {
    if missing_values.is_infinite() {
        return Err(MetricError::new(
            "missing_values must be NaN or a finite number",
        ));
    }
    let nan_marker = missing_values.is_nan();
    let matrices = Matrices::new(
        x,
        y,
        |value| value.is_finite() || (nan_marker && value.is_nan()),
        "input matrices must contain finite numbers or the selected missing marker",
    )?;
    Ok(matrices.pairwise(|left, right| nan_euclidean(left, right, squared, missing_values)))
}

fn nan_euclidean(left: &[f64], right: &[f64], squared: bool, missing: f64) -> f64 {
    let present = |value: f64| {
        if missing.is_nan() {
            !value.is_nan()
        } else {
            value != missing
        }
    };
    let mut overlap = 0;
    let mut norm = 0.0_f64;
    for (&a, &b) in left.iter().zip(right) {
        if present(a) && present(b) {
            overlap += 1;
            norm = norm.hypot(a - b);
        }
    }
    if overlap == 0 {
        return f64::NAN;
    }
    let weighted = norm * (left.len() as f64 / overlap as f64).sqrt();
    if squared {
        weighted.powi(2)
    } else {
        weighted
    }
}

/// Angular separation of latitude/longitude rows in radians.
pub fn haversine_distances(x: &Rows, y: Option<&Rows>) -> Result<Vec<Vec<f64>>> {
    let matrices = Matrices::finite(x, y)?;
    if matrices.features != 2 {
        return Err(MetricError::new(
            "haversine requires exactly two features per row",
        ));
    }
    Ok(matrices.pairwise(haversine))
}

fn haversine(left: &[f64], right: &[f64]) -> f64 {
    let half_latitude = (right[0] * 0.5 - left[0] * 0.5).sin();
    let half_longitude = (right[1] * 0.5 - left[1] * 0.5).sin();
    let haversine = (half_latitude.powi(2)
        + left[0].cos() * right[0].cos() * half_longitude.powi(2))
    .clamp(0.0, 1.0);
    2.0 * haversine.sqrt().atan2((1.0 - haversine).sqrt())
}

/// Manhattan (L1) distance for each combination of feature rows.
pub fn manhattan_distances(x: &Rows, y: Option<&Rows>) -> Result<Vec<Vec<f64>>> {
    Ok(Matrices::finite(x, y)?.pairwise(|left, right| manhattan(left, right, 1.0)))
}

/// Euclidean distance for matching row positions.
pub fn paired_euclidean_distances(x: &Rows, y: &Rows) -> Result<Vec<f64>> {
    Matrices::finite(x, Some(y))?.paired(|left, right| euclidean(left, right, 1.0))
}

/// Manhattan distance for matching row positions.
pub fn paired_manhattan_distances(x: &Rows, y: &Rows) -> Result<Vec<f64>> {
    Matrices::finite(x, Some(y))?.paired(|left, right| manhattan(left, right, 1.0))
}

/// Half the squared Euclidean distance between normalized rows at matching positions.
pub fn paired_cosine_distances(x: &Rows, y: &Rows) -> Result<Vec<f64>> {
    Matrices::finite(x, Some(y))?
        .paired(|left, right| euclidean(&normalized(left), &normalized(right), 1.0).powi(2) * 0.5)
}

fn cosine_scores(matrices: &Matrices<'_>) -> Vec<Vec<f64>> {
    let x: Vec<_> = matrices.x.iter().map(|row| normalized(row)).collect();
    let y: Vec<_> = if matrices.same {
        Vec::new()
    } else {
        matrices.y.iter().map(|row| normalized(row)).collect()
    };
    let right = if matrices.same { &x } else { &y };
    x.iter()
        .map(|a| right.iter().map(|b| dot(a, b)).collect())
        .collect()
}

/// Dot product between L2-normalized feature rows.
pub fn cosine_similarity(x: &Rows, y: Option<&Rows>) -> Result<Vec<Vec<f64>>> {
    Ok(cosine_scores(&Matrices::finite(x, y)?))
}

/// One minus cosine similarity. The diagonal is zero for self-comparisons.
pub fn cosine_distances(x: &Rows, y: Option<&Rows>) -> Result<Vec<Vec<f64>>> {
    let matrices = Matrices::finite(x, y)?;
    let mut distances = cosine_scores(&matrices);
    for (i, row) in distances.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = if matrices.same && i == j {
                0.0
            } else {
                (1.0 - *value).clamp(0.0, 2.0)
            };
        }
    }
    Ok(distances)
}

/// Dot product for each pair of feature rows.
pub fn linear_kernel(x: &Rows, y: Option<&Rows>) -> Result<Vec<Vec<f64>>> {
    Ok(Matrices::finite(x, y)?.pairwise(dot))
}

/// Raised shifted dot product. Nonintegral powers of negative bases return NaN.
pub fn polynomial_kernel(
    x: &Rows,
    y: Option<&Rows>,
    degree: f64,
    gamma: Option<f64>,
    coef0: f64,
) -> Result<Vec<Vec<f64>>> {
    if !degree.is_finite() || degree < 1.0 || !coef0.is_finite() {
        return Err(MetricError::new(
            "degree must be finite and at least one, and coef0 must be finite",
        ));
    }
    let matrices = Matrices::finite(x, y)?;
    let gamma = gamma_or_default(gamma, 1.0 / matrices.features as f64)?;
    Ok(polynomial_scores(&matrices, degree, gamma, coef0))
}

fn polynomial_scores(
    matrices: &Matrices<'_>,
    degree: f64,
    gamma: f64,
    coef0: f64,
) -> Vec<Vec<f64>> {
    matrices.pairwise(|left, right| shifted_dot(left, right, gamma, coef0).powf(degree))
}

/// Hyperbolic tangent of the scaled and shifted dot product.
pub fn sigmoid_kernel(
    x: &Rows,
    y: Option<&Rows>,
    gamma: Option<f64>,
    coef0: f64,
) -> Result<Vec<Vec<f64>>> {
    if !coef0.is_finite() {
        return Err(MetricError::new("coef0 must be finite"));
    }
    let matrices = Matrices::finite(x, y)?;
    let gamma = gamma_or_default(gamma, 1.0 / matrices.features as f64)?;
    Ok(sigmoid_scores(&matrices, gamma, coef0))
}

fn sigmoid_scores(matrices: &Matrices<'_>, gamma: f64, coef0: f64) -> Vec<Vec<f64>> {
    matrices.pairwise(|left, right| shifted_dot(left, right, gamma, coef0).tanh())
}

/// Radial basis function kernel with squared Euclidean distances.
pub fn rbf_kernel(x: &Rows, y: Option<&Rows>, gamma: Option<f64>) -> Result<Vec<Vec<f64>>> {
    let matrices = Matrices::finite(x, y)?;
    let scale = gamma_or_default(gamma, 1.0 / matrices.features as f64)?.sqrt();
    Ok(matrices.pairwise(|left, right| (-euclidean(left, right, scale).powi(2)).exp()))
}

/// Laplacian kernel with Manhattan distances.
pub fn laplacian_kernel(x: &Rows, y: Option<&Rows>, gamma: Option<f64>) -> Result<Vec<Vec<f64>>> {
    let matrices = Matrices::finite(x, y)?;
    let gamma = gamma_or_default(gamma, 1.0 / matrices.features as f64)?;
    Ok(matrices.pairwise(|left, right| (-manhattan(left, right, gamma)).exp()))
}

fn chi2_input<'a>(x: &'a Rows, y: Option<&'a Rows>) -> Result<Matrices<'a>> {
    Matrices::new(
        x,
        y,
        |value| value.is_finite() && value >= 0.0,
        "chi-square inputs must be finite and nonnegative",
    )
}

fn chi2_distance(left: &[f64], right: &[f64], scale: f64) -> f64 {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| {
            let largest = a.max(b);
            if largest == 0.0 || scale == 0.0 {
                return 0.0;
            }
            let difference = (a - b).abs();
            let normalized = (difference / largest) / (1.0 + a.min(b) / largest);
            (difference * normalized) * scale
        })
        .sum()
}

/// Negative additive chi-square distance for histograms or nonnegative feature rows.
pub fn additive_chi2_kernel(x: &Rows, y: Option<&Rows>) -> Result<Vec<Vec<f64>>> {
    Ok(chi2_input(x, y)?.pairwise(|left, right| -chi2_distance(left, right, 1.0)))
}

/// Exponentiated additive chi-square kernel.
pub fn chi2_kernel(x: &Rows, y: Option<&Rows>, gamma: f64) -> Result<Vec<Vec<f64>>> {
    if gamma <= 0.0 || !gamma.is_finite() {
        return Err(MetricError::new("gamma must be positive and finite"));
    }
    chi2_kernel_finite(x, y, gamma)
}

fn chi2_kernel_finite(x: &Rows, y: Option<&Rows>, gamma: f64) -> Result<Vec<Vec<f64>>> {
    Ok(chi2_input(x, y)?.pairwise(|left, right| (-chi2_distance(left, right, gamma)).exp()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(value: f64, expected: f64) {
        assert!((value - expected).abs() < 1e-12, "{value} != {expected}");
    }

    #[test]
    fn paired_and_cartesian_distances() {
        let x = [vec![0.0, 0.0], vec![3.0, 4.0]];
        let y = [vec![0.0, 0.0], vec![6.0, 8.0]];
        assert_eq!(
            euclidean_distances(&x, Some(&y), false).unwrap(),
            vec![vec![0.0, 10.0], vec![5.0, 5.0]]
        );
        assert_eq!(
            euclidean_distances(&x, None, true).unwrap(),
            vec![vec![0.0, 25.0], vec![25.0, 0.0]]
        );
        assert_eq!(
            manhattan_distances(&x, Some(&y)).unwrap(),
            vec![vec![0.0, 14.0], vec![7.0, 7.0]]
        );
        assert_eq!(paired_euclidean_distances(&x, &y).unwrap(), vec![0.0, 5.0]);
        assert_eq!(paired_manhattan_distances(&x, &y).unwrap(), vec![0.0, 7.0]);
        assert!(paired_manhattan_distances(&x, &y[..1]).is_err());
        assert!(euclidean_distances(&x, Some(&[vec![1.0]]), false).is_err());
        assert!(manhattan_distances(&[vec![1.0], vec![]], None).is_err());
        assert!(manhattan_distances(&[vec![f64::INFINITY]], None).is_err());
    }

    #[test]
    fn nan_distance_scales_overlap_and_retains_no_overlap_nan() {
        let x = [vec![3.0, f64::NAN, 4.0], vec![f64::NAN; 3]];
        let y = [vec![3.0, 0.0, 0.0]];
        let result = nan_euclidean_distances(&x, Some(&y), true, f64::NAN).unwrap();
        close(result[0][0], 24.0);
        assert!(result[1][0].is_nan());
        let values = [vec![3.0, -1.0, 4.0], vec![3.0, 0.0, 0.0]];
        let result = nan_euclidean_distances(&values, None, false, -1.0).unwrap();
        close(result[0][1], 24.0_f64.sqrt());
        assert_eq!(result[0][1], result[1][0]);
        assert!(nan_euclidean_distances(&x, None, false, -1.0).is_err());
    }

    #[test]
    fn cosine_metrics_preserve_zero_row_conventions() {
        let x = [vec![0.0, 0.0], vec![0.0, 0.0], vec![6.0, 8.0]];
        let y = [vec![3.0, 4.0], vec![0.0, 0.0], vec![-3.0, -4.0]];
        assert_eq!(
            cosine_similarity(&x[..2], None).unwrap(),
            vec![vec![0.0; 2]; 2]
        );
        assert_eq!(
            cosine_distances(&x[..2], None).unwrap(),
            vec![vec![0.0, 1.0], vec![1.0, 0.0]]
        );
        assert_eq!(
            cosine_distances(&x[..1], Some(&y[1..2])).unwrap(),
            vec![vec![1.0]]
        );
        for (score, expected) in paired_cosine_distances(&x, &y)
            .unwrap()
            .into_iter()
            .zip([0.5, 0.0, 2.0])
        {
            close(score, expected);
        }
        close(cosine_similarity(&x, Some(&y)).unwrap()[2][2], -1.0);
    }

    #[test]
    fn haversine_uses_radians_and_two_coordinates() {
        let x = [vec![0.0, 0.0]];
        let y = [
            vec![0.0, std::f64::consts::PI],
            vec![std::f64::consts::FRAC_PI_2, 0.0],
        ];
        let angular = haversine_distances(&x, Some(&y)).unwrap();
        close(angular[0][0], std::f64::consts::PI);
        close(angular[0][1], std::f64::consts::FRAC_PI_2);
        assert!(haversine_distances(&[vec![0.0; 3]], None).is_err());
    }

    #[test]
    fn kernels_match_hand_calculated_values_and_defaults() {
        let x = [vec![1.0, 2.0], vec![0.0, 0.0]];
        let y = [vec![3.0, 4.0]];
        assert_eq!(
            linear_kernel(&x, Some(&y)).unwrap(),
            vec![vec![11.0], vec![0.0]]
        );
        close(
            polynomial_kernel(&x, Some(&y), 3.0, None, 1.0).unwrap()[0][0],
            6.5_f64.powi(3),
        );
        close(
            sigmoid_kernel(&x, Some(&y), None, 1.0).unwrap()[0][0],
            6.5_f64.tanh(),
        );
        close(
            rbf_kernel(&x, Some(&y), None).unwrap()[0][0],
            (-4.0_f64).exp(),
        );
        close(
            laplacian_kernel(&x, Some(&y), None).unwrap()[0][0],
            (-2.0_f64).exp(),
        );
        close(
            additive_chi2_kernel(&x, Some(&y)).unwrap()[0][0],
            -5.0 / 3.0,
        );
        close(
            chi2_kernel(&x, Some(&y), 1.0).unwrap()[0][0],
            (-5.0_f64 / 3.0).exp(),
        );
        assert!(chi2_kernel(&x, None, 0.0).is_err());
        assert_eq!(
            additive_chi2_kernel(&x[1..], None).unwrap(),
            vec![vec![0.0]]
        );
        assert!(additive_chi2_kernel(&[vec![-1.0, 0.0]], Some(&y)).is_err());
        assert!(rbf_kernel(&x, None, Some(-1.0)).is_err());
        assert!(polynomial_kernel(&x, None, 1.5, Some(0.0), -1.0).unwrap()[0][0].is_nan());
        assert!(polynomial_kernel(&x, None, 0.5, None, 1.0).is_err());
    }

    #[test]
    fn kernels_apply_small_gamma_before_large_distance_can_overflow() {
        let x = [vec![1e155]];
        let y = [vec![0.0]];
        let gamma = 1e-320_f64;
        close(
            rbf_kernel(&x, Some(&y), Some(gamma)).unwrap()[0][0],
            (-(1e155 * gamma.sqrt()).powi(2)).exp(),
        );
        assert_eq!(rbf_kernel(&x, Some(&y), Some(0.0)).unwrap()[0][0], 1.0);
    }
}
