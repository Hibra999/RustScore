//! Dense float64 correlation variants with TorchMetrics conventions.

use super::{centered_sums, ranks};
use crate::{MetricError, Result};

#[derive(Clone, Copy)]
pub enum Metric {
    Pearson,
    Spearman,
    Concordance,
}

pub fn coefficient(a: &[f64], b: &[f64], metric: Metric) -> Result<f64> {
    if a.is_empty() || a.len() != b.len() || a.iter().chain(b).any(|value| !value.is_finite()) {
        return Err(MetricError::new(
            "correlation inputs must contain paired finite observations",
        ));
    }
    let reference_ranks;
    let prediction_ranks;
    let (a, b) = if matches!(metric, Metric::Spearman) {
        reference_ranks = ranks(a);
        prediction_ranks = ranks(b);
        (reference_ranks.as_slice(), prediction_ranks.as_slice())
    } else {
        (a, b)
    };
    let n = a.len() as f64;
    let mean_a = a.iter().sum::<f64>() / n;
    let mean_b = b.iter().sum::<f64>() / n;
    let a: Vec<_> = a.iter().map(|value| value - mean_a).collect();
    let b: Vec<_> = b.iter().map(|value| value - mean_b).collect();
    let (sum_a, sum_b, sum_ab) = centered_sums(&a, &b);
    if matches!(metric, Metric::Spearman) {
        return Ok(
            ((sum_ab / n) / ((sum_a / n).sqrt() * (sum_b / n).sqrt() + 1e-6)).clamp(-1.0, 1.0),
        );
    }
    let var_a = sum_a / (n - 1.0);
    let var_b = sum_b / (n - 1.0);
    let max_abs_dev = |values: &[f64]| values.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let max_a = max_abs_dev(&a);
    let max_b = max_abs_dev(&b);
    let norm_var_a = var_a * max_a.powi(-2);
    let norm_var_b = var_b * max_b.powi(-2);
    let norm_cov = (sum_ab / (n - 1.0)) / (max_a * max_b);
    let bound = f64::EPSILON.sqrt();
    if norm_var_a < bound
        || norm_var_b < bound
        || [norm_var_a, norm_var_b, norm_cov]
            .iter()
            .any(|value| !value.is_finite())
    {
        return Ok(f64::NAN);
    }
    let pearson = (norm_cov / (norm_var_a * norm_var_b).sqrt()).clamp(-1.0, 1.0);
    Ok(if matches!(metric, Metric::Concordance) {
        (2.0 * pearson * var_a.sqrt() * var_b.sqrt()) / (var_a + var_b + (mean_a - mean_b).powi(2))
    } else {
        pearson
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn correlations_match_frozen_torch_float64() {
        let actual = [1.0, 2.0, 2.0, 4.0];
        let predicted = [3.0, 4.0, 1.0, 2.0];
        for (metric, expected) in [
            (Metric::Pearson, -0.30779350562554625),
            (Metric::Spearman, -0.3162274993503962),
            (Metric::Concordance, -0.3018867924528302),
        ] {
            assert!((coefficient(&actual, &predicted, metric).unwrap() - expected).abs() < 1e-12);
        }
        for metric in [Metric::Pearson, Metric::Concordance] {
            assert!(coefficient(&[5.0; 4], &predicted, metric).unwrap().is_nan());
            assert!(coefficient(&[1.0], &[2.0], metric).unwrap().is_nan());
        }
        assert_eq!(
            coefficient(&[5.0; 4], &predicted, Metric::Spearman).unwrap(),
            0.0
        );
        assert_eq!(coefficient(&[1.0], &[2.0], Metric::Spearman).unwrap(), 0.0);
        assert!(coefficient(&[1e-180, 2e-180], &[1.0, 2.0], Metric::Pearson)
            .unwrap()
            .is_nan());
    }
}
