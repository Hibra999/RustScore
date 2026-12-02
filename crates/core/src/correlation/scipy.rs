//! Pearson and Spearman tests for paired vectors using the SciPy conventions.

use super::{pearson, ranks};
use crate::{MetricError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Pearson,
    Spearman,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CorrelationTest {
    pub statistic: f64,
    pub pvalue: f64,
}

const UNDEFINED: CorrelationTest = CorrelationTest {
    statistic: f64::NAN,
    pvalue: f64::NAN,
};

fn safe_denominator(value: f64) -> f64 {
    if value.abs() < 1e-300 {
        1e-300_f64.copysign(value)
    } else {
        value
    }
}

// Lentz's method for the continued fraction of the regularized incomplete beta function.
fn beta_fraction(a: f64, b: f64, x: f64) -> f64 {
    let mut c = 1.0;
    let mut d = safe_denominator(1.0 - (a + b) * x / (a + 1.0)).recip();
    let mut ratio = d;
    let mut update = |coefficient: f64| {
        d = safe_denominator(1.0 + coefficient * d).recip();
        c = safe_denominator(1.0 + coefficient / c);
        let product = c * d;
        ratio *= product;
        product
    };
    for m in 1..=2048 {
        let m = m as f64;
        let step = a + 2.0 * m;
        update(m * (b - m) * x / ((step - 1.0) * step));
        let delta = update(-(a + m) * (a + b + m) * x / (step * (step + 1.0)));
        if (delta - 1.0).abs() <= 4.0 * f64::EPSILON {
            break;
        }
    }
    ratio
}

// Two-sided probability under Student's t with n-2 degrees of freedom. The
// Pearson null distribution gives the same expression after changing variables.
fn two_sided_pvalue(statistic: f64, samples: usize) -> f64 {
    let coefficient = statistic.abs();
    if coefficient.is_nan() {
        return f64::NAN;
    }
    if coefficient == 0.0 {
        return 1.0;
    }
    if coefficient == 1.0 {
        return 0.0;
    }
    let a = (samples as f64 - 2.0) * 0.5;
    let b = 0.5;
    let square = coefficient * coefficient;
    let x = (1.0 - coefficient) * (1.0 + coefficient);
    let log_x = if coefficient < 0.5 {
        (-square).ln_1p()
    } else {
        x.ln()
    };
    let log_factor =
        a * log_x + b * square.ln() + libm::lgamma(a + b) - libm::lgamma(a) - libm::lgamma(b);
    let pvalue = if x < (a + 1.0) / (a + b + 2.0) {
        (log_factor + beta_fraction(a, b, x).ln() - a.ln()).exp()
    } else {
        -(log_factor + beta_fraction(b, a, square).ln() - b.ln()).exp_m1()
    };
    pvalue.clamp(0.0, 1.0)
}

/// Correlation and two-sided p-value on vectors already converted to the desired precision.
pub fn correlation_test(
    actual: &[f64],
    prediction: &[f64],
    method: Method,
) -> Result<CorrelationTest> {
    if actual.len() != prediction.len() {
        return Err(MetricError::new(
            "correlation requires paired vectors of equal length",
        ));
    }
    let samples = actual.len();
    if samples < 2 {
        return match method {
            Method::Pearson => Err(MetricError::new(
                "Pearson correlation requires two or more samples",
            )),
            Method::Spearman => Ok(UNDEFINED),
        };
    }
    if actual.iter().chain(prediction).any(|value| value.is_nan())
        || actual.iter().all(|value| *value == actual[0])
        || prediction.iter().all(|value| *value == prediction[0])
        || (method == Method::Pearson
            && actual
                .iter()
                .chain(prediction)
                .any(|value| value.is_infinite()))
    {
        return Ok(UNDEFINED);
    }
    let statistic = match method {
        Method::Pearson if samples == 2 => {
            if (actual[0] < actual[1]) == (prediction[0] < prediction[1]) {
                1.0
            } else {
                -1.0
            }
        }
        Method::Pearson => pearson(actual, prediction)?,
        Method::Spearman => pearson(&ranks(actual), &ranks(prediction))?,
    };
    let pvalue = match (method, samples) {
        (Method::Pearson, 2) => 1.0,
        (Method::Spearman, 2) => f64::NAN,
        _ => two_sided_pvalue(statistic, samples),
    };
    Ok(CorrelationTest { statistic, pvalue })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn correlation_uses_two_sided_probability_and_small_sample_rules() {
        for method in [Method::Pearson, Method::Spearman] {
            let result = correlation_test(&[1.0, 2.0, 3.0], &[1.0, 3.0, 2.0], method).unwrap();
            assert!((result.statistic - 0.5).abs() < 1e-14);
            assert!((result.pvalue - 2.0 / 3.0).abs() < 1e-14);
        }
        assert_eq!(
            correlation_test(&[1.0, 2.0], &[3.0, 2.0], Method::Pearson)
                .unwrap()
                .pvalue,
            1.0
        );
        assert!(correlation_test(&[1.0, 2.0], &[3.0, 2.0], Method::Spearman)
            .unwrap()
            .pvalue
            .is_nan());
    }

    #[test]
    fn beta_uses_both_probability_tails() {
        assert!(two_sided_pvalue(1e-9, 10_000) < 1.0);
        let tail = two_sided_pvalue(0.99, 200);
        assert!(tail > 0.0 && tail < 1e-100);
    }
}
