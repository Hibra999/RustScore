//! DNSMOS P.835 calibration and aggregation of explicit model outputs.

use crate::{MetricError, Result};

const STANDARD: [[f64; 4]; 3] = [
    [0.0, -0.08397278, 1.22083953, 0.0052439],
    [0.0, -0.13166888, 1.60915514, -0.39604546],
    [0.0, -0.06766283, 1.11546468, 0.04602535],
];

const PERSONALIZED: [[f64; 4]; 3] = [
    [-0.01019296, 0.02751166, 1.19576786, -0.24348726],
    [-0.04976499, 0.44276479, -0.1644611, 0.96883132],
    [-0.00533021, 0.005101, 1.18058466, -0.11236046],
];

/// Return arithmetic means in P.808, signal, background, and overall order.
pub fn p835_postprocess(p808: &[f64], p835: &[f64], personalized: bool) -> Result<[f64; 4]> {
    if p808.is_empty()
        || p835.len() != p808.len().saturating_mul(3)
        || p808.iter().chain(p835).any(|value| !value.is_finite())
    {
        return Err(MetricError::new(
            "each nonempty P.808 window requires three finite P.835 model scores",
        ));
    }
    let coefficients = if personalized { PERSONALIZED } else { STANDARD };
    let mut sums = [0.0; 4];
    for (&p808, p835) in p808.iter().zip(p835.as_chunks::<3>().0) {
        sums[0] += p808;
        for (i, (&value, polynomial)) in p835.iter().zip(coefficients).enumerate() {
            sums[i + 1] += polynomial
                .into_iter()
                .fold(0.0, |acc, coefficient| acc * value + coefficient);
        }
    }
    let result = sums.map(|score| score / p808.len() as f64);
    if result.iter().any(|value| !value.is_finite()) {
        return Err(MetricError::new(
            "DNSMOS calibration exceeds the finite numeric range",
        ));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_frozen_polynomials_in_both_modes() {
        let p808 = [2.0, 3.5, 4.0];
        let p835 = [2.2, 1.1, 2.6, 3.8, 4.2, 3.1, 4.6, 2.3, 4.4];
        for (personalized, expected) in [
            (
                false,
                [
                    3.1666666666666665,
                    3.1869238315999997,
                    2.620985306933333,
                    2.9955588007,
                ],
            ),
            (
                true,
                [
                    3.1666666666666665,
                    3.7990881242133323,
                    2.66207173882,
                    3.687519250096667,
                ],
            ),
        ] {
            for (value, expected) in p835_postprocess(&p808, &p835, personalized)
                .unwrap()
                .into_iter()
                .zip(expected)
            {
                assert!(
                    (value - expected).abs() < 1e-12,
                    "{value} differs from {expected}"
                );
            }
        }
        assert!(p835_postprocess(&p808, &p835[..8], false).is_err());
    }
}
