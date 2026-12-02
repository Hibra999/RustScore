//! TorchMetrics regression variants and their reduction rules.

use crate::regression::{self, Multioutput, RegressionMetric, RegressionOptions, RegressionValue};
use crate::{MetricError, Result};

pub fn mean_squared_log_error(truth: &[f64], pred: &[f64]) -> Result<RegressionValue> {
    paired(truth, pred)?;
    if truth.iter().chain(pred).all(|&v| v > -1.0) {
        return regression::evaluate(
            RegressionMetric::Msle {
                squared: true,
                epsilon: 0.0,
            },
            truth,
            pred,
            1,
            RegressionOptions::default(),
        );
    }
    let total = truth
        .iter()
        .zip(pred)
        .map(|(y, p)| (y.ln_1p() - p.ln_1p()).powi(2))
        .sum::<f64>();
    Ok(RegressionValue::Scalar(total / truth.len() as f64))
}

pub fn log_cosh_error(truth: &[f64], pred: &[f64], outputs: usize) -> Result<RegressionValue> {
    paired(truth, pred)?;
    let rows = row_count(truth, outputs)?;
    let overflow_threshold = f64::MAX.ln();
    if truth
        .iter()
        .zip(pred)
        .any(|(y, p)| (y - p).abs() > overflow_threshold)
    {
        // TorchMetrics evaluates both exponentials before taking the logarithm.
        let mut sums = vec![0.0; outputs];
        for (index, (&y, &p)) in truth.iter().zip(pred).enumerate() {
            let residual = y - p;
            sums[index % outputs] += ((residual.exp() + (-residual).exp()) / 2.0).ln();
        }
        return Ok(RegressionValue::PerOutput(
            sums.into_iter().map(|s| s / rows).collect(),
        ));
    }
    regression::evaluate(
        RegressionMetric::LogCosh { approximate: false },
        truth,
        pred,
        outputs,
        RegressionOptions {
            multioutput: Multioutput::RawValues,
            ..RegressionOptions::default()
        },
    )
}

pub fn mean_absolute_percentage_error(truth: &[f64], pred: &[f64]) -> Result<f64> {
    paired(truth, pred)?;
    let total = truth
        .iter()
        .zip(pred)
        .map(|(y, p)| (y - p).abs() / y.abs().max(1.17e-6))
        .sum::<f64>();
    Ok(total / truth.len() as f64)
}

pub fn cosine_similarity(truth: &[f64], pred: &[f64], dimensions: usize) -> Result<Vec<f32>> {
    paired(truth, pred)?;
    row_count(truth, dimensions)?;
    Ok(truth
        .chunks_exact(dimensions)
        .zip(pred.chunks_exact(dimensions))
        .map(|(truth, pred)| {
            let (mut dot, mut yy, mut pp) = (0.0_f32, 0.0_f32, 0.0_f32);
            for (&y, &p) in truth.iter().zip(pred) {
                let y = y as f32;
                let p = p as f32;
                dot += y * p;
                yy += y * y;
                pp += p * p;
            }
            dot / (yy.sqrt() * pp.sqrt())
        })
        .collect())
}

#[derive(Clone, Copy)]
pub enum VarianceScore {
    RSquared { adjusted: usize },
    ExplainedVariance,
}

pub fn variance_score(
    metric: VarianceScore,
    truth: &[f64],
    pred: &[f64],
    outputs: usize,
    multioutput: Multioutput,
) -> Result<RegressionValue> {
    paired(truth, pred)?;
    let rows = row_count(truth, outputs)?;
    if matches!(metric, VarianceScore::RSquared { .. }) && rows < 2.0 {
        return Err(MetricError::new(
            "R-squared requires at least two observations",
        ));
    }
    let mut scores = Vec::with_capacity(outputs);
    let mut baseline_total = 0.0;
    let mut weighted_score = 0.0;
    for output in 0..outputs {
        let (mut target, mut target_squared, mut residual, mut residual_squared) =
            (0.0, 0.0, 0.0, 0.0);
        for (&y, &p) in truth.iter().zip(pred).skip(output).step_by(outputs) {
            let error = y - p;
            target += y;
            target_squared += y * y;
            residual += error;
            residual_squared += error * error;
        }
        let (numerator, baseline, threshold) = match metric {
            VarianceScore::RSquared { .. } => (
                residual_squared,
                target_squared - target * (target / rows),
                1e-4,
            ),
            VarianceScore::ExplainedVariance => (
                residual_squared / rows - (residual / rows).powi(2),
                target_squared / rows - (target / rows).powi(2),
                0.0,
            ),
        };
        let score = if numerator.abs() <= threshold {
            1.0
        } else if baseline.abs() <= threshold {
            0.0
        } else {
            1.0 - numerator / baseline
        };
        scores.push(score);
        baseline_total += baseline;
        weighted_score += score * baseline;
    }
    let adjust = |score: f64| match metric {
        VarianceScore::RSquared { adjusted } if adjusted > 0 && (adjusted as f64) < rows - 1.0 => {
            1.0 - (1.0 - score) * (rows - 1.0) / (rows - 1.0 - adjusted as f64)
        }
        _ => score,
    };
    Ok(match multioutput {
        Multioutput::RawValues => {
            RegressionValue::PerOutput(scores.into_iter().map(adjust).collect())
        }
        Multioutput::UniformAverage => {
            RegressionValue::Scalar(adjust(scores.iter().sum::<f64>() / outputs as f64))
        }
        Multioutput::VarianceWeighted => {
            RegressionValue::Scalar(adjust(weighted_score / baseline_total))
        }
    })
}

fn paired(truth: &[f64], pred: &[f64]) -> Result<()> {
    if truth.is_empty()
        || truth.len() != pred.len()
        || truth.iter().chain(pred).any(|v| !v.is_finite())
    {
        return Err(MetricError::new(
            "expected same-shape nonempty finite inputs",
        ));
    }
    Ok(())
}

fn row_count(truth: &[f64], outputs: usize) -> Result<f64> {
    if outputs == 0 || !truth.len().is_multiple_of(outputs) {
        return Err(MetricError::new(
            "the output count must divide the input length",
        ));
    }
    Ok((truth.len() / outputs) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar(value: RegressionValue) -> f64 {
        match value {
            RegressionValue::Scalar(value) => value,
            _ => panic!("expected a scalar"),
        }
    }

    fn close(value: f64, expected: f64) {
        assert!(
            (value - expected).abs() < 1e-12 * expected.abs().max(1.0),
            "{value} != {expected}"
        );
    }

    #[test]
    fn torch_variance_oracles() {
        let truth = [1., 4., 3., -2., 8., -5.];
        let pred = [2., 3., 2., 0., 10., -4.];
        let r2 = VarianceScore::RSquared { adjusted: 0 };
        let ev = VarianceScore::ExplainedVariance;
        let score = |metric, reduction| {
            scalar(variance_score(metric, &truth, &pred, 2, reduction).unwrap())
        };
        close(score(r2, Multioutput::UniformAverage), 0.8131868131868132);
        close(score(r2, Multioutput::VarianceWeighted), 0.8235294117647058);
        close(score(ev, Multioutput::UniformAverage), 0.8547008547008547);
        close(score(ev, Multioutput::VarianceWeighted), 0.8627450980392156);
        close(
            score(
                VarianceScore::RSquared { adjusted: 1 },
                Multioutput::UniformAverage,
            ),
            0.6263736263736264,
        );
        close(
            score(
                VarianceScore::RSquared { adjusted: 2 },
                Multioutput::UniformAverage,
            ),
            0.8131868131868132,
        );
        for (metric, expected) in [
            (r2, [0.7692307692307692, 0.8571428571428572]),
            (ev, [0.8205128205128205, 0.8888888888888888]),
        ] {
            let RegressionValue::PerOutput(values) =
                variance_score(metric, &truth, &pred, 2, Multioutput::RawValues).unwrap()
            else {
                panic!("expected one score per output");
            };
            for (got, expected) in values.into_iter().zip(expected) {
                close(got, expected);
            }
        }
        let mean = |metric, y: &[f64], p: &[f64]| {
            scalar(variance_score(metric, y, p, 1, Multioutput::UniformAverage).unwrap())
        };
        assert_eq!(mean(r2, &[1., 1., 1.], &[1., 1.001, 1.]), 1.0);
        assert_eq!(mean(r2, &[0., 0.001], &[2., 3.]), 0.0);
        assert_eq!(mean(ev, &[1., 1., 1.], &[2., 2., 2.]), 1.0);
        assert_eq!(mean(ev, &[1., 1., 1.], &[2., 1., 2.]), 0.0);
        assert!(scalar(
            variance_score(ev, &[1., 1.], &[1., 1.], 1, Multioutput::VarianceWeighted).unwrap()
        )
        .is_nan());
    }

    #[test]
    fn torch_loss_and_cosine_oracles() {
        close(
            scalar(mean_squared_log_error(&[1., 3., 2., -0.5], &[0., 2., 4., 0.25]).unwrap()),
            0.4159363779856853,
        );
        assert!(scalar(mean_squared_log_error(&[-1.], &[0.]).unwrap()).is_infinite());
        assert!(scalar(mean_squared_log_error(&[-2.], &[0.]).unwrap()).is_nan());
        close(
            mean_absolute_percentage_error(&[0., -2., 3.], &[1., -1., 2.]).unwrap(),
            284900.56267806265,
        );
        let RegressionValue::PerOutput(value) = log_cosh_error(&[1., 3.], &[2., 2.], 1).unwrap()
        else {
            panic!("expected one score per output");
        };
        close(value[0], 0.4337808304830271);
        assert_eq!(
            log_cosh_error(&[0.], &[721.], 1).unwrap(),
            RegressionValue::PerOutput(vec![f64::INFINITY])
        );
        let cosines =
            cosine_similarity(&[1., 2., 3., 4., -1., 2.], &[2., 0., 1., 2., 1., -2.], 2).unwrap();
        for (value, expected) in cosines.iter().zip([0.447_213_6_f32, 0.983_869_9_f32, -1.0]) {
            assert!((value - expected).abs() <= f32::EPSILON);
        }
        assert!(cosine_similarity(&[0., 0.], &[1., 2.], 2).unwrap()[0].is_nan());
    }
}
