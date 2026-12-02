//! Discrete equal error rates, log-scale AUROC, and constrained operating points.

use crate::{
    classification_torch::{Task, Tensor},
    probability_torch::{self, Average, Curve, Options, Output, Thresholds},
    MetricError, Result,
};

#[derive(Clone, Copy, Debug)]
pub enum FixedMetric {
    PrecisionAtRecall,
    RecallAtPrecision,
    SensitivityAtSpecificity,
    SpecificityAtSensitivity,
}

#[derive(Clone, Copy, Debug)]
pub enum Metric {
    EqualErrorRate,
    LogAuc([f64; 2]),
    Fixed(FixedMetric, f64),
}

#[derive(Debug)]
pub struct OperatingPoint {
    pub score: f64,
    pub threshold: f64,
}

#[derive(Debug)]
pub enum ResultValue {
    Scalar(f64),
    PerClass(Vec<f64>),
    Point(OperatingPoint),
    Points(Vec<OperatingPoint>),
}

fn equal_error_rate(curve: &Curve) -> Result<f64> {
    let point = curve
        .first
        .iter()
        .zip(&curve.second)
        .map(|(&fpr, &tpr)| {
            let fpr = fpr as f32;
            let fnr = 1.0_f32 - tpr as f32;
            ((fpr - fnr).abs(), (fpr + fnr) / 2.0)
        })
        .min_by(|left, right| left.0.total_cmp(&right.0));
    point
        .map(|(_, error)| f64::from(error))
        .ok_or_else(|| MetricError::new("EER needs at least one ROC point"))
}

fn interpolate(x: f32, fpr: &[f32], tpr: &[f32]) -> f32 {
    let right = fpr
        .partition_point(|&value| value < x)
        .saturating_sub(1)
        .min(fpr.len() - 2);
    let slope = (tpr[right + 1] - tpr[right]) / (fpr[right + 1] - fpr[right]);
    tpr[right] + slope * (x - fpr[right])
}

fn log_auc(curve: &Curve, range: [f64; 2], exact_grid: bool) -> Result<f64> {
    if curve.first.len() < 2 {
        return Ok(0.0);
    }
    let bounds = range.map(|value| value as f32);
    if exact_grid
        && curve.first.iter().all(|&fpr| fpr == 0.0)
        && bounds
            .iter()
            .any(|&bound| f64::from(bound).log10() != f64::from(bound.log10()))
    {
        return Err(MetricError::new(
            "exact logAUC cannot match the FPR interval without negative targets",
        ));
    }
    let mut points: Vec<_> = curve
        .first
        .iter()
        .zip(&curve.second)
        .map(|(&x, &y)| (x as f32, y as f32))
        .collect();
    points.sort_by(|left, right| left.0.total_cmp(&right.0));
    let (mut fpr, mut tpr): (Vec<_>, Vec<_>) = points.into_iter().unzip();
    let edges = bounds.map(|bound| interpolate(bound, &fpr, &tpr));
    fpr.extend(bounds);
    tpr.extend(edges);
    fpr.sort_by(f32::total_cmp);
    tpr.sort_by(|left, right| {
        left.is_nan()
            .cmp(&right.is_nan())
            .then_with(|| left.total_cmp(right))
    });
    let log_fpr: Vec<_> = fpr.into_iter().map(f32::log10).collect();
    let [lower, upper] = bounds.map(f32::log10);
    let start = log_fpr
        .iter()
        .rposition(|&x| x == lower)
        .expect("lower boundary was inserted");
    let end = log_fpr
        .iter()
        .rposition(|&x| x == upper)
        .expect("upper boundary was inserted");
    let area: f64 = log_fpr[start..=end]
        .windows(2)
        .zip(tpr[start..=end].windows(2))
        .map(|(x, y)| f64::from((x[1] - x[0]) * (y[0] + y[1]) / 2.0))
        .sum();
    Ok(area / f64::from(upper - lower))
}

fn fixed_point(
    curve: &Curve,
    metric: FixedMetric,
    minimum: f64,
    exact_grid: bool,
) -> Result<OperatingPoint> {
    let pr = matches!(
        metric,
        FixedMetric::PrecisionAtRecall | FixedMetric::RecallAtPrecision
    );
    let minimum = if exact_grid && matches!(metric, FixedMetric::RecallAtPrecision) {
        minimum
    } else {
        f64::from(minimum as f32)
    };
    let mut best: Option<(f64, f64, f64)> = None;
    for ((&first, &second), &threshold) in
        curve.first.iter().zip(&curve.second).zip(&curve.thresholds)
    {
        let first = first as f32;
        let second = second as f32;
        let specificity = 1.0_f32 - first;
        let (score, constraint) = match metric {
            FixedMetric::PrecisionAtRecall => (first, second),
            FixedMetric::RecallAtPrecision => (second, first),
            FixedMetric::SensitivityAtSpecificity => (second, specificity),
            FixedMetric::SpecificityAtSensitivity => (specificity, second),
        };
        let score = f64::from(score);
        let constraint = f64::from(constraint);
        if constraint.is_nan() || constraint < minimum {
            continue;
        }
        if matches!(metric, FixedMetric::RecallAtPrecision) && score.is_nan() {
            return Err(MetricError::new(
                "recall is undefined at the requested precision",
            ));
        }
        let better = best.is_none_or(|(best_score, best_secondary, best_threshold)| {
            score > best_score
                || (pr
                    && score == best_score
                    && (constraint > best_secondary
                        || (constraint == best_secondary && threshold > best_threshold)))
        });
        if better {
            best = Some((score, constraint, threshold));
        }
    }
    let (score, _, threshold) = best.unwrap_or((0.0, 0.0, if pr { f64::NAN } else { 1e6 }));
    Ok(OperatingPoint {
        score,
        threshold: if pr && score == 0.0 {
            f64::NAN
        } else {
            threshold
        },
    })
}

/// Apply a metric to the same exact or fixed-grid curves as the 0.8 probability API.
pub fn evaluate(
    task: Task,
    metric: Metric,
    target: Tensor<'_, i64>,
    scores: Tensor<'_, f64>,
    mut options: Options<'_>,
) -> Result<ResultValue> {
    let reduction = options.average;
    let exact_grid = matches!(options.thresholds, Thresholds::Exact);
    let curve_kind = match metric {
        Metric::EqualErrorRate => probability_torch::Metric::Roc,
        Metric::LogAuc([lo, hi]) => {
            if !(0.0 <= lo && lo < hi && hi <= 1.0) {
                return Err(MetricError::new(
                    "fpr_range requires 0 <= lower < upper <= 1",
                ));
            }
            options.average = Average::PerClass;
            probability_torch::Metric::Roc
        }
        Metric::Fixed(rate, minimum) => {
            if !(0.0..=1.0).contains(&minimum) {
                return Err(MetricError::new("minimum rate must be in [0, 1]"));
            }
            options.average = Average::PerClass;
            if matches!(
                rate,
                FixedMetric::PrecisionAtRecall | FixedMetric::RecallAtPrecision
            ) {
                probability_torch::Metric::PrecisionRecall
            } else {
                probability_torch::Metric::Roc
            }
        }
    };
    let output = probability_torch::evaluate(task, curve_kind, target, scores, options)?;
    let point = |curve: &Curve, rate, minimum| fixed_point(curve, rate, minimum, exact_grid);
    match (metric, output) {
        (Metric::EqualErrorRate, Output::Curve(curve)) => {
            equal_error_rate(&curve).map(ResultValue::Scalar)
        }
        (Metric::EqualErrorRate, Output::Curves { individual, .. }) => individual
            .iter()
            .map(equal_error_rate)
            .collect::<Result<_>>()
            .map(ResultValue::PerClass),
        (Metric::LogAuc(range), Output::Curve(curve)) => {
            log_auc(&curve, range, exact_grid).map(ResultValue::Scalar)
        }
        (Metric::LogAuc(range), Output::Curves { individual, .. }) => {
            let values: Vec<_> = individual
                .iter()
                .map(|curve| log_auc(curve, range, exact_grid))
                .collect::<Result<_>>()?;
            if reduction == Average::Macro {
                let (sum, count) = values
                    .into_iter()
                    .filter(|value| !value.is_nan())
                    .fold((0.0, 0), |(sum, count), value| (sum + value, count + 1));
                Ok(ResultValue::Scalar(sum / count as f64))
            } else {
                Ok(ResultValue::PerClass(values))
            }
        }
        (Metric::Fixed(rate, minimum), Output::Curve(curve)) => {
            point(&curve, rate, minimum).map(ResultValue::Point)
        }
        (Metric::Fixed(rate, minimum), Output::Curves { individual, .. }) => individual
            .iter()
            .map(|curve| point(curve, rate, minimum))
            .collect::<Result<_>>()
            .map(ResultValue::Points),
        _ => Err(MetricError::new(
            "operating metrics require a ROC or precision-recall curve",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve(first: &[f64], second: &[f64], thresholds: &[f64]) -> Curve {
        Curve {
            first: first.to_vec(),
            second: second.to_vec(),
            thresholds: thresholds.to_vec(),
        }
    }

    #[test]
    fn error_rate_chooses_the_first_minimum_gap() {
        let roc = curve(
            &[0.0, 0.0, 0.5, 0.5, 1.0],
            &[0.0, 0.5, 0.5, 1.0, 1.0],
            &[1.0, 0.8, 0.4, 0.35, 0.1],
        );
        assert_eq!(equal_error_rate(&roc).unwrap(), 0.5);
        assert!((log_auc(&roc, [0.01, 0.1], true).unwrap() - 0.5).abs() < 1e-7);
    }

    #[test]
    fn log_auc_matches_non_finite_extrapolation_with_repeated_fpr() {
        let roc = curve(&[0.0, 0.0, 0.0], &[0.0, 0.25, 1.0], &[1.0, 0.5, 0.0]);
        assert_eq!(log_auc(&roc, [0.001, 0.1], false).unwrap(), f64::INFINITY);
        assert!(log_auc(&roc, [0.001, 0.1], true).is_err());
    }

    #[test]
    fn fixed_operating_points_use_distinct_ties_and_sentinels() {
        let pr = curve(
            &[0.5, 0.5, 1.0, 1.0],
            &[1.0, 1.0, 0.5, 0.0],
            &[0.1, 0.2, 0.9],
        );
        let point = fixed_point(&pr, FixedMetric::PrecisionAtRecall, 0.75, true).unwrap();
        assert_eq!((point.score, point.threshold), (0.5, 0.2));
        let pr = curve(&[0.2, 1.0], &[0.5, 0.0], &[0.1]);
        let point = fixed_point(&pr, FixedMetric::RecallAtPrecision, 0.8, true).unwrap();
        assert_eq!(point.score, 0.0);
        assert!(point.threshold.is_nan());
        let roc = curve(&[0.5, 1.0], &[0.5, 1.0], &[1.0, 0.0]);
        let point = fixed_point(&roc, FixedMetric::SensitivityAtSpecificity, 0.9, false).unwrap();
        assert_eq!((point.score, point.threshold), (0.0, 1e6));
    }
}
