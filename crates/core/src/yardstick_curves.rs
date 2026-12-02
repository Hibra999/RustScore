//! ROC, precision-recall, and gain areas with yardstick conventions.

use crate::{probability, yardstick_probability, MetricError, Result};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Area {
    Roc,
    PrecisionRecall,
    AveragePrecision,
    GainCapture,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Curve {
    Roc,
    PrecisionRecall,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Estimator {
    Binary(usize),
    Macro,
    MacroWeighted,
    HandTill,
}

#[derive(Clone, Copy)]
struct Point {
    threshold: f64,
    tp: f64,
    fp: f64,
}

fn validate_weights(weights: Option<&[f64]>, count: usize) -> Result<()> {
    if weights.is_some_and(|weights| {
        weights.len() != count
            || weights.iter().any(|&w| w < 0.0)
            || !weights.iter().sum::<f64>().is_finite()
    }) {
        return Err(MetricError::new(
            "case weights must match observations, be nonnegative, and have a finite sum",
        ));
    }
    Ok(())
}

fn points(targets: &[bool], scores: &[f64], weights: Option<&[f64]>) -> Vec<Point> {
    let weight = |i| weights.map_or(1.0, |weights| weights[i]);
    let mut order = (0..scores.len())
        .filter(|&i| weight(i) > 0.0)
        .collect::<Vec<_>>();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .expect("validated scores are finite")
    });
    let (mut tp, mut fp) = (0.0, 0.0);
    let mut output = Vec::new();
    for (index, &row) in order.iter().enumerate() {
        if targets[row] {
            tp += weight(row);
        } else {
            fp += weight(row);
        }
        if order
            .get(index + 1)
            .is_none_or(|&next| scores[row] != scores[next])
        {
            output.push(Point {
                threshold: scores[row],
                tp,
                fp,
            });
        }
    }
    output
}

fn select_thresholds(points: &[Point], thresholds: &[f64]) -> Result<Vec<Point>> {
    if thresholds.iter().any(|value| !(0.0..=1.0).contains(value)) {
        return Err(MetricError::new(
            "thresholds must be finite values in [0, 1]",
        ));
    }
    let mut thresholds = thresholds.to_vec();
    thresholds.sort_by(|a, b| b.total_cmp(a));
    thresholds.dedup();
    let mut offset = 0;
    let mut selected = Vec::new();
    for &threshold in &thresholds {
        while points
            .get(offset)
            .is_some_and(|point| point.threshold >= threshold)
        {
            offset += 1;
        }
        if offset != 0 {
            selected.push(points[offset - 1]);
        }
    }
    // Yardstick drops zero interval indices and applies tibble's scalar recycling.
    if selected.len() == 1 {
        selected.resize(thresholds.len(), selected[0]);
    } else if selected.len() != thresholds.len() && thresholds.len() > 1 {
        return Err(MetricError::new(
            "thresholds exceed the score range and create incompatible curve column lengths",
        ));
    }
    for (point, threshold) in selected.iter_mut().zip(thresholds) {
        point.threshold = threshold;
    }
    Ok(selected)
}

/// The three series follow yardstick's column order.
pub fn curve(
    kind: Curve,
    targets: &[bool],
    scores: &[f64],
    weights: Option<&[f64]>,
    thresholds: Option<&[f64]>,
) -> Result<Vec<Vec<f64>>> {
    validate_weights(weights, targets.len())?;
    if targets.len() != scores.len() || scores.iter().any(|score| !score.is_finite()) {
        return Err(MetricError::new("each target requires a finite score"));
    }
    if kind == Curve::Roc && (!targets.contains(&true) || !targets.contains(&false)) {
        return Err(MetricError::new("ROC curve requires both target classes"));
    }
    let mut points = points(targets, scores, weights);
    if kind == Curve::Roc {
        if let Some(thresholds) = thresholds {
            points = select_thresholds(&points, thresholds)?;
        }
        let tp_total = points.last().map_or(0.0, |p| p.tp);
        let fp_total = points.last().map_or(0.0, |p| p.fp);
        let mut result = vec![vec![f64::NEG_INFINITY], vec![0.0], vec![1.0]];
        for point in points.into_iter().rev() {
            result[0].push(point.threshold);
            result[1].push(1.0 - point.fp / fp_total);
            result[2].push(point.tp / tp_total);
        }
        result[0].push(f64::INFINITY);
        result[1].push(1.0);
        result[2].push(0.0);
        Ok(result)
    } else {
        Ok(precision_recall_points(&points))
    }
}

fn precision_recall_points(points: &[Point]) -> Vec<Vec<f64>> {
    let total = points.last().map_or(0.0, |p| p.tp);
    let mut result = vec![vec![f64::INFINITY], vec![0.0], vec![1.0]];
    for point in points {
        result[0].push(point.threshold);
        result[1].push(point.tp / total);
        result[2].push(point.tp / (point.tp + point.fp));
    }
    result
}

fn trapezoids(x: &[f64], y: &[f64]) -> f64 {
    x.windows(2)
        .zip(y.windows(2))
        .map(|(x, y)| (x[1] - x[0]) * (y[0] + y[1]) / 2.0)
        .sum()
}

fn binary_area(
    metric: Area,
    target: &[bool],
    scores: &[f64],
    weights: Option<&[f64]>,
) -> Result<f64> {
    if metric == Area::GainCapture {
        let gain = yardstick_probability::gain_or_lift(target, scores, weights, false)?;
        let (tested, found): (Vec<_>, Vec<_>) = gain[2]
            .iter()
            .copied()
            .zip(gain[3].iter().copied())
            .filter(|(tested, found)| !tested.is_nan() && !found.is_nan())
            .unzip();
        let prevalence = gain[1].last().unwrap() / gain[0].last().unwrap();
        let observed = trapezoids(&tested, &found) / 10_000.0;
        return Ok((observed - 0.5) / (0.5 * (1.0 - prevalence)));
    }
    if metric == Area::Roc && (!target.contains(&true) || !target.contains(&false)) {
        return Ok(f64::NAN);
    }
    let mut pos = 0.0;
    let mut neg = 0.0;
    for (i, &target) in target.iter().enumerate() {
        let weight = weights.map_or(1.0, |weights| weights[i]);
        if target {
            pos += weight;
        } else {
            neg += weight;
        }
    }
    match metric {
        Area::Roc if pos == 0.0 && neg == 0.0 => Ok(0.5),
        Area::Roc if pos == 0.0 || neg == 0.0 => Ok(f64::NAN),
        Area::Roc => probability::roc_auc_score(target, scores, weights),
        Area::AveragePrecision if pos == 0.0 && neg == 0.0 => Ok(0.0),
        Area::AveragePrecision if pos == 0.0 => Ok(f64::NAN),
        Area::AveragePrecision => probability::average_precision_score(target, scores, weights),
        Area::PrecisionRecall => {
            let curve = precision_recall_points(&points(target, scores, weights));
            Ok(trapezoids(&curve[1], &curve[2]))
        }
        Area::GainCapture => unreachable!(),
    }
}

pub fn area(
    metric: Area,
    estimator: Estimator,
    labels: &[usize],
    scores: &[Vec<f64>],
    classes: usize,
    weights: Option<&[f64]>,
) -> Result<f64> {
    validate_weights(weights, labels.len())?;
    if classes < 2
        || labels.len() != scores.len()
        || labels.iter().any(|&label| label >= classes)
        || scores
            .iter()
            .any(|row| row.len() != classes || row.iter().any(|score| !score.is_finite()))
    {
        return Err(MetricError::new(
            "provide one finite estimate per class for each target",
        ));
    }
    let evaluate = |event| {
        let target = labels
            .iter()
            .map(|&label| label == event)
            .collect::<Vec<_>>();
        let estimate = scores.iter().map(|row| row[event]).collect::<Vec<_>>();
        binary_area(metric, &target, &estimate, weights)
    };
    match estimator {
        Estimator::Binary(event) => {
            if classes != 2 || event >= 2 {
                return Err(MetricError::new(
                    "binary estimator requires exactly two classes",
                ));
            }
            evaluate(event)
        }
        Estimator::HandTill => {
            if metric != Area::Roc || weights.is_some() {
                return Err(MetricError::new(
                    "Hand-Till is available for ROC AUC without case weights",
                ));
            }
            hand_till(labels, scores, classes)
        }
        Estimator::Macro | Estimator::MacroWeighted => {
            let mut support = vec![0.0; classes];
            for (i, &label) in labels.iter().enumerate() {
                support[label] += weights.map_or(1.0, |weights| weights[i]);
            }
            let (mut total_score, mut total_weight) = (0.0, 0.0);
            for (event, support) in support.into_iter().enumerate() {
                let weight = if estimator == Estimator::MacroWeighted {
                    support
                } else {
                    1.0
                };
                if weight != 0.0 {
                    total_score += weight * evaluate(event)?;
                    total_weight += weight;
                }
            }
            Ok(total_score / total_weight)
        }
    }
}

fn hand_till(labels: &[usize], scores: &[Vec<f64>], classes: usize) -> Result<f64> {
    let mut present = vec![false; classes];
    for &label in labels {
        present[label] = true;
    }
    let present = present
        .into_iter()
        .enumerate()
        .filter_map(|(class, present)| present.then_some(class))
        .collect::<Vec<_>>();
    let (mut total, mut pairs) = (0.0, 0);
    for (i, &first) in present.iter().enumerate() {
        for &second in &present[i + 1..] {
            let mut target = Vec::new();
            let mut first_score = Vec::new();
            let mut second_score = Vec::new();
            for (&label, row) in labels.iter().zip(scores) {
                if label == first || label == second {
                    target.push(label == first);
                    first_score.push(row[first]);
                    second_score.push(row[second]);
                }
            }
            total += probability::roc_auc_score(&target, &first_score, None)?;
            target.iter_mut().for_each(|target| *target = !*target);
            total += probability::roc_auc_score(&target, &second_score, None)?;
            pairs += 1;
        }
    }
    Ok(total / (2.0 * pairs as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn yardstick_weighted_multiclass_areas() {
        let labels = [0, 2, 1, 0, 2];
        let scores = [
            vec![0.7, 0.2, 0.1],
            vec![0.1, 0.1, 0.8],
            vec![0.2, 0.5, 0.3],
            vec![0.4, 0.3, 0.3],
            vec![0.2, 0.6, 0.2],
        ];
        let weights = [2., 1., 3., 0., 4.];
        close(
            area(Area::Roc, Estimator::HandTill, &labels, &scores, 3, None).unwrap(),
            0.791666666666667,
        );
        for (metric, estimator, expected) in [
            (Area::Roc, Estimator::Macro, 0.64952380952381),
            (Area::Roc, Estimator::MacroWeighted, 0.588571428571429),
            (Area::PrecisionRecall, Estimator::Macro, 0.588095238095238),
            (
                Area::PrecisionRecall,
                Estimator::MacroWeighted,
                0.539285714285714,
            ),
            (Area::AveragePrecision, Estimator::Macro, 0.709523809523809),
            (Area::GainCapture, Estimator::Macro, 0.299047619047619),
            (
                Area::GainCapture,
                Estimator::MacroWeighted,
                0.177142857142857,
            ),
        ] {
            close(
                area(metric, estimator, &labels, &scores, 3, Some(&weights)).unwrap(),
                expected,
            );
        }
    }

    #[test]
    fn yardstick_binary_thresholds_and_degenerate_cases() {
        let target = [true, false, true, false, false, true];
        let scores = [1., 0., 0.9, 0.2, 0.6, 0.6];
        let weights = [2., 1., 1., 3., 2., 0.];
        let roc = curve(
            Curve::Roc,
            &target,
            &scores,
            Some(&weights),
            Some(&[0.5, 0.3, 0.8, 0.3]),
        )
        .unwrap();
        assert_eq!(roc[0], [f64::NEG_INFINITY, 0.3, 0.5, 0.8, f64::INFINITY]);
        assert_eq!(roc[1], [0., 0., 0., 1., 1.]);
        assert_eq!(roc[2], [1., 1., 1., 1., 0.]);
        let rarified_scores = scores.map(|score| score * 0.9);
        assert!(curve(
            Curve::Roc,
            &target,
            &rarified_scores,
            None,
            Some(&[1., 0.5, 0.2])
        )
        .is_err());
        let recycled = curve(
            Curve::Roc,
            &target,
            &rarified_scores,
            None,
            Some(&[1., 0.5]),
        )
        .unwrap();
        assert_eq!(recycled[0], [f64::NEG_INFINITY, 0.5, 1., f64::INFINITY]);
        assert_eq!(recycled[1], [0., 0., 0., 1.]);
        let empty = curve(Curve::Roc, &target, &rarified_scores, None, Some(&[1.])).unwrap();
        assert_eq!(empty[0], [f64::NEG_INFINITY, f64::INFINITY]);
        let pr = curve(
            Curve::PrecisionRecall,
            &target,
            &scores,
            Some(&weights),
            None,
        )
        .unwrap();
        assert_eq!(pr[0], [f64::INFINITY, 1., 0.9, 0.6, 0.2, 0.]);
        assert_eq!(pr[1], [0., 2. / 3., 1., 1., 1., 1.]);
        assert_eq!(pr[2], [1., 1., 1., 0.6, 0.375, 1. / 3.]);
        let second = target.map(|value| !value);
        close(
            binary_area(Area::PrecisionRecall, &second, &scores, Some(&weights)).unwrap(),
            0.430555555555555,
        );
        close(
            binary_area(Area::AveragePrecision, &second, &scores, Some(&weights)).unwrap(),
            0.556944444444444,
        );
        assert!(
            binary_area(Area::AveragePrecision, &[false, false], &[0.9, 0.7], None)
                .unwrap()
                .is_nan()
        );
        assert_eq!(
            binary_area(Area::GainCapture, &[false, false], &[0.9, 0.7], None).unwrap(),
            -1.0
        );
        assert_eq!(
            binary_area(Area::Roc, &target, &scores, Some(&[0.; 6])).unwrap(),
            0.5
        );
        assert_eq!(
            binary_area(Area::PrecisionRecall, &target, &scores, Some(&[0.; 6])).unwrap(),
            0.0
        );
    }
}
