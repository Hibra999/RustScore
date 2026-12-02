//! Probability losses and cumulative gain curves with yardstick definitions.

use crate::{probability, MetricError, Result};

#[derive(Clone, Copy)]
pub enum ProbabilityLoss<'a> {
    Brier,
    Ranked,
    Log { sum: bool },
    Cost { costs: Option<&'a [Vec<f64>]> },
}

pub fn probability_loss(
    metric: ProbabilityLoss<'_>,
    labels: &[usize],
    probabilities: &[Vec<f64>],
    classes: usize,
    weights: Option<&[f64]>,
) -> Result<f64> {
    let total_weight = weight_sum(weights, labels.len())?;
    if classes < 2
        || labels.len() != probabilities.len()
        || labels.iter().any(|&label| label >= classes)
        || probabilities
            .iter()
            .any(|row| row.len() != classes || row.iter().any(|value| !value.is_finite()))
    {
        return Err(MetricError::new(
            "each observation requires one estimate per class",
        ));
    }
    if let ProbabilityLoss::Cost { costs: Some(costs) } = metric {
        if costs.len() != classes
            || costs
                .iter()
                .any(|row| row.len() != classes || row.iter().any(|value| !value.is_finite()))
        {
            return Err(MetricError::new(
                "costs must be a finite truth-by-prediction matrix in class order",
            ));
        }
    }
    if matches!(metric, ProbabilityLoss::Brier)
        && total_weight > 0.0
        && probabilities.iter().all(|row| {
            row.iter().all(|value| (0.0..=1.0).contains(value))
                && (row.iter().sum::<f64>() - 1.0).abs() <= 1e-6
        })
    {
        return probability::multiclass_brier_score_loss(
            labels,
            probabilities,
            weights,
            Some(true),
        );
    }
    let mut total_loss = 0.0;
    for (index, (&target, row)) in labels.iter().zip(probabilities).enumerate() {
        let weight = weights.map_or(1.0, |weights| weights[index]);
        if weight == 0.0 {
            continue;
        }
        let loss = match metric {
            ProbabilityLoss::Brier => {
                0.5 * row
                    .iter()
                    .enumerate()
                    .map(|(column, &p)| (p - f64::from(u8::from(column == target))).powi(2))
                    .sum::<f64>()
            }
            ProbabilityLoss::Ranked => {
                let mut cumulative = 0.0;
                let mut loss = 0.0;
                for (column, &p) in row.iter().enumerate() {
                    cumulative += p;
                    loss += (cumulative - f64::from(u8::from(column >= target))).powi(2);
                }
                loss / (classes - 1) as f64
            }
            ProbabilityLoss::Log { .. } => {
                -row[target].clamp(f64::EPSILON, 1.0 - f64::EPSILON).ln()
            }
            ProbabilityLoss::Cost { costs: Some(costs) } => row
                .iter()
                .zip(&costs[target])
                .map(|(estimate, cost)| estimate * cost)
                .sum(),
            ProbabilityLoss::Cost { costs: None } => row
                .iter()
                .enumerate()
                .filter_map(|(column, &p)| (column != target).then_some(p))
                .sum(),
        };
        total_loss += loss * weight;
    }
    Ok(if matches!(metric, ProbabilityLoss::Log { sum: true }) {
        total_loss
    } else {
        total_loss / total_weight
    })
}

fn weight_sum(weights: Option<&[f64]>, observations: usize) -> Result<f64> {
    let Some(weights) = weights else {
        return Ok(observations as f64);
    };
    let total = weights.iter().sum::<f64>();
    if weights.len() != observations
        || weights.iter().any(|&weight| weight < 0.0)
        || !total.is_finite()
    {
        return Err(MetricError::new(
            "case weights must be matching nonnegative numbers with a finite sum",
        ));
    }
    Ok(total)
}

/// Return cumulative tested weight, event weight, tested percentage, and found percentage or lift.
pub fn gain_or_lift(
    targets: &[bool],
    scores: &[f64],
    weights: Option<&[f64]>,
    lift: bool,
) -> Result<Vec<Vec<f64>>> {
    let tested_total = weight_sum(weights, targets.len())?;
    if targets.len() != scores.len() || scores.iter().any(|value| !value.is_finite()) {
        return Err(MetricError::new(
            "targets and finite scores must have the same length",
        ));
    }
    let weight = |index| weights.map_or(1.0, |weights| weights[index]);
    let found_total = targets
        .iter()
        .enumerate()
        .filter(|(_, target)| **target)
        .map(|(index, _)| weight(index))
        .sum::<f64>();
    let mut order = (0..scores.len()).collect::<Vec<_>>();
    order.sort_by(|&left, &right| scores[right].total_cmp(&scores[left]));
    let mut tested = 0.0;
    let mut found = 0.0;
    let mut results = vec![
        vec![0.0],
        vec![0.0],
        vec![0.0],
        vec![if lift { f64::NAN } else { 0.0 }],
    ];
    for (position, &index) in order.iter().enumerate() {
        tested += weight(index);
        if targets[index] {
            found += weight(index);
        }
        if order
            .get(position + 1)
            .is_some_and(|&next| scores[index] == scores[next])
        {
            continue;
        }
        let tested_pct = tested / tested_total * 100.0;
        let found_pct = found / found_total * 100.0;
        for (series, value) in results.iter_mut().zip([
            tested,
            found,
            tested_pct,
            if lift {
                found_pct / tested_pct
            } else {
                found_pct
            },
        ]) {
            series.push(value);
        }
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(value: f64, expected: f64) {
        assert!((value - expected).abs() < 1e-12, "{value} != {expected}");
    }

    #[test]
    fn weighted_yardstick_probability_losses() {
        let labels = [0, 2, 1, 0, 2];
        let scores = [
            vec![0.7, 0.2, 0.1],
            vec![0.1, 0.1, 0.8],
            vec![0.2, 0.5, 0.3],
            vec![0.4, 0.3, 0.3],
            vec![0.2, 0.6, 0.2],
        ];
        let weights = [2., 1., 3., 0., 4.];
        let costs = [vec![0., 2., 7.], vec![5., 0., 1.], vec![6., 4., 3.]];
        let cases = [
            (
                ProbabilityLoss::Cost {
                    costs: Some(&costs),
                },
                2.63,
            ),
            (ProbabilityLoss::Cost { costs: None }, 0.55),
            (ProbabilityLoss::Ranked, 0.168),
            (ProbabilityLoss::Brier, 0.282),
            (ProbabilityLoss::Log { sum: false }, 0.945368663060791),
            (ProbabilityLoss::Log { sum: true }, 9.45368663060791),
        ];
        for (metric, expected) in cases {
            close(
                probability_loss(metric, &labels, &scores, 3, Some(&weights)).unwrap(),
                expected,
            );
        }
        let scores = [
            vec![1., 0.],
            vec![0., 1.],
            vec![0.9, 0.1],
            vec![0.2, 0.8],
            vec![1.6, -0.6],
            vec![-0.1, 1.1],
        ];
        let weights = [2., 1., 1., 3., 2., 0.];
        close(
            probability_loss(
                ProbabilityLoss::Brier,
                &[0, 1, 0, 1, 1, 0],
                &scores,
                2,
                Some(&weights),
            )
            .unwrap(),
            0.583333333333333,
        );
        let labels = [0, 1, 0, 1, 1, 0];
        let nonunit = [
            vec![1., 0.5],
            vec![0., 0.5],
            vec![0.9, 0.5],
            vec![0.2, 0.5],
            vec![0.6, 0.5],
            vec![0.6, 0.5],
        ];
        close(
            probability_loss(
                ProbabilityLoss::Ranked,
                &labels,
                &nonunit,
                2,
                Some(&weights),
            )
            .unwrap(),
            0.227777777777778,
        );
        assert!(probability_loss(
            ProbabilityLoss::Log { sum: false },
            &labels,
            &scores,
            2,
            Some(&[0.; 6])
        )
        .unwrap()
        .is_nan());
        assert_eq!(
            probability_loss(
                ProbabilityLoss::Log { sum: true },
                &labels,
                &scores,
                2,
                Some(&[0.; 6])
            )
            .unwrap(),
            0.0
        );
    }

    #[test]
    fn weighted_curves_group_ties_and_keep_zero_weight_thresholds() {
        let target = [true, false, true, false, false, true];
        let scores = [1., 0., 0.9, 0.2, 0.6, 0.6];
        let weights = [2., 1., 1., 3., 2., 0.];
        let gain = gain_or_lift(&target, &scores, Some(&weights), false).unwrap();
        assert_eq!(gain[0], [0., 2., 3., 5., 8., 9.]);
        assert_eq!(gain[1], [0., 2., 3., 3., 3., 3.]);
        close(gain[2][3], 100.0 * 5.0 / 9.0);
        close(gain[3][1], 100.0 * 2.0 / 3.0);
        let lift =
            gain_or_lift(&target.map(|value| !value), &scores, Some(&weights), true).unwrap();
        assert!(lift[3][0].is_nan());
        assert_eq!(lift[1], [0., 0., 0., 2., 5., 6.]);
        close(lift[3][3], 0.6);
        close(lift[3][4], 0.9375);
        assert!(gain_or_lift(&[false, false], &[0.9, 0.7], None, false).unwrap()[3][1].is_nan());
    }
}
