//! Evaluation metrics for right-censored, single-event survival outcomes.

use crate::{MetricError, Result};

#[derive(Clone, Copy, Debug)]
pub struct Observation {
    pub time: f64,
    pub event: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct DynamicOptions<'a> {
    pub times: &'a [f64],
    pub sample_weights: Option<&'a [f64]>,
    pub censoring_weights: Option<&'a [Vec<f64>]>,
    pub censoring_truth: Option<&'a [Observation]>,
}

fn validate_observations(observations: &[Observation]) -> Result<()> {
    if observations.is_empty()
        || observations
            .iter()
            .any(|row| !row.time.is_finite() || row.time < 0.0)
    {
        return Err(MetricError::new(
            "observations must contain finite nonnegative survival times",
        ));
    }
    Ok(())
}

fn case_weights(n: usize, input: Option<&[f64]>) -> Result<(Vec<f64>, f64)> {
    let weights = input.map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
    if weights.len() != n
        || weights
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
    {
        return Err(MetricError::new(
            "sample_weights must contain one finite nonnegative weight per observation",
        ));
    }
    let total = weights.iter().sum::<f64>();
    if total <= 0.0 || !total.is_finite() {
        return Err(MetricError::new(
            "sample_weights must have a finite positive sum",
        ));
    }
    Ok((weights, total))
}

fn decreasing_time(observations: &[Observation]) -> Vec<usize> {
    let mut order: Vec<_> = (0..observations.len()).collect();
    order.sort_unstable_by(|&a, &b| observations[b].time.total_cmp(&observations[a].time));
    order
}

struct CensoringDistribution(Vec<(f64, f64)>);

impl CensoringDistribution {
    fn fit(observations: &[Observation], weights: &[f64]) -> Self {
        let order = decreasing_time(observations);
        let mut steps = Vec::new();
        let mut at_risk = 0.0;
        for group in order.chunk_by(|a, b| observations[*a].time == observations[*b].time) {
            let mut censored = 0.0;
            for &i in group {
                at_risk += weights[i];
                if !observations[i].event {
                    censored += weights[i];
                }
            }
            if censored > 0.0 {
                steps.push((
                    observations[group[0]].time,
                    (1.0_f64 - censored / at_risk).max(0.0),
                ));
            }
        }
        steps.reverse();
        let mut survival = 1.0;
        for (_, probability) in &mut steps {
            survival *= *probability;
            *probability = survival;
        }
        Self(steps)
    }

    fn inverse_left_limit(&self, time: f64) -> Result<f64> {
        let prior = self.0.partition_point(|&(step_time, _)| step_time < time);
        let weight = if prior == 0 {
            1.0
        } else {
            self.0[prior - 1].1.recip()
        };
        if !weight.is_finite() {
            return Err(MetricError::new(
                "censoring survival is zero at a required evaluation time",
            ));
        }
        Ok(weight)
    }
}

enum Censoring<'a> {
    Provided(&'a [Vec<f64>]),
    Estimated(CensoringDistribution),
}

struct Dynamic<'a> {
    observations: &'a [Observation],
    probabilities: &'a [Vec<f64>],
    times: &'a [f64],
    weights: Vec<f64>,
    total_weight: f64,
    censoring: Censoring<'a>,
}

impl<'a> Dynamic<'a> {
    fn new(
        observations: &'a [Observation],
        probabilities: &'a [Vec<f64>],
        options: DynamicOptions<'a>,
    ) -> Result<Self> {
        validate_observations(observations)?;
        let times = options.times;
        if times.is_empty()
            || times.iter().any(|value| !value.is_finite() || *value < 0.0)
            || times.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(MetricError::new(
                "times must contain strictly increasing finite nonnegative values",
            ));
        }
        let correct_shape = |matrix: &[Vec<f64>]| {
            matrix.len() == observations.len() && matrix.iter().all(|row| row.len() == times.len())
        };
        if !correct_shape(probabilities)
            || probabilities
                .iter()
                .flatten()
                .any(|p| !(0.0..=1.0).contains(p))
        {
            return Err(MetricError::new("predictions must contain a survival probability in [0, 1] for each observation and time"));
        }
        let (weights, total_weight) = case_weights(observations.len(), options.sample_weights)?;
        let censoring = match (options.censoring_weights, options.censoring_truth) {
            (Some(_), Some(_)) => {
                return Err(MetricError::new(
                    "specify either censoring_weights or censoring_truth",
                ))
            }
            (Some(ipcw), None) => {
                if !correct_shape(ipcw) || ipcw.iter().flatten().any(|w| !w.is_finite() || *w < 0.0)
                {
                    return Err(MetricError::new("censoring_weights must be finite and nonnegative and have the same shape as predictions"));
                }
                Censoring::Provided(ipcw)
            }
            (None, Some(training)) => {
                validate_observations(training)?;
                Censoring::Estimated(CensoringDistribution::fit(
                    training,
                    &vec![1.0; training.len()],
                ))
            }
            (None, None) => {
                Censoring::Estimated(CensoringDistribution::fit(observations, &weights))
            }
        };
        Ok(Self {
            observations,
            probabilities,
            times,
            weights,
            total_weight,
            censoring,
        })
    }

    // A positive outcome is an observed event at or before the evaluation time.
    // A censoring at or before that time contributes zero to both outcome classes.
    fn contribution(&self, i: usize, column: usize) -> Result<(bool, f64)> {
        let row = self.observations[i];
        let time = self.times[column];
        let case = row.event && row.time <= time;
        if self.weights[i] == 0.0 || (!case && row.time <= time) {
            return Ok((case, 0.0));
        }
        let ipcw = match &self.censoring {
            Censoring::Provided(weights) => weights[i][column],
            Censoring::Estimated(distribution) => {
                distribution.inverse_left_limit(row.time.min(time))?
            }
        };
        Ok((case, self.weights[i] / self.total_weight * ipcw))
    }

    fn brier(&self) -> Result<Vec<f64>> {
        (0..self.times.len())
            .map(|j| {
                let mut score = 0.0;
                for (i, prediction) in self.probabilities.iter().enumerate() {
                    let (case, weight) = self.contribution(i, j)?;
                    let observed_survival = if case { 0.0 } else { 1.0 };
                    score += weight * (observed_survival - prediction[j]).powi(2);
                }
                if !score.is_finite() {
                    return Err(MetricError::new(
                        "weighted Brier score exceeds the finite numeric range",
                    ));
                }
                Ok(score)
            })
            .collect()
    }

    fn curve(&self, j: usize) -> Result<Vec<RocPoint>> {
        let mut scored = Vec::with_capacity(self.observations.len());
        let (mut positives, mut negatives) = (0.0, 0.0);
        for (i, prediction) in self.probabilities.iter().enumerate() {
            if self.weights[i] == 0.0 {
                continue;
            }
            let (case, weight) = self.contribution(i, j)?;
            if case {
                positives += weight;
            } else {
                negatives += weight;
            }
            scored.push((prediction[j], case, weight));
        }
        if !positives.is_finite() || !negatives.is_finite() {
            return Err(MetricError::new(
                "weighted ROC totals exceed the finite numeric range",
            ));
        }
        scored.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut points = Vec::with_capacity(scored.len() + 2);
        let mut push = |threshold, tp: f64, fp: f64| {
            points.push(RocPoint {
                time: self.times[j],
                threshold,
                sensitivity: if positives == 0.0 {
                    f64::NAN
                } else {
                    (tp / positives).min(1.0)
                },
                specificity: if negatives == 0.0 {
                    f64::NAN
                } else {
                    (1.0 - fp / negatives).max(0.0)
                },
            })
        };
        push(f64::NEG_INFINITY, 0.0, 0.0);
        let (mut tp, mut fp) = (0.0, 0.0);
        for group in scored.chunk_by(|a, b| a.0 == b.0) {
            for &(_, case, weight) in group {
                if case {
                    tp += weight;
                } else {
                    fp += weight;
                }
            }
            push(group[0].0, tp, fp);
        }
        push(f64::INFINITY, positives, negatives);
        Ok(points)
    }
}

/// Time-dependent Brier scores indexed by `options.times`, using Graf IPCW weights.
pub fn brier_survival(
    observations: &[Observation],
    probabilities: &[Vec<f64>],
    options: DynamicOptions<'_>,
) -> Result<Vec<f64>> {
    Dynamic::new(observations, probabilities, options)?.brier()
}

/// Trapezoidal area of the time-dependent Brier curve divided by the final time.
pub fn brier_survival_integrated(
    observations: &[Observation],
    probabilities: &[Vec<f64>],
    options: DynamicOptions<'_>,
) -> Result<f64> {
    if options.times.len() < 2 {
        return Err(MetricError::new(
            "integrated Brier score requires at least two evaluation times",
        ));
    }
    let brier = brier_survival(observations, probabilities, options)?;
    let end = options.times[options.times.len() - 1];
    let value = options
        .times
        .windows(2)
        .zip(brier.windows(2))
        .map(|(time, score)| (time[1] - time[0]) / end * (score[0] * 0.5 + score[1] * 0.5))
        .sum::<f64>();
    if !value.is_finite() {
        return Err(MetricError::new(
            "integrated Brier score exceeds the finite numeric range",
        ));
    }
    Ok(value)
}

#[derive(Clone, Copy, Debug)]
pub struct RocPoint {
    pub time: f64,
    pub threshold: f64,
    pub sensitivity: f64,
    pub specificity: f64,
}

/// IPCW ROC points by time and ascending survival threshold. Probabilities at or
/// below the threshold predict an event. An absent group has an undefined rate.
pub fn roc_curve_survival(
    observations: &[Observation],
    probabilities: &[Vec<f64>],
    options: DynamicOptions<'_>,
) -> Result<Vec<RocPoint>> {
    let data = Dynamic::new(observations, probabilities, options)?;
    let mut values = Vec::new();
    for j in 0..data.times.len() {
        values.extend(data.curve(j)?);
    }
    Ok(values)
}

/// Trapezoidal area under the IPCW ROC curve by evaluation time.
/// A time with no weighted cases or no weighted controls returns NaN.
pub fn roc_auc_survival(
    observations: &[Observation],
    probabilities: &[Vec<f64>],
    options: DynamicOptions<'_>,
) -> Result<Vec<f64>> {
    let data = Dynamic::new(observations, probabilities, options)?;
    (0..data.times.len())
        .map(|j| {
            let curve = data.curve(j)?;
            Ok(curve
                .windows(2)
                .map(|pair| {
                    (pair[0].specificity - pair[1].specificity)
                        * (pair[0].sensitivity + pair[1].sensitivity)
                        * 0.5
                })
                .sum::<f64>()
                .clamp(0.0, 1.0))
        })
        .collect()
}

fn prefix(tree: &[f64], mut count: usize) -> f64 {
    let mut total = 0.0;
    while count > 0 {
        total += tree[count];
        count &= count - 1;
    }
    total
}

fn insert(tree: &mut [f64], mut index: usize, weight: f64) {
    while index < tree.len() {
        tree[index] += weight;
        index += index.isolate_lowest_one();
    }
}

/// Harrell concordance for predicted survival times. An event at the same
/// time as a censoring is comparable, and a tied prediction receives half credit.
pub fn concordance_survival(
    observations: &[Observation],
    predictions: &[f64],
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    validate_observations(observations)?;
    if predictions.len() != observations.len() || predictions.iter().any(|value| value.is_nan()) {
        return Err(MetricError::new(
            "predictions must contain one nonmissing predicted survival time per observation",
        ));
    }
    let (mut weights, total) = case_weights(observations.len(), sample_weights)?;
    weights.iter_mut().for_each(|w| *w /= total);
    let mut distinct = predictions.to_vec();
    distinct.sort_unstable_by(f64::total_cmp);
    distinct.dedup();
    let ranks: Vec<_> = predictions
        .iter()
        .map(|prediction| distinct.partition_point(|x| x < prediction) + 1)
        .collect();
    let order = decreasing_time(observations);
    let mut tree = vec![0.0; distinct.len() + 1];
    let (mut comparable, mut credited) = (0.0, 0.0);
    for group in order.chunk_by(|a, b| observations[*a].time == observations[*b].time) {
        for &i in group.iter().filter(|&&i| !observations[i].event) {
            insert(&mut tree, ranks[i], weights[i]);
        }
        let later = prefix(&tree, distinct.len());
        for &i in group.iter().filter(|&&i| observations[i].event) {
            let lower = prefix(&tree, ranks[i] - 1);
            let through = prefix(&tree, ranks[i]);
            comparable += weights[i] * later;
            credited +=
                weights[i] * ((later - through).max(0.0) + 0.5 * (through - lower).max(0.0));
        }
        for &i in group.iter().filter(|&&i| observations[i].event) {
            insert(&mut tree, ranks[i], weights[i]);
        }
    }
    if comparable == 0.0 {
        return Ok(f64::NAN);
    }
    Ok((credited / comparable).clamp(0.0, 1.0))
}

fn polynomial(value: f64, coefficients: &[f64]) -> f64 {
    coefficients
        .iter()
        .fold(0.0, |sum, coefficient| sum * value + coefficient)
}

// Acklam's rational approximation of the inverse standard normal CDF.
fn lower_normal_quantile(p: f64) -> f64 {
    if p < 0.02425 {
        let q = (-2.0 * p.ln()).sqrt();
        let numerator = polynomial(
            q,
            &[
                -7.784894002430293e-3,
                -3.223964580411365e-1,
                -2.400758277161838,
                -2.549732539343734,
                4.374664141464968,
                2.938163982698783,
            ],
        );
        let denominator = polynomial(
            q,
            &[
                7.784695709041462e-3,
                3.224671290700398e-1,
                2.445134137142996,
                3.754408661907416,
                1.0,
            ],
        );
        numerator / denominator
    } else {
        let q = p - 0.5;
        let r = q * q;
        let numerator = polynomial(
            r,
            &[
                -3.969683028665376e1,
                2.209460984245205e2,
                -2.759285104469687e2,
                1.383_577_518_672_69e2,
                -3.066479806614716e1,
                2.506628277459239,
            ],
        );
        let denominator = polynomial(
            r,
            &[
                -5.447609879822406e1,
                1.615858368580409e2,
                -1.556989798598866e2,
                6.680131188771972e1,
                -1.328068155288572e1,
                1.0,
            ],
        );
        q * numerator / denominator
    }
}

fn blom_scores(predictions: &[f64], weights: &[f64]) -> Result<Vec<f64>> {
    if weights
        .iter()
        .any(|w| w.fract() != 0.0 || *w >= usize::MAX as f64)
    {
        return Err(MetricError::new(
            "Royston requires integer frequency sample_weights",
        ));
    }
    let frequencies: Vec<_> = weights.iter().map(|&weight| weight as usize).collect();
    let n = frequencies
        .iter()
        .try_fold(0_usize, |sum, &frequency| sum.checked_add(frequency))
        .ok_or_else(|| {
            MetricError::new("total frequency exceeds the supported Royston rank range")
        })?;
    let mut order: Vec<_> = (0..predictions.len())
        .filter(|&i| frequencies[i] > 0)
        .collect();
    order.sort_unstable_by(|&a, &b| predictions[a].total_cmp(&predictions[b]));
    let mut result = vec![0.0; predictions.len()];
    let mut offset = 0;
    for group in order.chunk_by(|a, b| predictions[*a] == predictions[*b]) {
        let count = group.iter().map(|&i| frequencies[i]).sum::<usize>();
        let mut sum = 0.0;
        for rank in (offset + 1)..=(offset + count) {
            // Reflect upper-tail ranks before computing p to avoid rounding p to 1.
            let reflection = n - rank + 1;
            let p = (rank.min(reflection) as f64 - 0.375) / (n as f64 + 0.25);
            let value = lower_normal_quantile(p);
            sum += if rank <= reflection { value } else { -value };
        }
        for &i in group {
            result[i] = sum / count as f64;
        }
        offset += count;
    }
    Ok(result)
}

struct CoxRiskSet {
    log_scale: f64,
    total: f64,
    first_moment: f64,
}

impl CoxRiskSet {
    fn add(&mut self, log_hazard: f64, value: f64) {
        if log_hazard > self.log_scale {
            let factor = (self.log_scale - log_hazard).exp();
            self.total *= factor;
            self.first_moment *= factor;
            self.log_scale = log_hazard;
        }
        let hazard = (log_hazard - self.log_scale).exp();
        self.total += hazard;
        self.first_moment += hazard * value;
    }
}

fn cox_score(
    coefficient: f64,
    observations: &[Observation],
    scores: &[f64],
    weights: &[f64],
    log_weights: &[f64],
    order: &[usize],
) -> f64 {
    let mut risk = CoxRiskSet {
        log_scale: f64::NEG_INFINITY,
        total: 0.0,
        first_moment: 0.0,
    };
    let mut derivative = 0.0;
    for group in order.chunk_by(|a, b| observations[*a].time == observations[*b].time) {
        for &i in group {
            risk.add(coefficient * scores[i] + log_weights[i], scores[i]);
        }
        let (mut events, mut event_weight, mut event_score, mut event_total, mut event_moment) =
            (0, 0.0, 0.0, 0.0, 0.0);
        for &i in group.iter().filter(|&&i| observations[i].event) {
            let hazard = (coefficient * scores[i] + log_weights[i] - risk.log_scale).exp();
            events += 1;
            event_weight += weights[i];
            event_score += weights[i] * scores[i];
            event_total += hazard;
            event_moment += hazard * scores[i];
        }
        if events == 0 {
            continue;
        }
        derivative += event_score;
        let step_weight = event_weight / events as f64;
        // Efron's correction removes a fraction of tied events at each step.
        for step in 0..events {
            let fraction = step as f64 / events as f64;
            derivative -= step_weight * (risk.first_moment - fraction * event_moment)
                / (risk.total - fraction * event_total);
        }
    }
    derivative
}

/// Royston and Sauerbrei's R²_D from a univariate Efron Cox model fitted to
/// Blom normal scores. The optional weights are integer frequency weights.
pub fn royston_survival(
    observations: &[Observation],
    predictions: &[f64],
    sample_weights: Option<&[f64]>,
) -> Result<f64> {
    validate_observations(observations)?;
    if predictions.len() != observations.len() || predictions.iter().any(|value| !value.is_finite())
    {
        return Err(MetricError::new(
            "Royston requires a finite linear predictor for each observation",
        ));
    }
    let (weights, total) = case_weights(observations.len(), sample_weights)?;
    let order: Vec<_> = decreasing_time(observations)
        .into_iter()
        .filter(|&i| weights[i] > 0.0)
        .collect();
    let first = predictions[order[0]];
    if !order.iter().any(|&i| observations[i].event)
        || order.iter().all(|&i| predictions[i] == first)
    {
        return Err(MetricError::new(
            "Royston requires observed events and nonconstant predictions",
        ));
    }
    let scores = blom_scores(predictions, &weights)?;
    let log_weights: Vec<_> = weights.iter().map(|weight| weight.ln()).collect();
    let normalized_weights: Vec<_> = weights.iter().map(|weight| weight / total).collect();
    let derivative = |coefficient| {
        cox_score(
            coefficient,
            observations,
            &scores,
            &normalized_weights,
            &log_weights,
            &order,
        )
    };
    let at_zero = derivative(0.0);
    if at_zero.abs() <= 1e-14 {
        return Ok(0.0);
    }
    let direction = at_zero.signum();
    let mut upper = 1.0;
    while direction * derivative(direction * upper) >= -1e-14 {
        upper *= 2.0;
        if upper > 2_f64.powi(30) {
            return Err(MetricError::new(
                "Royston Cox coefficient has no identifiable finite estimate",
            ));
        }
    }
    let mut lower = 0.0;
    for _ in 0..64 {
        let middle = (lower + upper) * 0.5;
        if direction * derivative(direction * middle) > 0.0 {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    let squared = (0.5 * (lower + upper)).powi(2);
    Ok(squared / (squared + std::f64::consts::PI.powi(2) / 6.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outcomes(data: &[(f64, bool)]) -> Vec<Observation> {
        data.iter()
            .map(|&(time, event)| Observation { time, event })
            .collect()
    }

    fn options(times: &[f64]) -> DynamicOptions<'_> {
        DynamicOptions {
            times,
            sample_weights: None,
            censoring_weights: None,
            censoring_truth: None,
        }
    }

    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-9,
            "{actual:.17} differs from {expected:.17}"
        );
    }

    #[test]
    fn brier_graf_left_limits_and_yardstick_integration() {
        let truth = outcomes(&[(1.0, true), (2.0, false), (3.0, true), (4.0, true)]);
        let predictions = [
            vec![0.2, 0.1],
            vec![0.5, 0.4],
            vec![0.8, 0.3],
            vec![0.9, 0.7],
        ];
        let times = [2.0, 3.0];
        let scores = brier_survival(&truth, &predictions, options(&times)).unwrap();
        close(scores[0], 0.0225);
        close(scores[1], 0.07);
        close(
            brier_survival_integrated(&truth, &predictions, options(&times)).unwrap(),
            (0.0225 + 0.07) / 6.0,
        );

        let ipcw = [
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![1.0, 1.5],
            vec![1.0, 1.5],
        ];
        let explicit = DynamicOptions {
            censoring_weights: Some(&ipcw),
            ..options(&times)
        };
        let scores = brier_survival(&truth, &predictions, explicit).unwrap();
        close(scores[0], 0.0225);
        close(scores[1], 0.07);
        assert!(brier_survival(&truth, &predictions, options(&[3.0, 2.0])).is_err());
    }

    #[test]
    fn temporal_auc_uses_weights_and_half_credit_for_ties() {
        let truth = outcomes(&[(1.0, true), (2.0, false), (3.0, true), (4.0, true)]);
        let predictions = [vec![0.9], vec![0.05], vec![0.5], vec![0.5]];
        let weights = [1.0, 2.0, 3.0, 4.0];
        let ipcw = [vec![1.0], vec![0.0], vec![2.0], vec![1.0]];
        let opts = DynamicOptions {
            sample_weights: Some(&weights),
            censoring_weights: Some(&ipcw),
            ..options(&[3.0])
        };
        let auc = roc_auc_survival(&truth, &predictions, opts).unwrap();
        close(auc[0], 3.0 / 7.0);
        let curve = roc_curve_survival(&truth, &predictions, opts).unwrap();
        assert_eq!(curve[0].threshold, f64::NEG_INFINITY);
        assert_eq!(curve[2].threshold, 0.5);
        close(curve[2].sensitivity, 6.0 / 7.0);
        close(curve[2].specificity, 0.0);
        assert_eq!(curve.last().unwrap().threshold, f64::INFINITY);
        assert!(roc_auc_survival(&truth, &predictions, options(&[0.0])).unwrap()[0].is_nan());
    }

    #[test]
    fn weighted_concordance_counts_event_censor_ties_and_prediction_ties() {
        let truth = outcomes(&[(1.0, true), (1.0, false), (2.0, true), (3.0, false)]);
        let actual =
            concordance_survival(&truth, &[2.0, 4.0, 2.0, 1.0], Some(&[1.0, 2.0, 3.0, 4.0]))
                .unwrap();
        close(actual, 1.0 / 6.0);
        close(
            concordance_survival(&truth, &[1.0, f64::INFINITY, 2.0, 3.0], None).unwrap(),
            1.0,
        );
        let no_comparable = outcomes(&[(1.0, false), (2.0, false)]);
        assert!(concordance_survival(&no_comparable, &[1.0, 2.0], None)
            .unwrap()
            .is_nan());
    }

    #[test]
    fn royston_matches_yardstick_with_tied_events_and_frequency_weights() {
        let truth = outcomes(&[
            (1.0, true),
            (2.0, true),
            (2.0, true),
            (3.0, false),
            (4.0, true),
            (5.0, false),
            (6.0, true),
            (7.0, false),
        ]);
        let predictions = [0.4, 0.6, 0.52, 0.6, 0.9, 0.1, 0.3, 0.8];
        let frequency = [2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 1.0, 0.0];
        close(
            royston_survival(&truth, &predictions, None).unwrap(),
            0.0005234298358697155,
        );
        close(
            royston_survival(&truth, &predictions, Some(&frequency)).unwrap(),
            0.01833277402708218,
        );
        assert!(royston_survival(&truth, &[0.1; 8], None).is_err());
        assert!(royston_survival(&truth, &predictions, Some(&[1.5; 8])).is_err());
    }
}
