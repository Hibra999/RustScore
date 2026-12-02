//! Trapezoidal, ranked relevance, and threshold-based evaluation.

use crate::{classification::validate_weights, MetricError, Result};

pub fn auc(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.len() != y.len() || x.len() < 2 || x.iter().chain(y).any(|x| !x.is_finite()) {
        return Err(MetricError::new(
            "AUC requires at least two finite coordinate pairs",
        ));
    }
    let ascending = x.windows(2).all(|pair| pair[0] <= pair[1]);
    if !ascending && !x.windows(2).all(|pair| pair[0] >= pair[1]) {
        return Err(MetricError::new("AUC x coordinates must be monotonic"));
    }
    Ok(x.windows(2)
        .zip(y.windows(2))
        .map(|(x, y)| {
            let middle = y[0] * 0.5 + y[1] * 0.5;
            let spread = (x[1] - x[0]).abs();
            if spread.is_infinite() {
                (x[1] * 0.5 - x[0] * 0.5).abs() * (middle * 2.0)
            } else {
                spread * middle
            }
        })
        .sum())
}

#[derive(Clone, Copy, Debug)]
pub struct GainOptions<'a> {
    pub k: Option<usize>,
    pub log_base: f64,
    pub ignore_ties: bool,
    pub normalize: bool,
    pub sample_weights: Option<&'a [f64]>,
}

pub fn discounted_gain(
    relevance: &[f64],
    rankings: &[f64],
    documents: usize,
    options: GainOptions<'_>,
) -> Result<f64> {
    if documents == 0
        || options.normalize && documents < 2
        || relevance.is_empty()
        || relevance.len() != rankings.len()
        || !relevance.len().is_multiple_of(documents)
        || relevance.iter().chain(rankings).any(|x| !x.is_finite())
        || options.normalize && relevance.iter().any(|&x| x < 0.0)
        || !(options.log_base.is_finite() && options.log_base > 1.0)
        || options.k == Some(0)
    {
        return Err(MetricError::new(
            "invalid relevance, rank scores, cutoff, or logarithm base",
        ));
    }
    let lists = relevance.len() / documents;
    let total = match options.sample_weights {
        None => lists as f64,
        Some(weights) => validate_weights(weights, lists)?,
    };
    let cutoff = options.k.unwrap_or(documents).min(documents);
    let discount = (0..cutoff)
        .map(|i| options.log_base.ln() / (i as f64 + 2.0).ln())
        .collect::<Vec<_>>();
    let mut score = 0.0;
    for (i, (truth, pred)) in relevance
        .chunks_exact(documents)
        .zip(rankings.chunks_exact(documents))
        .enumerate()
    {
        let scale = if options.normalize {
            truth.iter().copied().fold(0.0, f64::max)
        } else {
            1.0
        };
        if scale == 0.0 {
            continue;
        }
        let relevance = |id: usize| truth[id] / scale;
        let mut order = (0..documents).collect::<Vec<_>>();
        order.sort_by(|&a, &b| pred[b].partial_cmp(&pred[a]).expect("finite scores"));
        let gain = if options.ignore_ties {
            order
                .iter()
                .zip(&discount)
                .map(|(&id, &weight)| relevance(id) * weight)
                .sum::<f64>()
        } else {
            let mut gain = 0.0;
            let mut start = 0;
            while start < cutoff {
                let score = pred[order[start]];
                let end = start + order[start..].partition_point(|&index| pred[index] == score);
                let block_mean = order[start..end]
                    .iter()
                    .map(|&index| relevance(index) / (end - start) as f64)
                    .sum::<f64>();
                gain += block_mean * discount[start..end.min(cutoff)].iter().sum::<f64>();
                start = end;
            }
            gain
        };
        let final_gain = if options.normalize {
            order.sort_unstable_by(|&a, &b| {
                truth[b].partial_cmp(&truth[a]).expect("finite relevance")
            });
            let best = order
                .iter()
                .zip(&discount)
                .map(|(&id, &weight)| relevance(id) * weight)
                .sum::<f64>();
            if best == 0.0 {
                0.0
            } else {
                (gain / best).clamp(0.0, 1.0)
            }
        } else {
            gain
        };
        let weight = options.sample_weights.map_or(1.0, |weights| weights[i]);
        score += final_gain * (weight / total);
    }
    Ok(score)
}

#[derive(Clone, Copy)]
pub struct ThresholdCount {
    pub threshold: f64,
    pub true_positive: f64,
    pub false_positive: f64,
}

/// Descending distinct score thresholds and inclusive cumulative counts.
pub fn threshold_counts(
    target: &[bool],
    score: &[f64],
    weights: Option<&[f64]>,
) -> Result<Vec<ThresholdCount>> {
    if target.len() != score.len() || target.is_empty() || score.iter().any(|x| !x.is_finite()) {
        return Err(MetricError::new(
            "threshold counts require matching finite scores and nonempty labels",
        ));
    }
    if let Some(weights) = weights {
        validate_weights(weights, score.len())?;
    }
    let mut indices = (0..score.len())
        .filter(|&i| weights.is_none_or(|w| w[i] > 0.0))
        .collect::<Vec<_>>();
    indices.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).expect("finite scores"));
    let mut count = ThresholdCount {
        threshold: f64::INFINITY,
        true_positive: 0.0,
        false_positive: 0.0,
    };
    let mut points = Vec::new();
    let mut i = 0;
    while i < indices.len() {
        count.threshold = score[indices[i]];
        let end = i + indices[i..].partition_point(|&index| score[index] == count.threshold);
        for &index in &indices[i..end] {
            let weight = weights.map_or(1.0, |w| w[index]);
            if target[index] {
                count.true_positive += weight;
            } else {
                count.false_positive += weight;
            }
        }
        points.push(count);
        i = end;
    }
    Ok(points)
}

pub fn detection_error_tradeoff(
    points: &[ThresholdCount],
    drop_intermediate: bool,
) -> Result<Vec<Vec<f64>>> {
    let total = points
        .last()
        .ok_or_else(|| MetricError::new("DET requires threshold points"))?;
    if total.true_positive <= 0.0 || total.false_positive <= 0.0 {
        return Err(MetricError::new(
            "DET requires positive weight for both classes",
        ));
    }
    let start = ThresholdCount {
        threshold: f64::INFINITY,
        true_positive: 0.0,
        false_positive: 0.0,
    };
    let mut points = std::iter::once(&start)
        .chain(points)
        .copied()
        .collect::<Vec<_>>();
    if drop_intermediate && points.len() > 2 {
        points = std::iter::once(points[0])
            .chain(points.windows(3).filter_map(|w| {
                (w[0].true_positive != w[1].true_positive
                    || w[1].true_positive != w[2].true_positive)
                    .then_some(w[1])
            }))
            .chain(points.last().copied())
            .collect();
    }
    let start = points.partition_point(|point| point.false_positive == 0.0) - 1;
    let end = points.partition_point(|point| point.true_positive < total.true_positive) + 1;
    let mut false_alarm = Vec::new();
    let mut miss = Vec::new();
    let mut thresholds = Vec::new();
    // The endpoints may coincide at perfect separation.
    for point in points[start..end.max(start + 1)].iter().rev() {
        false_alarm.push(point.false_positive / total.false_positive);
        miss.push((total.true_positive - point.true_positive) / total.true_positive);
        thresholds.push(point.threshold);
    }
    Ok(vec![false_alarm, miss, thresholds])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranking_ties_and_perfect_det() {
        assert_eq!(
            auc(&[4.0, 2.0, 2.0, 0.0], &[1.0, 2.0, 0.0, 0.0]).unwrap(),
            3.0
        );
        let opts = GainOptions {
            k: Some(1),
            log_base: 2.0,
            ignore_ties: false,
            normalize: true,
            sample_weights: None,
        };
        assert_eq!(
            discounted_gain(&[2.0, 0.0], &[0.1, 0.1], 2, opts).unwrap(),
            0.5
        );
        let counts = threshold_counts(&[false, true], &[0.1, 0.9], None).unwrap();
        assert_eq!(
            detection_error_tradeoff(&counts, false).unwrap(),
            vec![vec![0.0], vec![0.0], vec![0.9]]
        );
    }
}
