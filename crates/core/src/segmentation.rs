//! Metrics for row-major 2D or 3D label masks.

use crate::{MetricError, Result};

pub mod hausdorff_torch;
use std::collections::BTreeMap;

const SMOOTH: f64 = 1e-6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentationMetric {
    Dice,
    IoU,
    Sensitivity,
    Specificity,
    Precision,
    Hausdorff,
    AverageSymmetricSurfaceDistance,
}

/// One mask pair summarized by the support and intersection of each active class.
pub struct ClassOverlap {
    counts: BTreeMap<i64, [usize; 3]>,
    classes: std::ops::Range<i64>,
}

impl ClassOverlap {
    /// Builds counts for integer masks. Pixels with the ignored reference label are omitted.
    pub fn new(
        y_true: &[i64],
        y_pred: &[i64],
        shape: &[usize],
        n_classes: i64,
        include_background: bool,
        ignore_index: Option<i64>,
    ) -> Result<Self> {
        validate_shape(y_true, y_pred, shape)?;
        let start = i64::from(!include_background);
        if n_classes <= start {
            return Err(MetricError::new("at least one class must be included"));
        }
        let classes = start..n_classes;
        let mut counts = BTreeMap::<i64, [usize; 3]>::new();
        for (&truth, &prediction) in y_true.iter().zip(y_pred) {
            if Some(truth) == ignore_index {
                continue;
            }
            if !(0..n_classes).contains(&truth) || !(0..n_classes).contains(&prediction) {
                return Err(MetricError::new("mask labels must be in [0, n_classes)"));
            }
            if classes.contains(&truth) {
                let count = counts.entry(truth).or_default();
                count[0] += 1;
                count[2] += usize::from(truth == prediction);
            }
            if classes.contains(&prediction) {
                counts.entry(prediction).or_default()[1] += 1;
            }
        }
        Ok(Self { counts, classes })
    }

    /// Averages classes with a nonzero union. An empty union in every class returns −1.
    pub fn mean_iou(&self) -> f64 {
        if self.counts.is_empty() {
            return -1.0;
        }
        self.counts.values().copied().map(class_iou).sum::<f64>() / self.counts.len() as f64
    }

    /// Returns IoU in class order, with −1 for a class absent from both masks.
    pub fn class_iou(&self) -> Result<Vec<f64>> {
        let mut scores = Vec::new();
        scores
            .try_reserve_exact((self.classes.end - self.classes.start) as usize)
            .map_err(|_| MetricError::new("class count is too large"))?;
        scores.extend(
            self.classes
                .clone()
                .map(|class| self.counts.get(&class).copied().map_or(-1.0, class_iou)),
        );
        Ok(scores)
    }

    /// Uses inverse reference support (`power` is 0, 1, or 2) for generalized Dice.
    pub fn generalized_dice(&self, power: i32) -> Result<f64> {
        if !(0..=2).contains(&power) {
            return Err(MetricError::new("Dice weighting power must be 0, 1, or 2"));
        }
        let (numerator, denominator) = self.counts.values().fold((0.0, 0.0), |sum, counts| {
            let [truth, prediction, intersection] = counts.map(|count| count as f64);
            let weight = if power == 0 {
                1.0
            } else if truth > 0.0 {
                truth.powi(-power)
            } else {
                0.0
            };
            (
                sum.0 + 2.0 * intersection * weight,
                sum.1 + (truth + prediction) * weight,
            )
        });
        Ok(if denominator == 0.0 {
            0.0
        } else {
            numerator / denominator
        })
    }
}

fn class_iou(counts: [usize; 3]) -> f64 {
    let [truth, prediction, intersection] = counts.map(|count| count as f64);
    intersection / (truth + prediction - intersection)
}

/// Treats predictions strictly above `threshold` as foreground (label 1).
pub fn threshold_mask(probabilities: &[f64], threshold: f64) -> Result<Vec<i64>> {
    if !(0.0..=1.0).contains(&threshold) || probabilities.iter().any(|p| !(0.0..=1.0).contains(p)) {
        return Err(MetricError::new(
            "probabilities and threshold must be in [0, 1]",
        ));
    }
    Ok(probabilities
        .iter()
        .map(|&p| i64::from(p > threshold))
        .collect())
}

pub fn dice_score(y_true: &[i64], y_pred: &[i64], shape: &[usize], label: i64) -> Result<f64> {
    overlap_score(
        SegmentationMetric::Dice,
        y_true,
        y_pred,
        shape,
        label,
        SMOOTH,
    )
}

pub fn iou_score(y_true: &[i64], y_pred: &[i64], shape: &[usize], label: i64) -> Result<f64> {
    overlap_score(
        SegmentationMetric::IoU,
        y_true,
        y_pred,
        shape,
        label,
        SMOOTH,
    )
}

pub fn sensitivity(y_true: &[i64], y_pred: &[i64], shape: &[usize], label: i64) -> Result<f64> {
    overlap_score(
        SegmentationMetric::Sensitivity,
        y_true,
        y_pred,
        shape,
        label,
        SMOOTH,
    )
}

pub fn specificity(y_true: &[i64], y_pred: &[i64], shape: &[usize], label: i64) -> Result<f64> {
    overlap_score(
        SegmentationMetric::Specificity,
        y_true,
        y_pred,
        shape,
        label,
        SMOOTH,
    )
}

pub fn precision(y_true: &[i64], y_pred: &[i64], shape: &[usize], label: i64) -> Result<f64> {
    overlap_score(
        SegmentationMetric::Precision,
        y_true,
        y_pred,
        shape,
        label,
        SMOOTH,
    )
}

/// Computes a one-vs-rest score with additive smoothing in both terms.
/// A zero denominator returns 1, including when smoothing is disabled.
pub fn overlap_score(
    metric: SegmentationMetric,
    y_true: &[i64],
    y_pred: &[i64],
    shape: &[usize],
    label: i64,
    smooth: f64,
) -> Result<f64> {
    validate_shape(y_true, y_pred, shape)?;
    if !smooth.is_finite() || smooth < 0.0 {
        return Err(MetricError::new("smooth must be nonnegative and finite"));
    }
    overlap(metric, y_true, y_pred, label, smooth)
}

/// Returns one-vs-rest scores in the requested label order.
pub fn score_by_class(
    metric: SegmentationMetric,
    y_true: &[i64],
    y_pred: &[i64],
    shape: &[usize],
    labels: &[i64],
    spacing: Option<&[f64]>,
) -> Result<Vec<f64>> {
    validate_shape(y_true, y_pred, shape)?;
    if labels.is_empty() {
        return Err(MetricError::new("at least one class label is required"));
    }
    labels
        .iter()
        .map(|&label| match metric {
            SegmentationMetric::Hausdorff => {
                hausdorff_distance(y_true, y_pred, shape, label, spacing)
            }
            SegmentationMetric::AverageSymmetricSurfaceDistance => {
                average_symmetric_surface_distance(y_true, y_pred, shape, label, spacing)
            }
            _ => overlap(metric, y_true, y_pred, label, SMOOTH),
        })
        .collect()
}

/// Symmetric maximum nearest-neighbor distance between foreground voxels.
/// An empty foreground in either mask produces positive infinity.
pub fn hausdorff_distance(
    y_true: &[i64],
    y_pred: &[i64],
    shape: &[usize],
    label: i64,
    spacing: Option<&[f64]>,
) -> Result<f64> {
    let (truth, prediction, weights, scale) =
        distance_inputs(y_true, y_pred, shape, label, spacing, false)?;
    if truth.is_empty() || prediction.is_empty() {
        return Ok(f64::INFINITY);
    }
    if truth == prediction {
        return Ok(0.0);
    }
    let forward = directed_distances(&truth, &prediction, shape, &weights);
    let backward = directed_distances(&prediction, &truth, shape, &weights);
    Ok(forward.into_iter().chain(backward).fold(0.0, f64::max) * scale)
}

/// Directed percentile of distances from true foreground to predicted foreground.
/// Percentiles are in [0, 100] and use linear interpolation.
pub fn hausdorff_percentile(
    y_true: &[i64],
    y_pred: &[i64],
    shape: &[usize],
    label: i64,
    spacing: Option<&[f64]>,
    percentile: f64,
) -> Result<f64> {
    if !(0.0..=100.0).contains(&percentile) {
        return Err(MetricError::new("percentile must be in [0, 100]"));
    }
    let (truth, prediction, weights, scale) =
        distance_inputs(y_true, y_pred, shape, label, spacing, false)?;
    if truth.is_empty() || prediction.is_empty() {
        return Ok(f64::INFINITY);
    }
    let mut distances = directed_distances(&truth, &prediction, shape, &weights);
    distances.sort_unstable_by(f64::total_cmp);
    let index = (distances.len() - 1) as f64 * (percentile / 100.0);
    let lower = distances[index.floor() as usize];
    let upper = distances[index.ceil() as usize];
    Ok((lower + (upper - lower) * index.fract()) * scale)
}

/// Mean of the pooled nearest-neighbor distances in both directions.
/// Surface voxels have a face outside the foreground (including at image edges).
/// An empty surface in either mask produces positive infinity.
pub fn average_symmetric_surface_distance(
    y_true: &[i64],
    y_pred: &[i64],
    shape: &[usize],
    label: i64,
    spacing: Option<&[f64]>,
) -> Result<f64> {
    let (truth, prediction, weights, scale) =
        distance_inputs(y_true, y_pred, shape, label, spacing, true)?;
    if truth.is_empty() || prediction.is_empty() {
        return Ok(f64::INFINITY);
    }
    if truth == prediction {
        return Ok(0.0);
    }
    let forward = directed_distances(&truth, &prediction, shape, &weights);
    let backward = directed_distances(&prediction, &truth, shape, &weights);
    let count = forward.len() as f64 + backward.len() as f64;
    Ok(forward.into_iter().chain(backward).sum::<f64>() / count * scale)
}

fn validate_shape(y_true: &[i64], y_pred: &[i64], shape: &[usize]) -> Result<()> {
    let size = shape
        .iter()
        .try_fold(1usize, |size, &axis| size.checked_mul(axis));
    if !(2..=3).contains(&shape.len())
        || size == Some(0)
        || size != Some(y_true.len())
        || y_true.len() != y_pred.len()
    {
        return Err(MetricError::new(
            "mask lengths must match a nonempty 2D or 3D shape",
        ));
    }
    Ok(())
}

fn overlap(
    metric: SegmentationMetric,
    y_true: &[i64],
    y_pred: &[i64],
    label: i64,
    smooth: f64,
) -> Result<f64> {
    let mut counts = [0usize; 4];
    for (&truth, &prediction) in y_true.iter().zip(y_pred) {
        counts[2 * usize::from(truth == label) + usize::from(prediction == label)] += 1;
    }
    let [tn, fp, fn_, tp] = counts.map(|count| count as f64);
    let (numerator, denominator) = match metric {
        SegmentationMetric::Dice => (2.0 * tp, 2.0 * tp + fn_ + fp),
        SegmentationMetric::IoU => (tp, tp + fn_ + fp),
        SegmentationMetric::Sensitivity => (tp, tp + fn_),
        SegmentationMetric::Specificity => (tn, tn + fp),
        SegmentationMetric::Precision => (tp, tp + fp),
        _ => return Err(MetricError::new("metric does not use overlap counts")),
    };
    if denominator == 0.0 {
        return Ok(1.0);
    }
    Ok((numerator + smooth) / (denominator + smooth))
}

type DistanceInputs = (Vec<usize>, Vec<usize>, Vec<f64>, f64);

fn distance_inputs(
    y_true: &[i64],
    y_pred: &[i64],
    shape: &[usize],
    label: i64,
    spacing: Option<&[f64]>,
    surface: bool,
) -> Result<DistanceInputs> {
    validate_shape(y_true, y_pred, shape)?;
    let spacing = spacing.unwrap_or(&[1.0, 1.0, 1.0][..shape.len()]);
    if spacing.len() != shape.len() || spacing.iter().any(|&x| !x.is_finite() || x <= 0.0) {
        return Err(MetricError::new(
            "spacing must contain one positive finite value per axis",
        ));
    }
    let scale = spacing.iter().copied().fold(0.0, f64::max);
    let weights: Vec<_> = spacing.iter().map(|&x| (x / scale).powi(2)).collect();
    if weights.contains(&0.0) {
        return Err(MetricError::new(
            "spacing ratios are too small to represent",
        ));
    }
    let points = |mask: &[i64]| -> Vec<usize> {
        mask.iter()
            .enumerate()
            .filter_map(|(index, &value)| {
                (value == label && (!surface || on_surface(index, mask, shape, label)))
                    .then_some(index)
            })
            .collect()
    };
    Ok((points(y_true), points(y_pred), weights, scale))
}

fn on_surface(index: usize, mask: &[i64], shape: &[usize], label: i64) -> bool {
    let mut stride = 1;
    for &axis in shape.iter().rev() {
        let coordinate = (index / stride) % axis;
        if coordinate == 0
            || coordinate + 1 == axis
            || mask[index - stride] != label
            || mask[index + stride] != label
        {
            return true;
        }
        stride *= axis;
    }
    false
}

fn directed_distances(
    source: &[usize],
    target: &[usize],
    shape: &[usize],
    weights: &[f64],
) -> Vec<f64> {
    let mut costs = vec![f64::INFINITY; shape.iter().product()];
    for &index in target {
        costs[index] = 0.0;
    }
    let max_axis = shape.iter().copied().max().unwrap_or(0);
    let mut line = vec![0.0; max_axis];
    let mut envelope = Vec::with_capacity(max_axis);
    let mut stride = 1;
    for (&axis, &weight) in shape.iter().zip(weights).rev() {
        let period = axis * stride;
        for block in costs.chunks_exact_mut(period) {
            for lane in 0..stride {
                for (value, &cost) in line.iter_mut().zip(block[lane..].iter().step_by(stride)) {
                    *value = cost;
                }
                envelope.clear();
                for (site, &cost) in line[..axis]
                    .iter()
                    .enumerate()
                    .filter(|(_, cost)| cost.is_finite())
                {
                    let mut start = f64::NEG_INFINITY;
                    // Intersections delimit the lower envelope of squared-distance parabolas.
                    while let Some(&(previous, previous_start)) = envelope.last() {
                        start = (site as f64 + previous as f64) / 2.0
                            + ((cost - line[previous]) / (site - previous) as f64) / weight / 2.0;
                        if start > previous_start {
                            break;
                        }
                        envelope.pop();
                        start = f64::NEG_INFINITY;
                    }
                    envelope.push((site, start));
                }
                if envelope.is_empty() {
                    continue;
                }
                let mut nearest = 0;
                for (index, output) in block[lane..].iter_mut().step_by(stride).enumerate() {
                    while nearest + 1 < envelope.len() && envelope[nearest + 1].1 < index as f64 {
                        nearest += 1;
                    }
                    let site = envelope[nearest].0;
                    *output = line[site] + weight * (index as f64 - site as f64).powi(2);
                }
            }
        }
        stride = period;
    }
    source.iter().map(|&index| costs[index].sqrt()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_respects_labels_and_smoothing() {
        let truth = [0, 1, 1, 2, 2, 1];
        let prediction = [0, 1, 2, 2, 0, 1];
        assert_eq!(
            dice_score(&truth, &prediction, &[2, 3], 1).unwrap(),
            (4.0 + SMOOTH) / (5.0 + SMOOTH)
        );
        assert_eq!(
            iou_score(&truth, &prediction, &[2, 3], 2).unwrap(),
            (1.0 + SMOOTH) / (3.0 + SMOOTH)
        );
        let scores = score_by_class(
            SegmentationMetric::Precision,
            &truth,
            &prediction,
            &[2, 3],
            &[2, 1],
            None,
        )
        .unwrap();
        assert_eq!(scores, vec![(1.0 + SMOOTH) / (2.0 + SMOOTH), 1.0]);
        assert_eq!(sensitivity(&truth, &prediction, &[2, 3], 9).unwrap(), 1.0);
        assert_eq!(
            threshold_mask(&[0.0, 0.5, 0.6], 0.5).unwrap(),
            vec![0, 0, 1]
        );
        assert!(threshold_mask(&[f64::NAN], 0.5).is_err());
        assert!(dice_score(&truth, &prediction, &[3, 3], 1).is_err());
    }

    #[test]
    fn distances_use_row_major_axes_and_spacing() {
        let truth = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let prediction = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        let expected = 41.0f64.sqrt();
        let spacing = Some(&[4.0, 3.0, 2.0][..]);
        let shape = &[2, 2, 3];
        assert_eq!(
            hausdorff_distance(&truth, &prediction, shape, 1, spacing).unwrap(),
            expected
        );
        assert_eq!(
            average_symmetric_surface_distance(&truth, &prediction, shape, 1, spacing).unwrap(),
            expected
        );
        assert_eq!(
            hausdorff_distance(&truth, &prediction, shape, 2, None).unwrap(),
            f64::INFINITY
        );
    }

    #[test]
    fn partial_distance_uses_directed_linear_percentile() {
        let truth = [1, 1, 0, 0, 0, 0];
        let prediction = [1, 0, 1, 0, 0, 0];
        assert_eq!(
            hausdorff_percentile(&truth, &prediction, &[2, 3], 1, None, 25.0).unwrap(),
            0.25
        );
        assert_eq!(
            average_symmetric_surface_distance(&truth, &prediction, &[2, 3], 1, None).unwrap(),
            0.5
        );
    }

    #[test]
    fn distance_transform_matches_direct_search() {
        let points = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let targets = [0, 4, 11];
        let distances = directed_distances(&points, &targets, &[2, 2, 3], &[1.0, 0.5, 0.25]);
        let coordinate = |i: usize| [(i / 6) as f64, ((i / 3) % 2) as f64, (i % 3) as f64];
        for (&point, distance) in points.iter().zip(distances) {
            let [x, y, z] = coordinate(point);
            let expected = targets
                .iter()
                .map(|&target| {
                    let [a, b, c] = coordinate(target);
                    ((x - a).powi(2) + 0.5 * (y - b).powi(2) + 0.25 * (z - c).powi(2)).sqrt()
                })
                .fold(f64::INFINITY, f64::min);
            assert_eq!(distance, expected, "point {point}");
        }
    }
}
