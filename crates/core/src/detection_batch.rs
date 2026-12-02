//! Intersection-over-union reports for labeled sets of detections in aligned images.

use crate::detection::{box_overlap, BoundingBox, BoxOverlap};
use crate::{MetricError, Result};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub struct Detection {
    pub bounds: BoundingBox,
    pub label: i64,
}

#[derive(Clone, Copy)]
pub struct Options {
    pub threshold: Option<f64>,
    pub respect_labels: bool,
    pub class_metrics: bool,
}

#[derive(Default)]
struct Accumulator {
    sum: f64,
    count: usize,
}

impl Accumulator {
    fn add(&mut self, value: f64) {
        self.sum += value;
        self.count += 1;
    }
    fn mean(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.sum / self.count as f64
        }
    }
}

pub struct OverlapSummary {
    pub overall: f64,
    pub per_class: Vec<(i64, f64)>,
}

/// Aggregate pair overlaps over a collection of images using TorchMetrics filtering.
pub fn score_boxes(
    reference: &[Vec<Detection>],
    prediction: &[Vec<Detection>],
    metric: BoxOverlap,
    options: Options,
) -> Result<OverlapSummary> {
    if reference.len() != prediction.len()
        || reference.is_empty()
        || options.threshold.is_some_and(|t| !t.is_finite())
    {
        return Err(MetricError::new(
            "box reports require aligned image lists and a finite threshold",
        ));
    }
    let mut overall = Accumulator::default();
    let mut classes = BTreeMap::<i64, Accumulator>::new();
    for (a, b) in reference.iter().zip(prediction) {
        if options.class_metrics {
            for item in a.iter().chain(b) {
                classes.entry(item.label).or_default();
            }
        }
        if a.is_empty() || b.is_empty() {
            if options.class_metrics && a.is_empty() && !b.is_empty() {
                return Err(MetricError::new(
                    "per-class reporting needs reference labels for images with detections",
                ));
            }
            let len = a.len().max(b.len());
            let pairs = if options.respect_labels {
                len
            } else {
                len.checked_mul(len)
                    .ok_or_else(|| MetricError::new("too many box pairs"))?
            };
            overall.count = overall
                .count
                .checked_add(pairs)
                .ok_or_else(|| MetricError::new("too many box pairs"))?;
            if options.class_metrics {
                for item in a {
                    classes.get_mut(&item.label).expect("existing class").count +=
                        if options.respect_labels { 1 } else { len };
                }
            }
            continue;
        }
        for actual in a {
            for predicted in b {
                if options.respect_labels && actual.label != predicted.label {
                    continue;
                }
                let score = box_overlap(actual.bounds, predicted.bounds, metric);
                if options.threshold.is_some_and(|t| score < t) {
                    continue;
                }
                overall.add(score);
                if options.class_metrics {
                    classes
                        .get_mut(&actual.label)
                        .expect("existing class")
                        .add(score);
                }
            }
        }
    }
    Ok(OverlapSummary {
        overall: overall.mean(),
        per_class: classes
            .iter()
            .map(|(&id, rate)| (id, rate.mean()))
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_reports_filter_labels_and_thresholds() {
        let original = BoundingBox::new([0.0, 0.0, 2.0, 2.0]).unwrap();
        let partial = BoundingBox::new([1.0, 1.0, 3.0, 3.0]).unwrap();
        let a = [vec![
            Detection {
                bounds: original,
                label: 1,
            },
            Detection {
                bounds: original,
                label: 2,
            },
        ]];
        let b = [vec![
            Detection {
                bounds: partial,
                label: 1,
            },
            Detection {
                bounds: original,
                label: 2,
            },
        ]];
        let opt = Options {
            threshold: Some(0.2),
            respect_labels: true,
            class_metrics: true,
        };
        let values = score_boxes(&a, &b, BoxOverlap::IoU, opt).unwrap();
        assert_eq!(values.overall, 1.0);
        assert_eq!(values.per_class, vec![(1, 0.0), (2, 1.0)]);
        assert_eq!(
            score_boxes(&a, &[Vec::new()], BoxOverlap::IoU, opt)
                .unwrap()
                .overall,
            0.0
        );
    }
}
