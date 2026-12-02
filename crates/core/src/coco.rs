//! COCO interpolated average precision for non-crowd bounding-box detection.

use crate::detection::{box_overlap, BoundingBox, BoxOverlap};
use crate::{MetricError, Result};
use std::collections::BTreeMap;

pub mod report;

#[derive(Clone, Copy, Debug)]
pub struct Annotation {
    pub image: i64,
    pub category: i64,
    pub bounds: BoundingBox,
}

#[derive(Clone, Copy, Debug)]
pub struct Detection {
    pub annotation: Annotation,
    pub score: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub enum Average {
    #[default]
    Macro,
    Micro,
}

#[derive(Clone, Copy, Debug)]
pub struct MapOptions<'a> {
    pub iou_thresholds: Option<&'a [f64]>,
    pub rec_thresholds: Option<&'a [f64]>,
    pub max_detections: usize,
    pub average: Average,
}

impl Default for MapOptions<'_> {
    fn default() -> Self {
        Self {
            iou_thresholds: None,
            rec_thresholds: None,
            max_detections: 100,
            average: Average::Macro,
        }
    }
}

#[derive(Default)]
struct Image {
    truth: Vec<BoundingBox>,
    predictions: Vec<Detection>,
}

pub fn default_iou_grid() -> [f64; 10] {
    std::array::from_fn(|i| {
        if i == 9 {
            0.95
        } else {
            0.5 + i as f64 * ((0.95 - 0.5) / 9.0)
        }
    })
}
pub fn default_recall_grid() -> [f64; 101] {
    std::array::from_fn(|i| i as f64 * 0.01)
}

fn validated_grid(values: &[f64], name: &str) -> Result<()> {
    if values.is_empty()
        || values.iter().any(|value| !(0.0..=1.0).contains(value))
        || values.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(MetricError::new(format!(
            "{name} must be a nonempty increasing grid in [0, 1]"
        )));
    }
    Ok(())
}

fn image_matches(image: &Image, iou_grid: &[f64], scores: &mut [Vec<(f64, bool)>]) {
    let overlaps: Vec<Vec<f64>> = image
        .predictions
        .iter()
        .map(|detection| {
            image
                .truth
                .iter()
                .map(|&target| box_overlap(target, detection.annotation.bounds, BoxOverlap::IoU))
                .collect()
        })
        .collect();
    let mut used = vec![false; image.truth.len()];
    for (&threshold, scores) in iou_grid.iter().zip(scores) {
        used.fill(false);
        for (detection, row) in image.predictions.iter().zip(&overlaps) {
            let mut best_overlap = threshold.min(1.0 - 1e-10);
            let mut best_target = None;
            for (index, &overlap) in row.iter().enumerate() {
                if !used[index] && overlap >= best_overlap {
                    // COCO picks the last eligible ground truth when overlaps tie.
                    best_overlap = overlap;
                    best_target = Some(index);
                }
            }
            if let Some(index) = best_target {
                used[index] = true;
            }
            scores.push((detection.score, best_target.is_some()));
        }
    }
}

fn average_precision(ranked: &mut [(f64, bool)], positives: usize, recall_grid: &[f64]) -> f64 {
    ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).expect("scores are finite"));
    let mut true_positives = 0;
    let mut recall = Vec::with_capacity(ranked.len());
    let mut precision = Vec::with_capacity(ranked.len());
    for (index, &(_, matched)) in ranked.iter().enumerate() {
        true_positives += usize::from(matched);
        recall.push(true_positives as f64 / positives as f64);
        precision.push(true_positives as f64 / (index + 1) as f64);
    }
    let mut upper_precision = 0.0_f64;
    for value in precision.iter_mut().rev() {
        upper_precision = upper_precision.max(*value);
        *value = upper_precision;
    }
    recall_grid
        .iter()
        .map(|&threshold| {
            let index = recall.partition_point(|&reached| reached < threshold);
            precision.get(index).copied().unwrap_or(0.0)
        })
        .sum::<f64>()
        / recall_grid.len() as f64
}

/// COCO mAP over the full area range for axis-aligned boxes with no crowd or ignore annotations.
/// Macro averages classes present in the reference. Micro puts all labels in one class.
/// The COCO missing-score sentinel is -1 if there are no ground truth annotations.
pub fn mean_average_precision(
    truth: &[Annotation],
    predictions: &[Detection],
    options: MapOptions<'_>,
) -> Result<f64> {
    // Preserve COCO's float64 linspace grids, including its rounding at recall boundaries.
    let default_iou = default_iou_grid();
    let default_recall = default_recall_grid();
    let iou_grid = options.iou_thresholds.unwrap_or(&default_iou);
    let recall_grid = options.rec_thresholds.unwrap_or(&default_recall);
    validated_grid(iou_grid, "iou_thresholds")?;
    validated_grid(recall_grid, "rec_thresholds")?;
    if options.max_detections == 0 {
        return Err(MetricError::new("max_detections must be positive"));
    }
    if predictions
        .iter()
        .any(|prediction| !prediction.score.is_finite())
    {
        return Err(MetricError::new(
            "detection confidence scores must be finite",
        ));
    }
    if truth.is_empty() {
        return Ok(-1.0);
    }

    let category = |label| match options.average {
        Average::Macro => label,
        Average::Micro => 0,
    };
    let mut by_class: BTreeMap<i64, BTreeMap<i64, Image>> = BTreeMap::new();
    for annotation in truth {
        by_class
            .entry(category(annotation.category))
            .or_default()
            .entry(annotation.image)
            .or_default()
            .truth
            .push(annotation.bounds);
    }
    for &detection in predictions {
        let annotation = detection.annotation;
        if let Some(images) = by_class.get_mut(&category(annotation.category)) {
            images
                .entry(annotation.image)
                .or_default()
                .predictions
                .push(detection);
        }
    }

    let mut sum = 0.0;
    for images in by_class.values_mut() {
        let mut scores = vec![Vec::new(); iou_grid.len()];
        let mut positives = 0;
        for image in images.values_mut() {
            positives += image.truth.len();
            image
                .predictions
                .sort_by(|a, b| b.score.partial_cmp(&a.score).expect("scores are finite"));
            image.predictions.truncate(options.max_detections);
            image_matches(image, iou_grid, &mut scores);
        }
        for ranked in &mut scores {
            sum += average_precision(ranked, positives, recall_grid);
        }
    }
    Ok(sum / (by_class.len() as f64 * iou_grid.len() as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn annotation(image: i64, category: i64, x: f64) -> Annotation {
        Annotation {
            image,
            category,
            bounds: BoundingBox::new([x, 0.0, x + 2.0, 2.0]).unwrap(),
        }
    }

    #[test]
    fn competition_is_image_local_but_precision_is_globally_ranked() {
        let first = annotation(0, 0, 0.0);
        let second = annotation(1, 0, 0.0);
        let truth = [first, second];
        let predictions = [
            Detection {
                annotation: annotation(0, 0, 3.0),
                score: 0.96,
            },
            Detection {
                annotation: second,
                score: 0.95,
            },
            Detection {
                annotation: first,
                score: 0.94,
            },
        ];
        let full = mean_average_precision(&truth, &predictions, MapOptions::default()).unwrap();
        assert!((full - 2.0 / 3.0).abs() < 1e-12);
        let limited = mean_average_precision(
            &truth,
            &predictions,
            MapOptions {
                max_detections: 1,
                ..MapOptions::default()
            },
        )
        .unwrap();
        assert!((limited - 51.0 / 202.0).abs() < 1e-12);
    }

    #[test]
    fn label_averages_and_absent_ground_truth() {
        let truth = [annotation(0, 1, 0.0)];
        let predictions = [Detection {
            annotation: annotation(0, 2, 0.0),
            score: 1.0,
        }];
        assert_eq!(
            mean_average_precision(&truth, &predictions, MapOptions::default()).unwrap(),
            0.0
        );
        let micro = MapOptions {
            average: Average::Micro,
            ..MapOptions::default()
        };
        assert_eq!(
            mean_average_precision(&truth, &predictions, micro).unwrap(),
            1.0
        );
        assert_eq!(
            mean_average_precision(&[], &predictions, micro).unwrap(),
            -1.0
        );
    }

    #[test]
    fn custom_iou_and_recall_grids_and_stable_confidence_ties() {
        let truth = [annotation(2, 1, 0.0)];
        let predictions = [
            Detection {
                annotation: annotation(0, 1, 0.0),
                score: 0.5,
            },
            Detection {
                annotation: annotation(2, 1, 0.5),
                score: 0.5,
            },
        ];
        let options = MapOptions {
            iou_thresholds: Some(&[0.5, 0.75]),
            rec_thresholds: Some(&[0.0, 1.0]),
            ..MapOptions::default()
        };
        assert_eq!(
            mean_average_precision(&truth, &predictions, options).unwrap(),
            0.25
        );
        assert!(mean_average_precision(
            &truth,
            &predictions,
            MapOptions {
                iou_thresholds: Some(&[0.75, 0.5]),
                ..options
            }
        )
        .is_err());
    }

    #[test]
    fn recall_boundary_matches_coco_default_grid() {
        let truth: Vec<_> = (0..100).map(|image| annotation(image, 0, 0.0)).collect();
        let predictions: Vec<_> = truth
            .iter()
            .take(35)
            .map(|&annotation| Detection {
                annotation,
                score: 0.5,
            })
            .collect();
        let map = mean_average_precision(&truth, &predictions, MapOptions::default()).unwrap();
        assert!((map - 35.0 / 101.0).abs() < 1e-12);
    }
}
