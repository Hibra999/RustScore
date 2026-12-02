//! Panoptic label agreement for batches of dense segment maps.

use crate::{MetricError, Result};
use std::collections::{BTreeMap, BTreeSet};

/// Category and instance ID for one point in a dense panoptic map.
pub type Pixel = [i64; 2];
type Segment = Option<(usize, i64)>;

#[derive(Clone, Copy, Debug, Default)]
pub struct Quality {
    pub pq: f64,
    pub sq: f64,
    pub rq: f64,
}

#[derive(Debug)]
pub struct PanopticReport {
    pub mean: Quality,
    /// Sorted thing categories followed by sorted stuff categories.
    pub per_class: Vec<Quality>,
}

#[derive(Default)]
struct Counts {
    iou: f64,
    matched: usize,
    false_positives: usize,
    false_negatives: usize,
}

impl Counts {
    fn quality(&self) -> (Quality, bool) {
        let positives = self.matched as f64;
        let denominator =
            positives + 0.5 * (self.false_positives as f64 + self.false_negatives as f64);
        if denominator == 0.0 {
            return (Quality::default(), false);
        }
        let sq = if self.matched == 0 {
            0.0
        } else {
            self.iou / positives
        };
        let rq = positives / denominator;
        (
            Quality {
                pq: sq * rq,
                sq,
                rq,
            },
            true,
        )
    }
}

fn accumulate_image(
    truth: &[Pixel],
    predictions: &[Pixel],
    categories: &BTreeMap<i64, usize>,
    first_stuff: usize,
    allow_unknown_preds_category: bool,
    modified: bool,
    counts: &mut [Counts],
) -> Result<()> {
    let segment = |&[category, instance]: &Pixel| {
        categories
            .get(&category)
            .map(|&class| (class, if class < first_stuff { instance } else { 0 }))
    };
    let mut target_counts = BTreeMap::<Segment, usize>::new();
    let mut predicted_counts = BTreeMap::<Segment, usize>::new();
    let mut intersections = BTreeMap::<(Segment, Segment), usize>::new();
    for (target, prediction) in truth.iter().zip(predictions) {
        let predicted_color = segment(prediction);
        if predicted_color.is_none() && !allow_unknown_preds_category {
            return Err(MetricError::new(format!(
                "unknown panoptic prediction category: {}",
                prediction[0]
            )));
        }
        let target_color = segment(target);
        *target_counts.entry(target_color).or_default() += 1;
        *predicted_counts.entry(predicted_color).or_default() += 1;
        *intersections
            .entry((predicted_color, target_color))
            .or_default() += 1;
    }

    let overlap = |a, b| intersections.get(&(a, b)).copied().unwrap_or(0);
    let modified_stuff = |class| modified && class >= first_stuff;
    let mut matched_predictions = BTreeSet::new();
    let mut matched_targets = BTreeSet::new();
    for (&(prediction, target), &intersection) in &intersections {
        let (Some((class, _)), Some((target_class, _))) = (prediction, target) else {
            continue;
        };
        if class != target_class {
            continue;
        }
        let union = (predicted_counts[&prediction] - overlap(prediction, None))
            + (target_counts[&target] - overlap(None, target))
            - intersection;
        let iou = intersection as f64 / union as f64;
        if modified_stuff(class) {
            counts[class].iou += iou;
        } else if intersection > union / 2 {
            matched_predictions.insert(prediction);
            matched_targets.insert(target);
            counts[class].iou += iou;
            counts[class].matched += 1;
        }
    }

    for (&color, &area) in &target_counts {
        if let Some((class, _)) = color {
            if modified_stuff(class) {
                // There is one instance of each stuff category per target image.
                counts[class].matched += 1;
            } else if !matched_targets.contains(&color) && overlap(None, color) <= area / 2 {
                counts[class].false_negatives += 1;
            }
        }
    }
    for (&color, &area) in &predicted_counts {
        if let Some((class, _)) = color {
            if !modified_stuff(class)
                && !matched_predictions.contains(&color)
                && overlap(color, None) <= area / 2
            {
                counts[class].false_positives += 1;
            }
        }
    }
    Ok(())
}

fn evaluate(
    truth: &[Vec<Pixel>],
    predictions: &[Vec<Pixel>],
    things: &[i64],
    stuffs: &[i64],
    allow_unknown_preds_category: bool,
    modified: bool,
) -> Result<PanopticReport> {
    if truth.is_empty()
        || truth.len() != predictions.len()
        || truth
            .iter()
            .zip(predictions)
            .any(|(target, prediction)| target.is_empty() || target.len() != prediction.len())
    {
        return Err(MetricError::new(
            "panoptic truth and prediction batches must have equal nonempty image shapes",
        ));
    }
    let things: BTreeSet<_> = things.iter().copied().collect();
    let stuffs: BTreeSet<_> = stuffs.iter().copied().collect();
    if !things.is_disjoint(&stuffs) || (things.is_empty() && stuffs.is_empty()) {
        return Err(MetricError::new(
            "things and stuffs must be disjoint and define at least one category",
        ));
    }
    let categories: BTreeMap<_, _> = things
        .iter()
        .chain(&stuffs)
        .copied()
        .zip(0_usize..)
        .collect();
    let mut counts: Vec<_> = (0..categories.len()).map(|_| Counts::default()).collect();
    for (target, predicted) in truth.iter().zip(predictions) {
        accumulate_image(
            target,
            predicted,
            &categories,
            things.len(),
            allow_unknown_preds_category,
            modified,
            &mut counts,
        )?;
    }
    let mut means = Quality::default();
    let mut present = 0;
    let per_class = counts
        .iter()
        .map(|counts| {
            let (quality, observed) = counts.quality();
            if observed {
                present += 1;
                means.pq += quality.pq;
                means.sq += quality.sq;
                means.rq += quality.rq;
            }
            quality
        })
        .collect();
    let n = present as f64;
    Ok(PanopticReport {
        mean: Quality {
            pq: means.pq / n,
            sq: means.sq / n,
            rq: means.rq / n,
        },
        per_class,
    })
}

/// Panoptic quality and its segmentation and recognition components.
pub fn panoptic_quality(
    truth: &[Vec<Pixel>],
    predictions: &[Vec<Pixel>],
    things: &[i64],
    stuffs: &[i64],
    allow_unknown_preds_category: bool,
) -> Result<PanopticReport> {
    evaluate(
        truth,
        predictions,
        things,
        stuffs,
        allow_unknown_preds_category,
        false,
    )
}

/// Modified panoptic quality. A stuff class averages IoU over its target images.
pub fn modified_panoptic_quality(
    truth: &[Vec<Pixel>],
    predictions: &[Vec<Pixel>],
    things: &[i64],
    stuffs: &[i64],
    allow_unknown_preds_category: bool,
) -> Result<f64> {
    Ok(evaluate(
        truth,
        predictions,
        things,
        stuffs,
        allow_unknown_preds_category,
        true,
    )?
    .mean
    .pq)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modified_quality_counts_stuff_at_half_overlap() {
        let truth = [vec![[0, 1], [0, 0], [6, 2], [7, 8], [6, 7], [255, 0]]];
        let predictions = [vec![[0, 0], [0, 1], [6, 8], [7, 3], [0, 2], [1, 0]]];
        let things = [0, 1];
        let stuffs = [6, 7];
        let ordinary = panoptic_quality(&truth, &predictions, &things, &stuffs, false).unwrap();
        assert!((ordinary.mean.pq - 0.6).abs() < 1e-12);
        assert_eq!(ordinary.mean.sq, 2.0 / 3.0);
        assert!((ordinary.mean.rq - 0.6).abs() < 1e-12);
        assert_eq!(
            ordinary
                .per_class
                .iter()
                .map(|row| row.pq)
                .collect::<Vec<_>>(),
            vec![0.8, 0.0, 0.0, 1.0]
        );
        let modified =
            modified_panoptic_quality(&truth, &predictions, &things, &stuffs, false).unwrap();
        assert!((modified - 2.3 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn void_pixels_adjust_union_and_mask_disagreements() {
        let actual = [vec![[1, 5], [1, 5], [255, 0]]];
        let predicted = [vec![[1, 8], [255, 0], [1, 8]]];
        assert!(panoptic_quality(&actual, &predicted, &[1], &[], false).is_err());
        assert_eq!(
            panoptic_quality(&actual, &predicted, &[1], &[], true)
                .unwrap()
                .mean
                .pq,
            1.0
        );
        let distinct = [vec![[1, 3], [1, 3], [1, 3]]];
        let void = [vec![[255, 0], [255, 0], [255, 0]]];
        assert!(panoptic_quality(&distinct, &void, &[1], &[], true)
            .unwrap()
            .mean
            .pq
            .is_nan());
        assert!(panoptic_quality(&actual, &predicted, &[1], &[1], true).is_err());
    }

    #[test]
    fn things_are_matched_independently_per_image() {
        let actual = [vec![[1, 0], [1, 0]], vec![[1, 0], [1, 0]]];
        let predicted = [vec![[1, 0], [1, 1]], vec![[1, 1], [1, 1]]];
        let report = panoptic_quality(&actual, &predicted, &[1], &[], false).unwrap();
        assert_eq!(report.mean.pq, 0.4);
    }
}
