//! COCO precision and recall summaries for bounding boxes or binary instance masks.

use crate::{MetricError, Result};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone)]
pub enum Region {
    Bounds([f64; 4]),
    Mask {
        height: usize,
        width: usize,
        pixels: Vec<bool>,
    },
}

impl Region {
    pub fn area(&self) -> Result<f64> {
        match self {
            Self::Bounds([x, y, right, bottom]) => {
                let w = right - x;
                let h = bottom - y;
                let area = w * h;
                if w <= 0.0 || h <= 0.0 || !area.is_finite() {
                    return Err(MetricError::new("boxes must have positive finite area"));
                }
                Ok(area)
            }
            Self::Mask {
                height,
                width,
                pixels,
            } => {
                if *height == 0 || *width == 0 || height.checked_mul(*width) != Some(pixels.len()) {
                    return Err(MetricError::new(
                        "instance masks must have a valid height and width",
                    ));
                }
                Ok(pixels.iter().filter(|&&set| set).count() as f64)
            }
        }
    }
    fn intersection(&self, other: &Self) -> Result<f64> {
        match (self, other) {
            (Self::Bounds(a), Self::Bounds(b)) => {
                let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
                let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
                Ok(w * h)
            }
            (
                Self::Mask {
                    height: h,
                    width: w,
                    pixels: a,
                },
                Self::Mask {
                    height,
                    width,
                    pixels: b,
                },
            ) if (h, w) == (height, width) => {
                Ok(a.iter().zip(b).filter(|&(x, y)| *x && *y).count() as f64)
            }
            _ => Err(MetricError::new(
                "instances in each image must have the same geometry type and mask dimensions",
            )),
        }
    }
}

pub struct Reference {
    pub region: Region,
    pub label: i64,
    pub crowd: bool,
    pub report_area: Option<f64>,
}

pub struct Prediction {
    pub region: Region,
    pub label: i64,
    pub score: f64,
}

pub struct Options<'a> {
    pub thresholds: &'a [f64],
    pub recall_grid: &'a [f64],
    pub max_detections: [usize; 3],
    pub micro: bool,
    pub class_metrics: bool,
}

pub struct Report {
    pub summary: [f64; 12],
    pub labels: Vec<i64>,
    pub class_precision: Vec<f64>,
    pub class_recall: Vec<f64>,
}

#[derive(Default)]
struct Image<'a> {
    reference: Vec<(&'a Reference, f64)>,
    prediction: Vec<(&'a Prediction, f64)>,
}

const AREAS: [[f64; 2]; 4] = [[0.0, 1e10], [0.0, 1024.0], [1024.0, 9216.0], [9216.0, 1e10]];

fn area_range([low, high]: [f64; 2], area: f64) -> bool {
    (low..=high).contains(&area)
}

fn summary(groups: &[Vec<Image<'_>>], options: &Options<'_>) -> Result<[f64; 12]> {
    let mut sums = [0.0; 12];
    let mut counts = [0usize; 12];
    for group in groups {
        let prepared = group
            .iter()
            .map(|image| {
                let mut predictions = image.prediction.clone();
                predictions.sort_by(|(a, _), (b, _)| {
                    b.score.partial_cmp(&a.score).expect("finite scores")
                });
                predictions.truncate(options.max_detections[2]);
                let overlaps = predictions
                    .iter()
                    .map(|&(pred, pred_area)| {
                        image
                            .reference
                            .iter()
                            .map(|&(reference, area)| {
                                let intersection = pred.region.intersection(&reference.region)?;
                                let divisor = if reference.crowd {
                                    pred_area
                                } else {
                                    pred_area + area - intersection
                                };
                                Ok(if intersection == 0.0 {
                                    0.0
                                } else {
                                    intersection / divisor
                                })
                            })
                            .collect::<Result<Vec<_>>>()
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok((predictions, overlaps))
            })
            .collect::<Result<Vec<_>>>()?;
        for (range, bounds) in AREAS.into_iter().enumerate() {
            let ignored = group
                .iter()
                .map(|image| {
                    image
                        .reference
                        .iter()
                        .map(|&(ann, area)| {
                            ann.crowd || !area_range(bounds, ann.report_area.unwrap_or(area))
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let positives = ignored.iter().flatten().filter(|&&ig| !ig).count();
            if positives == 0 {
                continue;
            }
            for &t in options.thresholds {
                let mut ranked: [Vec<(f64, bool)>; 3] = std::array::from_fn(|_| Vec::new());
                for ((image, (predictions, overlaps)), ignored) in
                    group.iter().zip(&prepared).zip(&ignored)
                {
                    let mut used = vec![false; image.reference.len()];
                    // Regular references have priority over ignored ones, including crowd regions.
                    let ordered = (0..used.len())
                        .filter(|&i| !ignored[i])
                        .chain((0..used.len()).filter(|&i| ignored[i]))
                        .collect::<Vec<_>>();
                    for (pos, (&(pred, area), overlaps)) in
                        predictions.iter().zip(overlaps).enumerate()
                    {
                        let mut best = None;
                        let mut minimum = t.min(1.0 - 1e-10);
                        for &i in &ordered {
                            let candidate = image.reference[i].0;
                            if used[i] && !candidate.crowd {
                                continue;
                            }
                            if best.is_some_and(|i: usize| !ignored[i]) && ignored[i] {
                                break;
                            }
                            if overlaps[i] >= minimum {
                                best = Some(i);
                                minimum = overlaps[i];
                            }
                        }
                        let matched = if let Some(i) = best {
                            used[i] = true;
                            if ignored[i] {
                                continue;
                            }
                            true
                        } else {
                            if !area_range(bounds, area) {
                                continue;
                            }
                            false
                        };
                        for (ranked, &cap) in ranked.iter_mut().zip(&options.max_detections) {
                            if pos < cap {
                                ranked.push((pred.score, matched))
                            }
                        }
                    }
                }
                let push =
                    |sums: &mut [f64; 12], counts: &mut [usize; 12], index: usize, value: f64| {
                        sums[index] += value;
                        counts[index] += 1;
                    };
                let recall_at = |ranked: &[(f64, bool)]| {
                    ranked.iter().filter(|(_, matched)| *matched).count() as f64 / positives as f64
                };
                if range == 0 {
                    for (i, ranked) in ranked.iter().enumerate() {
                        push(&mut sums, &mut counts, 6 + i, recall_at(ranked));
                    }
                    if let Some(i) = options.max_detections.iter().position(|&x| x == 100) {
                        let value = super::average_precision(
                            &mut ranked[i],
                            positives,
                            options.recall_grid,
                        );
                        push(&mut sums, &mut counts, 0, value);
                    }
                    if t == 0.5 || t == 0.75 {
                        let value = super::average_precision(
                            &mut ranked[2],
                            positives,
                            options.recall_grid,
                        );
                        push(&mut sums, &mut counts, if t == 0.5 { 1 } else { 2 }, value);
                    }
                } else {
                    let value =
                        super::average_precision(&mut ranked[2], positives, options.recall_grid);
                    push(&mut sums, &mut counts, range + 2, value);
                    push(&mut sums, &mut counts, range + 8, recall_at(&ranked[2]));
                }
            }
        }
    }
    Ok(std::array::from_fn(|i| {
        if counts[i] == 0 {
            -1.0
        } else {
            sums[i] / counts[i] as f64
        }
    }))
}

pub fn report(
    references: &[Vec<Reference>],
    predictions: &[Vec<Prediction>],
    options: &Options<'_>,
) -> Result<Report> {
    if references.len() != predictions.len() {
        return Err(MetricError::new(
            "reference and prediction image lists must align",
        ));
    }
    super::validated_grid(options.thresholds, "iou_thresholds")?;
    super::validated_grid(options.recall_grid, "rec_thresholds")?;
    if options.max_detections[0] == 0 || options.max_detections.windows(2).any(|v| v[0] >= v[1]) {
        return Err(MetricError::new(
            "max_detection_thresholds needs three strictly increasing positive limits",
        ));
    }
    let mut category_images = BTreeMap::<i64, BTreeMap<usize, Image<'_>>>::new();
    let mut global_images = BTreeMap::<usize, Image<'_>>::new();
    let mut labels = BTreeSet::new();
    for (i, (reference, prediction)) in references.iter().zip(predictions).enumerate() {
        for ann in reference {
            let area = ann.region.area()?;
            if ann.report_area.is_some_and(|a| !a.is_finite() || a < 0.0) {
                return Err(MetricError::new(
                    "annotation area must be finite and nonnegative",
                ));
            }
            labels.insert(ann.label);
            if !options.micro || options.class_metrics {
                category_images
                    .entry(ann.label)
                    .or_default()
                    .entry(i)
                    .or_default()
                    .reference
                    .push((ann, area));
            }
            if options.micro {
                global_images
                    .entry(i)
                    .or_default()
                    .reference
                    .push((ann, area));
            }
        }
        for pred in prediction {
            if !pred.score.is_finite() {
                return Err(MetricError::new("prediction scores must be finite"));
            }
            let area = pred.region.area()?;
            labels.insert(pred.label);
            if !options.micro || options.class_metrics {
                category_images
                    .entry(pred.label)
                    .or_default()
                    .entry(i)
                    .or_default()
                    .prediction
                    .push((pred, area));
            }
            if options.micro {
                global_images
                    .entry(i)
                    .or_default()
                    .prediction
                    .push((pred, area));
            }
        }
    }
    let categories = category_images
        .into_values()
        .map(|image| image.into_values().collect())
        .collect::<Vec<_>>();
    let all = if options.micro {
        summary(&[global_images.into_values().collect()], options)?
    } else {
        summary(&categories, options)?
    };
    let (mut class_precision, mut class_recall) = (vec![-1.0], vec![-1.0]);
    if options.class_metrics {
        class_precision.clear();
        class_recall.clear();
        for category in &categories {
            let results = summary(std::slice::from_ref(category), options)?;
            class_precision.push(results[0]);
            class_recall.push(results[8]);
        }
    }
    Ok(Report {
        summary: all,
        labels: labels.into_iter().collect(),
        class_precision,
        class_recall,
    })
}
