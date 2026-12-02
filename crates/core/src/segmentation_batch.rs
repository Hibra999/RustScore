//! Segmentation overlap on batches of index or channel-first binary masks.

use crate::{MetricError, Result};

#[derive(Clone, Copy)]
pub enum Mask<'a> {
    Index(&'a [i64]),
    Channels(&'a [i64]),
}

pub struct Overlap {
    rows: Vec<Vec<Counts>>,
}

#[derive(Clone, Copy, Default)]
struct Counts {
    actual: f64,
    predicted: f64,
    intersection: f64,
}

impl Counts {
    fn merge(&mut self, other: Self) {
        self.actual += other.actual;
        self.predicted += other.predicted;
        self.intersection += other.intersection;
    }

    fn dice(self) -> f64 {
        2.0 * self.intersection / (self.actual + self.predicted)
    }
    fn iou(self) -> f64 {
        self.intersection / (self.actual + self.predicted - self.intersection)
    }
}

#[derive(Clone, Copy)]
pub enum Average {
    Micro,
    Macro,
    Weighted,
    None,
}

#[derive(Clone, Copy)]
pub enum DiceWeight {
    Linear,
    Simple,
    Square,
}

impl Overlap {
    /// Counts one-vs-rest intersections for every sample and participating class.
    pub fn new(
        reference: Mask<'_>,
        prediction: Mask<'_>,
        samples: usize,
        classes: usize,
        spatial: usize,
        include_background: bool,
    ) -> Result<Self> {
        let first = usize::from(!include_background);
        if classes <= first || samples == 0 || spatial == 0 {
            return Err(MetricError::new(
                "batch, spatial axes and selected class count must be nonempty",
            ));
        }
        let sites = samples.checked_mul(spatial);
        for mask in [reference, prediction] {
            let valid = match mask {
                Mask::Index(values) => {
                    sites == Some(values.len())
                        && values
                            .iter()
                            .all(|&value| usize::try_from(value).is_ok_and(|idx| idx < classes))
                }
                Mask::Channels(values) => {
                    sites.and_then(|n| n.checked_mul(classes)) == Some(values.len())
                        && values.iter().all(|value| matches!(value, 0 | 1))
                }
            };
            if !valid {
                return Err(MetricError::new(
                    "segmentation masks do not match the batch shape or class encoding",
                ));
            }
        }
        let mut rows = Vec::with_capacity(samples);
        for sample in 0..samples {
            let mut counts = Vec::new();
            counts
                .try_reserve_exact(classes - first)
                .map_err(|_| MetricError::new("too many segmentation classes"))?;
            counts.resize(classes - first, Counts::default());
            match (reference, prediction) {
                (Mask::Index(a), Mask::Index(b)) => {
                    let offset = sample * spatial;
                    for (&x, &y) in a[offset..offset + spatial]
                        .iter()
                        .zip(&b[offset..offset + spatial])
                    {
                        if let Some(idx) = (x as usize).checked_sub(first) {
                            counts[idx].actual += 1.0;
                            counts[idx].intersection += f64::from(u8::from(x == y));
                        }
                        if let Some(idx) = (y as usize).checked_sub(first) {
                            counts[idx].predicted += 1.0;
                        }
                    }
                }
                _ => {
                    for (c, count) in (first..classes).zip(&mut counts) {
                        for i in 0..spatial {
                            let actual = contains(reference, sample, c, i, classes, spatial);
                            let predicted = contains(prediction, sample, c, i, classes, spatial);
                            count.actual += f64::from(u8::from(actual));
                            count.predicted += f64::from(u8::from(predicted));
                            count.intersection += f64::from(u8::from(actual && predicted));
                        }
                    }
                }
            }
            rows.push(counts);
        }
        Ok(Self { rows })
    }

    pub fn dice(&self, average: Average, global: bool) -> Vec<Vec<f64>> {
        if global {
            let mut totals = vec![Counts::default(); self.rows[0].len()];
            for row in &self.rows {
                for (total, &count) in totals.iter_mut().zip(row) {
                    total.merge(count);
                }
            }
            return vec![dice_row(&totals, average)];
        }
        self.rows.iter().map(|row| dice_row(row, average)).collect()
    }

    pub fn mean_iou(&self, per_class: bool) -> Vec<Vec<f64>> {
        self.rows
            .iter()
            .map(|row| {
                let scores = row.iter().copied().map(Counts::iou);
                if per_class {
                    scores
                        .map(|value| if value.is_nan() { -1.0 } else { value })
                        .collect()
                } else {
                    vec![mean_defined(scores)]
                }
            })
            .collect()
    }

    pub fn generalized_dice(&self, weight: DiceWeight, per_class: bool) -> Vec<Vec<f64>> {
        let count = self.rows.len();
        let classes = self.rows[0].len();
        let compute_weight = |volume: f64| match weight {
            DiceWeight::Linear => 1.0,
            DiceWeight::Simple => volume.recip(),
            DiceWeight::Square => volume.recip().powi(2),
        };
        let mut max_weights = vec![0.0f64; classes];
        for row in &self.rows {
            for (max, c) in max_weights.iter_mut().zip(row) {
                let candidate = compute_weight(c.actual);
                if candidate.is_finite() {
                    *max = max.max(candidate);
                }
            }
        }
        self.rows
            .iter()
            .enumerate()
            .map(|(sample, row)| {
                let parts = row.iter().enumerate().map(|(class, c)| {
                    let w = compute_weight(c.actual);
                    let w = if w.is_finite() {
                        w
                    } else {
                        max_weights[(sample * classes + class) / count]
                    };
                    (2.0 * c.intersection * w, (c.actual + c.predicted) * w)
                });
                let ratio = |(a, b): (f64, f64)| if b == 0.0 { 0.0 } else { a / b };
                if per_class {
                    parts.map(ratio).collect()
                } else {
                    vec![ratio(
                        parts.fold((0.0, 0.0), |(a, b), (c, d)| (a + c, b + d)),
                    )]
                }
            })
            .collect()
    }
}

fn contains(
    mask: Mask<'_>,
    sample: usize,
    class: usize,
    index: usize,
    classes: usize,
    spatial: usize,
) -> bool {
    match mask {
        Mask::Index(data) => data[sample * spatial + index] == class as i64,
        Mask::Channels(data) => data[(sample * classes + class) * spatial + index] == 1,
    }
}

fn mean_defined(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, n) = values
        .filter(|score| !score.is_nan())
        .fold((0.0, 0usize), |(sum, n), score| (sum + score, n + 1));
    sum / n as f64
}

fn dice_row(row: &[Counts], average: Average) -> Vec<f64> {
    let scores = row.iter().copied().map(Counts::dice);
    match average {
        Average::None => scores.collect(),
        Average::Macro => vec![mean_defined(scores)],
        Average::Micro => {
            let mut total = Counts::default();
            for &count in row {
                total.merge(count);
            }
            vec![total.dice()]
        }
        Average::Weighted => {
            let mut actual = 0.0;
            let mut sum = 0.0;
            let mut defined = false;
            for (count, score) in row.iter().zip(scores) {
                if score.is_finite() {
                    defined = true;
                }
                if count.actual > 0.0 {
                    sum += count.actual * score;
                    actual += count.actual;
                }
            }
            vec![if !defined {
                f64::NAN
            } else if actual == 0.0 {
                0.0
            } else {
                sum / actual
            }]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heterogeneous_segmentation_shapes_and_weighted_dice() {
        let truth = Mask::Index(&[0, 1, 1, 0, 0, 1]);
        let prediction = Mask::Channels(&[1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1]);
        let scores = Overlap::new(truth, prediction, 2, 2, 3, true).unwrap();
        assert!((scores.dice(Average::Weighted, false)[0][0] - 7. / 9.).abs() < 1e-15);
        assert_eq!(scores.dice(Average::Micro, true), vec![vec![10. / 11.]]);
        assert_eq!(scores.mean_iou(true), vec![vec![1.0, 0.5], vec![1.0, 1.0]]);
    }
}
