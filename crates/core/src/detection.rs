//! Overlap and localization scores for axis-aligned object detection boxes.

use crate::{MetricError, Result};

#[derive(Clone, Copy, Debug)]
pub struct BoundingBox([f64; 4]);

impl BoundingBox {
    /// Continuous `x_min, y_min, x_max, y_max` coordinates with positive area.
    pub fn new(coordinates: [f64; 4]) -> Result<Self> {
        let [left, top, right, bottom] = coordinates;
        if coordinates.iter().any(|value| !value.is_finite()) || left >= right || top >= bottom {
            return Err(MetricError::new(
                "each box needs finite xyxy coordinates with positive area",
            ));
        }
        Ok(Self(coordinates))
    }
}

#[derive(Clone, Copy, Debug)]
pub enum BoxOverlap {
    IoU,
    Generalized,
    Distance,
    Complete,
}

/// Compares two single boxes. Scores may be negative for generalized, distance, or complete IoU.
pub fn box_overlap(actual: BoundingBox, predicted: BoundingBox, metric: BoxOverlap) -> f64 {
    let mut a = actual.0;
    let mut b = predicted.0;
    let extent =
        |a: [f64; 4], b: [f64; 4], axis: usize| a[axis + 2].max(b[axis + 2]) - a[axis].min(b[axis]);
    let half_x = extent(a, b, 0).is_infinite();
    let half_y = extent(a, b, 1).is_infinite();
    for (axis, halve) in [half_x, half_y].into_iter().enumerate() {
        if halve {
            a[axis] *= 0.5;
            a[axis + 2] *= 0.5;
            b[axis] *= 0.5;
            b[axis + 2] *= 0.5;
        }
    }
    let [width, height] = [extent(a, b, 0), extent(a, b, 1)];
    let dx = |start: f64, end: f64| (end - start) / width;
    let dy = |start: f64, end: f64| (end - start) / height;
    let aw = dx(a[0], a[2]);
    let ah = dy(a[1], a[3]);
    let bw = dx(b[0], b[2]);
    let bh = dy(b[1], b[3]);
    let ix = dx(a[0].max(b[0]), a[2].min(b[2])).max(0.0);
    let iy = dy(a[1].max(b[1]), a[3].min(b[3])).max(0.0);
    let intersection = ix * iy;
    let union = (aw * ah + bw * bh - intersection).clamp(0.0, 1.0);
    let iou = if union == 0.0 {
        0.0
    } else {
        (intersection / union).min(1.0)
    };
    match metric {
        BoxOverlap::IoU => iou,
        BoxOverlap::Generalized => iou - (1.0 - union),
        BoxOverlap::Distance | BoxOverlap::Complete => {
            let offset_x = (dx(a[0], b[0]) + dx(a[2], b[2])) / 2.0;
            let offset_y = (dy(a[1], b[1]) + dy(a[3], b[3])) / 2.0;
            let norm_width = if half_y && !half_x {
                width * 0.5
            } else {
                width
            };
            let norm_height = if half_x && !half_y {
                height * 0.5
            } else {
                height
            };
            let scale = norm_width.max(norm_height);
            let w = norm_width / scale;
            let h = norm_height / scale;
            let distance =
                ((offset_x * w).powi(2) + (offset_y * h).powi(2)) / (w.powi(2) + h.powi(2));
            if matches!(metric, BoxOverlap::Distance) || iou == 1.0 {
                return iou - distance;
            }
            let angle = (aw * w).atan2(ah * h) - (bw * w).atan2(bh * h);
            let aspect = (angle * std::f64::consts::FRAC_2_PI).powi(2);
            iou - distance - aspect.powi(2) / (1.0 - iou + aspect)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_metrics_and_large_coordinates() {
        let a = BoundingBox::new([0.0, 0.0, 2.0, 2.0]).unwrap();
        let b = BoundingBox::new([1.0, 1.0, 3.0, 3.0]).unwrap();
        for (metric, expected) in [
            (BoxOverlap::IoU, 1.0 / 7.0),
            (BoxOverlap::Generalized, 1.0 / 7.0 - 2.0 / 9.0),
            (BoxOverlap::Distance, 1.0 / 7.0 - 1.0 / 9.0),
            (BoxOverlap::Complete, 1.0 / 7.0 - 1.0 / 9.0),
        ] {
            assert!((box_overlap(a, b, metric) - expected).abs() < 1e-12);
            assert_eq!(box_overlap(a, a, metric), 1.0);
        }
        let max = f64::MAX;
        let large = BoundingBox::new([-max, -max, max, max]).unwrap();
        let quarter = BoundingBox::new([0.0, 0.0, max, max]).unwrap();
        assert_eq!(box_overlap(large, quarter, BoxOverlap::IoU), 0.25);
        assert!(BoundingBox::new([0.0, 1.0, 2.0, 1.0]).is_err());
    }
}
