//! Batched Hausdorff distances between face-connected segmentation surfaces.

use super::{directed_distances, on_surface};
use crate::segmentation_batch::Mask;
use crate::{MetricError, Result};

#[derive(Clone, Copy)]
pub enum Distance {
    Euclidean,
    Chessboard,
    Taxicab,
}

pub struct Options<'a> {
    pub include_background: bool,
    pub distance: Distance,
    pub spacing: Option<&'a [f64]>,
    pub directed: bool,
}

/// Returns one row per sample, with scores in ascending selected class order.
/// Directed distances are measured from the predicted surface to the reference.
pub fn hausdorff_distance(
    reference: Mask<'_>,
    prediction: Mask<'_>,
    samples: usize,
    classes: usize,
    shape: &[usize],
    options: Options<'_>,
) -> Result<Vec<Vec<f64>>> {
    if !(2..=3).contains(&shape.len()) || samples == 0 || classes == 0 || shape.contains(&0) {
        return Err(MetricError::new(
            "Hausdorff requires nonempty batch, class and 2D or 3D spatial axes",
        ));
    }
    let spatial = shape
        .iter()
        .try_fold(1_usize, |product, &size| product.checked_mul(size))
        .ok_or_else(|| MetricError::new("Hausdorff mask shape is too large"))?;
    validate_mask(reference, samples, classes, spatial)?;
    validate_mask(prediction, samples, classes, spatial)?;
    let spacing = options.spacing.unwrap_or(&[1.0, 1.0, 1.0][..shape.len()]);
    if spacing.len() != shape.len() || spacing.iter().any(|&step| !step.is_finite() || step <= 0.0)
    {
        return Err(MetricError::new(
            "spacing must contain one positive finite value per spatial axis",
        ));
    }
    let scale = spacing.iter().copied().fold(0.0, f64::max);
    let weights: Vec<_> = spacing.iter().map(|&step| (step / scale).powi(2)).collect();
    if matches!(options.distance, Distance::Euclidean) && weights.contains(&0.0) {
        return Err(MetricError::new(
            "spacing ratios are too small to represent",
        ));
    }
    let directed = |source: &[usize], target: &[usize]| match options.distance {
        Distance::Euclidean => {
            directed_distances(source, target, shape, &weights)
                .into_iter()
                .fold(0.0, f64::max)
                * scale
        }
        Distance::Taxicab => taxicab(source, target, shape, spacing, spatial),
        Distance::Chessboard => chessboard(source, target, shape, spacing),
    };
    let first = usize::from(!options.include_background && classes > 1);
    let mut result = Vec::with_capacity(samples);
    for sample in 0..samples {
        let mut scores = Vec::new();
        scores
            .try_reserve_exact(classes - first)
            .map_err(|_| MetricError::new("too many segmentation classes"))?;
        for class in first..classes {
            let actual = surface(reference, sample, class, classes, shape, spatial);
            let predicted = surface(prediction, sample, class, classes, shape, spatial);
            let score = match (actual.is_empty(), predicted.is_empty()) {
                (true, true) => f64::NAN,
                (true, false) | (false, true) => f64::INFINITY,
                (false, false) if actual == predicted => 0.0,
                (false, false) if options.directed => directed(&predicted, &actual),
                (false, false) => directed(&predicted, &actual).max(directed(&actual, &predicted)),
            };
            scores.push(score);
        }
        result.push(scores);
    }
    Ok(result)
}

fn validate_mask(mask: Mask<'_>, samples: usize, classes: usize, spatial: usize) -> Result<()> {
    let sites = samples.checked_mul(spatial);
    let valid = match mask {
        Mask::Index(values) => {
            sites == Some(values.len())
                && values
                    .iter()
                    .all(|&label| usize::try_from(label).is_ok_and(|label| label < classes))
        }
        Mask::Channels(values) => {
            sites.and_then(|sites| sites.checked_mul(classes)) == Some(values.len())
                && values.iter().all(|label| matches!(label, 0 | 1))
        }
    };
    if !valid {
        return Err(MetricError::new(
            "mask values or sizes do not match the declared batch and class axes",
        ));
    }
    Ok(())
}

fn surface(
    mask: Mask<'_>,
    sample: usize,
    class: usize,
    classes: usize,
    shape: &[usize],
    spatial: usize,
) -> Vec<usize> {
    let (row, label) = match mask {
        Mask::Index(values) => (
            &values[sample * spatial..(sample + 1) * spatial],
            class as i64,
        ),
        Mask::Channels(values) => {
            let offset = (sample * classes + class) * spatial;
            (&values[offset..offset + spatial], 1)
        }
    };
    row.iter()
        .enumerate()
        .filter_map(|(index, &value)| {
            (value == label && on_surface(index, row, shape, label)).then_some(index)
        })
        .collect()
}

fn taxicab(
    source: &[usize],
    target: &[usize],
    shape: &[usize],
    spacing: &[f64],
    spatial: usize,
) -> f64 {
    let mut costs = vec![f64::INFINITY; spatial];
    for &index in target {
        costs[index] = 0.0;
    }
    let mut stride = 1;
    for (&axis, &step) in shape.iter().zip(spacing).rev() {
        for row in costs.chunks_exact_mut(axis * stride) {
            for i in stride..row.len() {
                row[i] = row[i].min(row[i - stride] + step);
            }
            for i in (0..row.len() - stride).rev() {
                row[i] = row[i].min(row[i + stride] + step);
            }
        }
        stride *= axis;
    }
    source.iter().map(|&index| costs[index]).fold(0.0, f64::max)
}

fn chessboard(source: &[usize], target: &[usize], shape: &[usize], spacing: &[f64]) -> f64 {
    let coordinates = |mut index: usize| {
        let mut point = [0; 3];
        for (position, &axis) in point.iter_mut().zip(shape).rev() {
            *position = index % axis;
            index /= axis;
        }
        point
    };
    let target_points: Vec<_> = target.iter().map(|&index| coordinates(index)).collect();
    let mut farthest: f64 = 0.0;
    for &index in source {
        if target.binary_search(&index).is_ok() {
            continue;
        }
        let point = coordinates(index);
        let mut nearest = f64::INFINITY;
        for other in &target_points {
            let distance = point
                .iter()
                .zip(other)
                .zip(spacing)
                .map(|((&left, &right), &step)| left.abs_diff(right) as f64 * step)
                .fold(0.0, f64::max);
            nearest = nearest.min(distance);
            if nearest <= farthest {
                break;
            }
        }
        farthest = farthest.max(nearest);
    }
    farthest
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: &[Vec<f64>], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (row, &target) in actual.iter().zip(expected) {
            assert_eq!(row.len(), 1);
            assert!(
                (row[0] - target).abs() < 2e-7,
                "{} differs from {target}",
                row[0]
            );
        }
    }

    #[test]
    fn square_masks_match_torchmetrics_all_norms_and_direction() {
        let mut actual = [0; 50];
        let mut estimated = [0; 50];
        for i in [6, 31] {
            actual[i] = 1;
            estimated[i] = 1;
        }
        actual[38] = 1;
        estimated[19] = 1;
        let evaluate = |distance, directed| {
            hausdorff_distance(
                Mask::Index(&actual),
                Mask::Index(&estimated),
                2,
                2,
                &[5, 5],
                Options {
                    include_background: false,
                    distance,
                    spacing: Some(&[2.0, 0.5]),
                    directed,
                },
            )
            .unwrap()
        };
        close(
            &evaluate(Distance::Euclidean, false),
            &[4.27200174331665, 2.2360680103302],
        );
        close(&evaluate(Distance::Taxicab, false), &[5.5, 3.0]);
        close(&evaluate(Distance::Chessboard, false), &[4.0, 2.0]);
        close(
            &evaluate(Distance::Euclidean, true),
            &[4.27200174331665, 0.0],
        );
    }

    #[test]
    fn evaluates_surfaces_rectangles_and_volumes_and_marks_empty_pairs() {
        let settings = |distance| Options {
            include_background: false,
            distance,
            spacing: None,
            directed: false,
        };
        let solid = [1; 25];
        let mut hollow = solid;
        for row in &mut hollow.as_chunks_mut::<5>().0[1..4] {
            row[1..4].fill(0);
        }
        let score = hausdorff_distance(
            Mask::Channels(&solid),
            Mask::Channels(&hollow),
            1,
            1,
            &[5, 5],
            settings(Distance::Euclidean),
        )
        .unwrap();
        assert_eq!(score, [vec![0.0]]);

        let mut left = [0; 15];
        let mut right = [0; 15];
        left[4] = 1;
        right[11] = 1;
        let score = hausdorff_distance(
            Mask::Channels(&left),
            Mask::Channels(&right),
            1,
            1,
            &[5, 3],
            settings(Distance::Euclidean),
        )
        .unwrap();
        assert_eq!(score, [vec![5_f64.sqrt()]]);

        let mut left = [0; 72];
        let mut right = [0; 72];
        left[0] = 1;
        right[18] = 1;
        right[48] = 1;
        for (distance, expected) in [
            (Distance::Euclidean, 21_f64.sqrt()),
            (Distance::Taxicab, 7.0),
            (Distance::Chessboard, 4.0),
        ] {
            let mut options = settings(distance);
            options.spacing = Some(&[1.0, 2.0, 2.0]);
            let score = hausdorff_distance(
                Mask::Channels(&left),
                Mask::Channels(&right),
                3,
                1,
                &[2, 3, 4],
                options,
            )
            .unwrap();
            assert!((score[0][0] - expected).abs() < 1e-12);
            assert!(score[1][0].is_nan());
            assert_eq!(score[2][0], f64::INFINITY);
        }
    }
}
