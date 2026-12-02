//! Volumetric SSIM and MS-SSIM over dense NCDHW arrays.

use crate::vision::{DataRange, MsSsimNormalize, SsimAuxiliary};
use crate::{MetricError, Result};

type Moments = [f64; 5];

#[derive(Clone, Copy)]
pub struct Volume<'a> {
    values: &'a [f64],
    shape: [usize; 5],
}

impl<'a> Volume<'a> {
    pub fn new(values: &'a [f64], shape: &[usize]) -> Result<Self> {
        let shape: [usize; 5] = shape
            .try_into()
            .map_err(|_| MetricError::new("volumetric SSIM requires NCDHW arrays"))?;
        if shape.contains(&0)
            || shape
                .iter()
                .try_fold(1usize, |n, &axis| n.checked_mul(axis))
                != Some(values.len())
            || values.iter().any(|value| !value.is_finite())
        {
            return Err(MetricError::new(
                "volume dimensions must match nonempty finite data",
            ));
        }
        Ok(Self { values, shape })
    }

    fn spatial(self) -> [usize; 3] {
        [self.shape[2], self.shape[3], self.shape[4]]
    }

    fn match_shape(self, other: Self) -> Result<()> {
        if self.shape != other.shape {
            return Err(MetricError::new(
                "reference and estimated volumes must have the same NCDHW shape",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct Options {
    pub gaussian_kernel: bool,
    pub sigma: [f64; 3],
    pub kernel_size: [usize; 3],
    pub data_range: Option<DataRange>,
    pub k1: f64,
    pub k2: f64,
}

pub enum Detail {
    None,
    Contrast(Vec<f64>),
    Map { shape: [usize; 5], values: Vec<f64> },
}

struct Window {
    weights: [Vec<f64>; 3],
    padding: [usize; 3],
}

impl Window {
    fn new(options: Options, spatial: [usize; 3]) -> Result<Self> {
        if options
            .kernel_size
            .iter()
            .any(|size| size.is_multiple_of(2))
            || options.sigma.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || !options.k1.is_finite()
            || !options.k2.is_finite()
        {
            return Err(MetricError::new(
                "SSIM requires odd positive kernel sizes, positive sigma, and finite constants",
            ));
        }
        let mut sizes = options.kernel_size;
        if options.gaussian_kernel {
            for (size, sigma) in sizes.iter_mut().zip(options.sigma) {
                let radius = (3.5 * sigma + 0.5) as usize;
                *size = radius
                    .checked_mul(2)
                    .and_then(|r| r.checked_add(1))
                    .ok_or_else(|| MetricError::new("SSIM Gaussian window is too large"))?;
            }
        }
        // TorchMetrics takes last-axis reflection from kernel_size even for a Gaussian window.
        let padding = [sizes[0] / 2, sizes[1] / 2, options.kernel_size[2] / 2];
        for axis in 0..3 {
            convolved_size(spatial[axis], padding[axis], sizes[axis])?;
        }
        let weights = std::array::from_fn(|axis| {
            let size = sizes[axis];
            if !options.gaussian_kernel {
                return vec![1.0 / size as f64; size];
            }
            let radius = (size / 2) as f64;
            let mut weights = (0..size)
                .map(|i| (-0.5 * ((i as f64 - radius) / options.sigma[axis]).powi(2)).exp())
                .collect::<Vec<_>>();
            let sum = weights.iter().sum::<f64>();
            weights.iter_mut().for_each(|weight| *weight /= sum);
            weights
        });
        Ok(Self { weights, padding })
    }
}

fn convolved_size(length: usize, padding: usize, window: usize) -> Result<usize> {
    if padding >= length {
        return Err(MetricError::new(
            "SSIM reflection padding must be smaller than the input axis",
        ));
    }
    length
        .checked_add(padding)
        .and_then(|n| n.checked_add(padding))
        .and_then(|n| n.checked_sub(window))
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| MetricError::new("SSIM convolution window does not fit the padded volume"))
}

fn checked_count(dimensions: &[usize]) -> Result<usize> {
    dimensions
        .iter()
        .try_fold(1usize, |length, &axis| length.checked_mul(axis))
        .ok_or_else(|| MetricError::new("SSIM volume dimensions are too large"))
}

fn radius_target(index: usize, radius: usize, length: usize) -> usize {
    if index < radius {
        return radius - index;
    }
    let position = index - radius;
    if position >= length {
        (length - 1) - (position - (length - 1))
    } else {
        position
    }
}

fn filter_axis(
    input: &[Moments],
    shape: &mut [usize; 3],
    axis: usize,
    window: &Window,
) -> Result<Vec<Moments>> {
    let weights = &window.weights[axis];
    let padding = window.padding[axis];
    let length = shape[axis];
    let output = convolved_size(length, padding, weights.len())?;
    let stride = shape[axis + 1..].iter().product::<usize>();
    let blocks = input.len() / (length * stride);
    shape[axis] = output;
    let count = checked_count(shape)?;
    let mut next = Vec::new();
    next.try_reserve_exact(count)
        .map_err(|_| MetricError::new("SSIM volume is too large to filter"))?;
    next.resize(count, [0.0; 5]);
    let block_width = output * stride;
    for block in 0..blocks {
        let source = &input[block * length * stride..(block + 1) * length * stride];
        let destination = &mut next[block * block_width..(block + 1) * block_width];
        for (point, values) in destination.chunks_exact_mut(stride).enumerate() {
            for (tap, &weight) in weights.iter().enumerate() {
                let sample = radius_target(point + tap, padding, length) * stride;
                for (filtered, original) in values.iter_mut().zip(&source[sample..sample + stride])
                {
                    for (filtered, original) in filtered.iter_mut().zip(original) {
                        *filtered += weight * original;
                    }
                }
            }
        }
    }
    Ok(next)
}

pub fn structural_similarity(
    truth: Volume<'_>,
    prediction: Volume<'_>,
    options: Options,
    auxiliary: SsimAuxiliary,
) -> Result<(Vec<f64>, Detail)> {
    truth.match_shape(prediction)?;
    let window = Window::new(options, truth.spatial())?;
    scale(truth, prediction, options, auxiliary, &window)
}

fn scale(
    truth: Volume<'_>,
    prediction: Volume<'_>,
    options: Options,
    auxiliary: SsimAuxiliary,
    window: &Window,
) -> Result<(Vec<f64>, Detail)> {
    let range = |values: &[f64]| {
        let (low, high) = values
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        high - low
    };
    let range = match options.data_range {
        None => range(truth.values).max(range(prediction.values)),
        Some(DataRange::Fixed(value)) if value.is_finite() => value,
        Some(DataRange::Clamp([low, high])) if low.is_finite() && high.is_finite() => high - low,
        _ => return Err(MetricError::new("SSIM data range must be finite")),
    };
    let restrict = |value: f64| match options.data_range {
        Some(DataRange::Clamp([low, high])) => value.max(low).min(high),
        _ => value,
    };
    let c1 = (options.k1 * range).powi(2);
    let c2 = (options.k2 * range).powi(2);
    let [n, c, _, _, _] = truth.shape;
    let spatial = truth.spatial();
    let mut output = spatial;
    for (axis, length) in output.iter_mut().enumerate() {
        *length = convolved_size(*length, window.padding[axis], window.weights[axis].len())?;
    }
    let [d, h, w] = output;
    let plane = checked_count(&spatial)?;
    let score_count = checked_count(&[c, d, h, w])?;
    let interior = std::array::from_fn::<_, 3, _>(|axis| {
        let pad = window.padding[axis];
        if pad == 0 {
            0
        } else {
            output[axis].saturating_sub(2 * pad)
        }
    });
    let contrast_count = checked_count(&[c, interior[0], interior[1], interior[2]])?;
    let contrast = matches!(auxiliary, SsimAuxiliary::Contrast);
    let mut scores = vec![0.0; n];
    let mut contrasts = if contrast { vec![0.0; n] } else { Vec::new() };
    let mut map = if matches!(auxiliary, SsimAuxiliary::Map) {
        let mut map = Vec::new();
        map.try_reserve_exact(checked_count(&[n, score_count])?)
            .map_err(|_| MetricError::new("SSIM map is too large"))?;
        Some(map)
    } else {
        None
    };
    for (channel, (truth, pred)) in truth
        .values
        .chunks_exact(plane)
        .zip(prediction.values.chunks_exact(plane))
        .enumerate()
    {
        let batch = channel / c;
        let mut moments = Vec::new();
        moments
            .try_reserve_exact(plane)
            .map_err(|_| MetricError::new("SSIM volume is too large to filter"))?;
        moments.extend(truth.iter().zip(pred).map(|(&a, &b)| {
            let (a, b) = (restrict(a), restrict(b));
            [a, b, a * a, b * b, a * b]
        }));
        let mut shape = spatial;
        for axis in (0..3).rev() {
            moments = filter_axis(&moments, &mut shape, axis, window)?;
        }
        for (index, [a, b, aa, bb, ab]) in moments.into_iter().enumerate() {
            let means = a * b;
            let (va, vb) = (
                (aa - a * a).clamp(0.0, f64::INFINITY),
                (bb - b * b).clamp(0.0, f64::INFINITY),
            );
            let upper = 2.0 * (ab - means) + c2;
            let lower = va + vb + c2;
            let similarity = ((2.0 * means + c1) * upper) / ((a * a + b * b + c1) * lower);
            scores[batch] += similarity;
            if let Some(map) = &mut map {
                map.push(similarity);
            }
            if contrast && contrast_count != 0 {
                let point = [index / (h * w), index / w % h, index % w];
                if (0..3).all(|axis| {
                    point[axis] >= window.padding[axis]
                        && point[axis] < output[axis] - window.padding[axis]
                }) {
                    contrasts[batch] += upper / lower;
                }
            }
        }
    }
    scores
        .iter_mut()
        .for_each(|value| *value /= score_count as f64);
    let detail = if let Some(values) = map {
        Detail::Map {
            shape: [n, c, d, h, w],
            values,
        }
    } else if contrast {
        contrasts
            .iter_mut()
            .for_each(|value| *value /= contrast_count as f64);
        Detail::Contrast(contrasts)
    } else {
        Detail::None
    };
    Ok((scores, detail))
}

pub fn multiscale_structural_similarity(
    truth: Volume<'_>,
    prediction: Volume<'_>,
    options: Options,
    betas: &[f64],
    normalize: MsSsimNormalize,
) -> Result<Vec<f64>> {
    truth.match_shape(prediction)?;
    if betas.is_empty() || betas.iter().any(|beta| !beta.is_finite()) {
        return Err(MetricError::new(
            "MS-SSIM requires at least one finite beta",
        ));
    }
    let levels = u32::try_from(betas.len())
        .ok()
        .and_then(|levels| 1_usize.checked_shl(levels));
    let [_, _, d, h, w] = truth.shape;
    if levels.is_none_or(|minimum| d.min(h).min(w) < minimum) {
        return Err(MetricError::new(
            "volume dimensions are too small for the MS-SSIM levels",
        ));
    }
    let divisor = (betas.len() - 1).max(1).pow(2);
    if h / divisor < options.kernel_size[0] || w / divisor < options.kernel_size[1] {
        return Err(MetricError::new(
            "volume dimensions are too small for the MS-SSIM kernel",
        ));
    }
    let window = Window::new(options, truth.spatial())?;
    let (mut actual, mut estimated) = (truth.values.to_vec(), prediction.values.to_vec());
    let mut shape = truth.shape;
    let mut result = vec![1.0; shape[0]];
    for (level, &beta) in betas.iter().enumerate() {
        let last = level + 1 == betas.len();
        let truth = Volume {
            values: &actual,
            shape,
        };
        let prediction = Volume {
            values: &estimated,
            shape,
        };
        let auxiliary = if last {
            SsimAuxiliary::None
        } else {
            SsimAuxiliary::Contrast
        };
        let (scores, detail) = scale(truth, prediction, options, auxiliary, &window)?;
        let scores = if let Detail::Contrast(values) = detail {
            values
        } else {
            scores
        };
        for (result, score) in result.iter_mut().zip(scores) {
            let normalized = match normalize {
                MsSsimNormalize::Simple => (score + 1.0) / 2.0,
                MsSsimNormalize::Relu if score < 0.0 => 0.0,
                _ => score,
            };
            *result *= normalized.powf(beta);
        }
        if !last {
            actual = average_pool(truth);
            estimated = average_pool(prediction);
            for axis in &mut shape[2..] {
                *axis /= 2;
            }
        }
    }
    Ok(result)
}

fn average_pool(volume: Volume<'_>) -> Vec<f64> {
    let [d, h, w] = volume.spatial();
    let height_width = h * w;
    let mut pooled =
        Vec::with_capacity(volume.shape[0] * volume.shape[1] * (d / 2) * (h / 2) * (w / 2));
    for channel in volume.values.chunks_exact(d * height_width) {
        for depth in (0..d - 1).step_by(2) {
            for row in (0..h - 1).step_by(2) {
                for column in (0..w - 1).step_by(2) {
                    let start = depth * height_width + row * w + column;
                    let offsets = [
                        0,
                        1,
                        w,
                        w + 1,
                        height_width,
                        height_width + 1,
                        height_width + w,
                        height_width + w + 1,
                    ];
                    pooled.push(
                        offsets
                            .into_iter()
                            .map(|offset| channel[start + offset])
                            .sum::<f64>()
                            / 8.0,
                    );
                }
            }
        }
    }
    pooled
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(shape: [usize; 5]) -> (Vec<f64>, Vec<f64>) {
        (0..shape.iter().product())
            .map(|i| {
                let actual = (((37 * i + 11) % 1009) as f64 - 504.0) / 504.0;
                let noise = (((83 * i + 19) % 127) as f64 - 63.0) / 63.0;
                (actual, 0.8 * actual + 0.33 * noise)
            })
            .unzip()
    }

    fn options() -> Options {
        Options {
            gaussian_kernel: true,
            sigma: [0.65, 0.55, 0.8],
            kernel_size: [3, 5, 3],
            data_range: Some(DataRange::Clamp([-0.3, 0.8])),
            k1: 0.01,
            k2: 0.03,
        }
    }

    fn close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (&value, &expected) in actual.iter().zip(expected) {
            assert!(
                (value - expected).abs() < 1e-10,
                "{value} differs from {expected}"
            );
        }
    }

    #[test]
    fn ssim_map_and_contrast_match_torchmetrics() {
        let shape = [2, 2, 9, 10, 11];
        let (truth, pred) = data(shape);
        let truth = Volume::new(&truth, &shape).unwrap();
        let pred = Volume::new(&pred, &shape).unwrap();
        let (scores, detail) =
            structural_similarity(truth, pred, options(), SsimAuxiliary::Map).unwrap();
        close(&scores, &[0.7198884975479861, 0.7265308728029063]);
        let Detail::Map { shape, values } = detail else {
            panic!("expected volume map");
        };
        assert_eq!(shape, [2, 2, 9, 10, 7]);
        close(
            &[values[0], values[19], values[630], values[values.len() - 1]],
            &[
                0.8280816095189769,
                0.9252436200653681,
                -0.050808442057122205,
                0.8284291829008332,
            ],
        );
        let contrast = |options| {
            let (scores, detail) =
                structural_similarity(truth, pred, options, SsimAuxiliary::Contrast).unwrap();
            let Detail::Contrast(values) = detail else {
                panic!("expected contrast scores");
            };
            (scores, values)
        };
        close(
            &contrast(options()).1,
            &[0.889566847576883, 0.8923498277875547],
        );
        let (scores, uniform) = contrast(Options {
            gaussian_kernel: false,
            kernel_size: [3, 5, 7],
            data_range: Some(DataRange::Fixed(2.0)),
            ..options()
        });
        close(&scores, &[0.8595138107131282, 0.8589985514539092]);
        close(&uniform, &[0.9147522389898818, 0.9149115914715739]);
        let (_, empty) = contrast(Options {
            sigma: [0.12, 0.65, 0.65],
            kernel_size: [3; 3],
            data_range: Some(DataRange::Fixed(2.0)),
            ..options()
        });
        assert!(empty.iter().all(|value| value.is_nan()));
    }

    #[test]
    fn volumetric_multiscale_matches_torchmetrics() {
        let shape = [2, 1, 9, 12, 13];
        let (truth, pred) = data(shape);
        let negative = truth.iter().map(|v| -v).collect::<Vec<_>>();
        let truth = Volume::new(&truth, &shape).unwrap();
        let pred = Volume::new(&pred, &shape).unwrap();
        let opts = Options {
            sigma: [0.55, 0.7, 0.45],
            kernel_size: [3; 3],
            data_range: None,
            ..options()
        };
        let scores = multiscale_structural_similarity(
            truth,
            pred,
            opts,
            &[0.25, 0.75],
            MsSsimNormalize::Relu,
        )
        .unwrap();
        close(&scores, &[0.6148660607802082, 0.5947652524155823]);
        let negatively_correlated = |normalize| {
            multiscale_structural_similarity(
                truth,
                Volume::new(&negative, &shape).unwrap(),
                Options {
                    data_range: Some(DataRange::Fixed(2.0)),
                    ..opts
                },
                &[0.25, 0.75],
                normalize,
            )
            .unwrap()
        };
        close(&negatively_correlated(MsSsimNormalize::Relu), &[0.0, 0.0]);
        close(
            &negatively_correlated(MsSsimNormalize::Simple),
            &[0.20983562425560598, 0.2085002322230509],
        );
        assert!(negatively_correlated(MsSsimNormalize::None)
            .iter()
            .all(|value| value.is_nan()));
        let shape = [1, 2, 17, 18, 21];
        let (truth, pred) = data(shape);
        let scores = multiscale_structural_similarity(
            Volume::new(&truth, &shape).unwrap(),
            Volume::new(&pred, &shape).unwrap(),
            Options {
                gaussian_kernel: false,
                ..opts
            },
            &[0.2, 0.3, 0.5],
            MsSsimNormalize::Simple,
        )
        .unwrap();
        close(&scores, &[0.913712929879793]);
    }
}
