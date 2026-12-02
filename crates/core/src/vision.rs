//! Deterministic metrics for planar image batches.

use crate::{MetricError, Result};

/// Image data stored as contiguous NCHW, CHW, or HW.
#[derive(Clone, Copy, Debug)]
pub struct Image<'a> {
    data: &'a [f64],
    n: usize,
    c: usize,
    h: usize,
    w: usize,
}

impl<'a> Image<'a> {
    pub fn new(data: &'a [f64], shape: &[usize]) -> Result<Self> {
        let (n, c, h, w) = match shape {
            [h, w] => (1, 1, *h, *w),
            [c, h, w] => (1, *c, *h, *w),
            [n, c, h, w] => (*n, *c, *h, *w),
            _ => return Err(MetricError::new("image shape must be HW, CHW, or NCHW")),
        };
        let size = [n, c, h, w]
            .into_iter()
            .try_fold(1_usize, usize::checked_mul);
        if data.is_empty() || size != Some(data.len()) || data.iter().any(|x| !x.is_finite()) {
            return Err(MetricError::new(
                "image dimensions must be nonzero and match finite pixels",
            ));
        }
        Ok(Self { data, n, c, h, w })
    }

    pub fn dimensions(self) -> [usize; 4] {
        [self.n, self.c, self.h, self.w]
    }

    pub fn plane(self, sample: usize, band: usize) -> &'a [f64] {
        let size = self.h * self.w;
        let offset = (sample * self.c + band) * size;
        &self.data[offset..offset + size]
    }

    fn match_shape(self, other: Self) -> Result<()> {
        if self.dimensions() != other.dimensions() {
            return Err(MetricError::new(
                "reference and predicted images must have the same dimensions",
            ));
        }
        Ok(())
    }
}

/// Inclusive intensity bounds or an explicit difference between bounds.
#[derive(Clone, Copy, Debug)]
pub enum DataRange {
    Fixed(f64),
    Clamp([f64; 2]),
}

/// A dense NCHW score map.
#[derive(Debug)]
pub struct ImageMap {
    pub values: Vec<f64>,
    pub shape: [usize; 4],
}

/// ERGAS for each image, scaling band RMSE by the corresponding reference mean.
pub fn error_relative_global_dimensionless_synthesis(
    truth: Image<'_>,
    prediction: Image<'_>,
    ratio: f64,
) -> Result<Vec<f64>> {
    truth.match_shape(prediction)?;
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err(MetricError::new("ratio must be positive and finite"));
    }
    let pixels = (truth.h * truth.w) as f64;
    let mut scores = Vec::with_capacity(truth.n);
    for sample in 0..truth.n {
        let mut norm = 0.0_f64;
        for band in 0..truth.c {
            let reference = truth.plane(sample, band);
            let predicted = prediction.plane(sample, band);
            let scale = pixels.sqrt();
            let error = reference
                .iter()
                .zip(predicted)
                .fold(0.0_f64, |acc, (a, b)| acc.hypot((a - b) / scale));
            let mean = reference.iter().map(|value| value / pixels).sum::<f64>();
            norm = norm.hypot(error / mean);
        }
        scores.push(100.0 / ratio * (norm / (truth.c as f64).sqrt()));
    }
    Ok(scores)
}

/// Spectral vector angles in radians, returned in NHW order.
pub fn spectral_angle_mapper(truth: Image<'_>, prediction: Image<'_>) -> Result<Vec<f64>> {
    truth.match_shape(prediction)?;
    if truth.c < 2 {
        return Err(MetricError::new(
            "spectral angle mapper requires at least two bands",
        ));
    }
    let mut scores = Vec::with_capacity(truth.n * truth.h * truth.w);
    for sample in 0..truth.n {
        for pixel in 0..truth.h * truth.w {
            let mut truth_scale = 0.0_f64;
            let mut prediction_scale = 0.0_f64;
            for band in 0..truth.c {
                truth_scale = truth_scale.max(truth.plane(sample, band)[pixel].abs());
                prediction_scale =
                    prediction_scale.max(prediction.plane(sample, band)[pixel].abs());
            }
            if truth_scale == 0.0 || prediction_scale == 0.0 {
                scores.push(f64::NAN);
                continue;
            }
            let mut product = 0.0;
            let mut a2 = 0.0;
            let mut b2 = 0.0;
            for band in 0..truth.c {
                let a = truth.plane(sample, band)[pixel] / truth_scale;
                let b = prediction.plane(sample, band)[pixel] / prediction_scale;
                product += a * b;
                a2 += a * a;
                b2 += b * b;
            }
            scores.push((product / (a2.sqrt() * b2.sqrt())).clamp(-1.0, 1.0).acos());
        }
    }
    Ok(scores)
}

/// Sum of absolute horizontal and vertical differences for each image.
pub fn total_variation(image: Image<'_>) -> Vec<f64> {
    let mut scores = vec![0.0; image.n];
    for (sample, score) in scores.iter_mut().enumerate() {
        for band in 0..image.c {
            let values = image.plane(sample, band);
            for (y, row) in values.chunks_exact(image.w).enumerate() {
                *score += row
                    .windows(2)
                    .map(|pair| (pair[1] - pair[0]).abs())
                    .sum::<f64>();
                if y > 0 {
                    let above = &values[(y - 1) * image.w..y * image.w];
                    *score += row
                        .iter()
                        .zip(above)
                        .map(|(a, b)| (a - b).abs())
                        .sum::<f64>();
                }
            }
        }
    }
    scores
}

/// Forward vertical and horizontal differences, with zeros at the final edges.
pub fn image_gradients(image: Image<'_>) -> (Vec<f64>, Vec<f64>) {
    let mut dy = vec![0.0; image.data.len()];
    let mut dx = vec![0.0; image.data.len()];
    let plane = image.h * image.w;
    for ((values, vertical), horizontal) in image
        .data
        .chunks_exact(plane)
        .zip(dy.chunks_exact_mut(plane))
        .zip(dx.chunks_exact_mut(plane))
    {
        for (index, &value) in values.iter().enumerate() {
            if index + image.w < plane {
                vertical[index] = values[index + image.w] - value;
            }
            if index % image.w + 1 < image.w {
                horizontal[index] = values[index + 1] - value;
            }
        }
    }
    (dy, dx)
}

/// PSNR-B on grayscale image batches, including the blocking effect factor.
pub fn peak_signal_noise_ratio_with_blocked_effect(
    truth: Image<'_>,
    prediction: Image<'_>,
    data_range: DataRange,
    block_size: usize,
) -> Result<f64> {
    truth.match_shape(prediction)?;
    if truth.c != 1 {
        return Err(MetricError::new("PSNR-B requires grayscale images"));
    }
    if block_size < 2 || block_size >= truth.h.min(truth.w) {
        return Err(MetricError::new(
            "block size must be at least two and smaller than both image dimensions",
        ));
    }
    let range = match data_range {
        DataRange::Fixed(range) => range,
        DataRange::Clamp([minimum, maximum]) => maximum - minimum,
    };
    if !range.is_finite() || range <= 0.0 {
        return Err(MetricError::new("data range must be positive and finite"));
    }
    let clip = |value: f64| match data_range {
        DataRange::Fixed(_) => value,
        DataRange::Clamp([minimum, maximum]) => value.clamp(minimum, maximum),
    };
    let mse = truth
        .data
        .iter()
        .zip(prediction.data)
        .map(|(&a, &b)| ((clip(a) - clip(b)) / range).powi(2) / truth.data.len() as f64)
        .sum::<f64>();
    let mut differences = [0.0; 2];
    for sample in 0..truth.n {
        let plane = prediction.plane(sample, 0);
        for y in 0..truth.h {
            for x in 0..truth.w {
                let index = y * truth.w + x;
                let value = clip(plane[index]);
                if x + 1 < truth.w {
                    let boundary = usize::from((x + 1) % block_size == 0);
                    differences[boundary] += ((value - clip(plane[index + 1])) / range).powi(2);
                }
                if y + 1 < truth.h {
                    let boundary = usize::from((y + 1) % block_size == 0);
                    differences[boundary] +=
                        ((value - clip(plane[index + truth.w])) / range).powi(2);
                }
            }
        }
    }
    let height = truth.h as f64;
    let width = truth.w as f64;
    // TorchMetrics counts test boundaries using the nominal block grid, including fractional blocks.
    let boundary_edges = 2.0 * height * width / block_size as f64 - 2.0;
    let edges = height * (width - 1.0) + width * (height - 1.0);
    let blocked = differences[1] / boundary_edges;
    let plain = differences[0] / (edges - boundary_edges);
    let bef = (blocked - plain).max(0.0) * ((block_size as f64).log2() / height.min(width).log2());
    Ok(-10.0 * (mse + bef).log10())
}

/// Per-image spatial and band average of the Gaussian UQI map.
pub fn universal_image_quality_index(
    truth: Image<'_>,
    prediction: Image<'_>,
    kernel_size: [usize; 2],
    sigma: [f64; 2],
) -> Result<Vec<f64>> {
    let map = universal_image_quality_map(truth, prediction, kernel_size, sigma)?;
    let per_image = map.values.len() / truth.n;
    if per_image == 0 {
        return Ok(vec![f64::NAN; truth.n]);
    }
    Ok(map.values.chunks_exact(per_image).map(mean).collect())
}

/// Gaussian UQI map after the reference implementation's border crop.
pub fn universal_image_quality_map(
    truth: Image<'_>,
    prediction: Image<'_>,
    kernel_size: [usize; 2],
    sigma: [f64; 2],
) -> Result<ImageMap> {
    truth.match_shape(prediction)?;
    if kernel_size.iter().any(|&size| size == 0 || size % 2 == 0)
        || sigma
            .iter()
            .any(|&value| !value.is_finite() || value <= 0.0)
    {
        return Err(MetricError::new(
            "Gaussian kernel sizes must be positive and odd, and sigma must be positive and finite",
        ));
    }
    let [ph, pw] = kernel_size.map(|size| size / 2);
    // UQI pads width with the first kernel radius and height with the second.
    if ph >= truth.w || pw >= truth.h {
        return Err(MetricError::new(
            "reflection padding must be smaller than the image dimensions",
        ));
    }
    let padded_h = truth.h + 2 * pw;
    let padded_w = truth.w + 2 * ph;
    if padded_h < kernel_size[0] || padded_w < kernel_size[1] {
        return Err(MetricError::new(
            "Gaussian kernel exceeds the padded image size",
        ));
    }
    let h = if ph == 0 {
        0
    } else {
        (padded_h - 2 * ph).saturating_sub(2 * ph)
    };
    let w = if pw == 0 {
        0
    } else {
        (padded_w - 2 * pw).saturating_sub(2 * pw)
    };
    let (vertical, horizontal) = (
        gaussian(kernel_size[0], sigma[0]),
        gaussian(kernel_size[1], sigma[1]),
    );
    let mut values = Vec::new();
    for sample in 0..truth.n {
        for band in 0..truth.c {
            let truth_plane = truth.plane(sample, band);
            let predicted_plane = prediction.plane(sample, band);
            for y in ph..ph + h {
                for x in pw..pw + w {
                    let mut moments = [0.0; 5];
                    for (dy, &wy) in vertical.iter().enumerate() {
                        let yi = mirror((y + dy) as isize - pw as isize, truth.h, false);
                        for (dx, &wx) in horizontal.iter().enumerate() {
                            let xi = mirror((x + dx) as isize - ph as isize, truth.w, false);
                            let index = yi * truth.w + xi;
                            let a = truth_plane[index];
                            let b = predicted_plane[index];
                            accumulate_moments(&mut moments, a, b, wx * wy);
                        }
                    }
                    let [a, b, aa, bb, ab] = moments;
                    let variance = (aa - a * a).max(0.0) + (bb - b * b).max(0.0);
                    values.push(
                        4.0 * a * b * (ab - a * b) / ((a * a + b * b) * variance + f64::EPSILON),
                    );
                }
            }
        }
    }
    Ok(ImageMap {
        values,
        shape: [truth.n, truth.c, h, w],
    })
}

fn accumulate_moments(moments: &mut [f64; 5], a: f64, b: f64, weight: f64) {
    for (moment, value) in moments.iter_mut().zip([a, b, a * a, b * b, a * b]) {
        *moment += value * weight;
    }
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn gaussian(size: usize, sigma: f64) -> Vec<f64> {
    let radius = (size / 2) as f64;
    let mut values: Vec<_> = (0..size)
        .map(|i| (-0.5 * ((i as f64 - radius) / sigma).powi(2)).exp())
        .collect();
    let total = values.iter().sum::<f64>();
    for value in &mut values {
        *value /= total;
    }
    values
}

fn mirror(index: isize, size: usize, include_edge: bool) -> usize {
    if size == 1 {
        return 0;
    }
    let edge = usize::from(!include_edge);
    let period = 2 * (size - edge);
    let position = index.rem_euclid(period as isize) as usize;
    if position < size {
        position
    } else {
        period - position - (1 - edge)
    }
}

/// Pearson correlation of high-pass-filtered local windows, averaged per image.
pub fn spatial_correlation_coefficient(
    truth: Image<'_>,
    prediction: Image<'_>,
    window_size: usize,
    hp_filter: Option<&[Vec<f64>]>,
) -> Result<Vec<f64>> {
    truth.match_shape(prediction)?;
    if window_size == 0 || window_size > truth.h.min(truth.w) {
        return Err(MetricError::new(
            "window_size must fit both image dimensions",
        ));
    }
    const LAPLACIAN: [f64; 9] = [-1.0, -1.0, -1.0, -1.0, 8.0, -1.0, -1.0, -1.0, -1.0];
    let custom;
    let (filter, height, width) = if let Some(rows) = hp_filter {
        let height = rows.len();
        let width = rows.first().map_or(0, Vec::len);
        if height == 0
            || width == 0
            || height / 2 > truth.h
            || width / 2 > truth.w
            || rows
                .iter()
                .any(|row| row.len() != width || row.iter().any(|x| !x.is_finite()))
        {
            return Err(MetricError::new(
                "hp_filter must be a finite rectangular kernel fitting the image",
            ));
        }
        custom = rows.iter().flatten().copied().collect::<Vec<_>>();
        (custom.as_slice(), height, width)
    } else {
        (LAPLACIAN.as_slice(), 3, 3)
    };
    let mut output = vec![0.0; truth.n];
    let pixel_weight = 1.0 / (truth.c * truth.h * truth.w) as f64;
    for (sample, score) in output.iter_mut().enumerate() {
        for band in 0..truth.c {
            let a = high_pass(
                truth.plane(sample, band),
                truth.h,
                truth.w,
                filter,
                height,
                width,
            );
            let b = high_pass(
                prediction.plane(sample, band),
                truth.h,
                truth.w,
                filter,
                height,
                width,
            );
            let filter = |values| box_mean(values, truth.h, truth.w, window_size, false);
            let aa: Vec<_> = a.iter().map(|v| v * v).collect();
            let bb: Vec<_> = b.iter().map(|v| v * v).collect();
            let ab: Vec<_> = a.iter().zip(&b).map(|(a, b)| a * b).collect();
            let [a, b, aa, bb, ab] = [&a[..], &b, &aa, &bb, &ab].map(filter);
            for i in 0..a.len() {
                let a_var = (aa[i] - a[i] * a[i]).max(0.0);
                let b_var = (bb[i] - b[i] * b[i]).max(0.0);
                if a_var > 0.0 && b_var > 0.0 {
                    *score += pixel_weight * (ab[i] - a[i] * b[i]) / (a_var.sqrt() * b_var.sqrt());
                }
            }
        }
    }
    Ok(output)
}

fn high_pass(values: &[f64], h: usize, w: usize, filter: &[f64], fh: usize, fw: usize) -> Vec<f64> {
    let mut output = Vec::with_capacity(values.len());
    for y in 0..h {
        for x in 0..w {
            let mut value = 0.0;
            for dy in 0..fh {
                let row = mirror((y + dy) as isize - ((fh - 1) / 2) as isize, h, true);
                for dx in 0..fw {
                    let column = mirror((x + dx) as isize - ((fw - 1) / 2) as isize, w, true);
                    let coefficient = filter[(fh - 1 - dy) * fw + fw - 1 - dx];
                    value += values[row * w + column] * coefficient;
                }
            }
            output.push(2.0 * value);
        }
    }
    output
}

/// Batch-mean channel map and mean over cropped sliding windows.
#[derive(Debug)]
pub struct SlidingRmse {
    pub mean: f64,
    pub map: Vec<f64>,
    pub shape: [usize; 3],
}

/// Mean per-window RMSE and the corresponding batch-mean CHW map.
pub fn root_mean_squared_error_using_sliding_window(
    truth: Image<'_>,
    prediction: Image<'_>,
    window_size: usize,
) -> Result<SlidingRmse> {
    let (map, crop) = sliding_rmse_map(truth, prediction, window_size)?;
    Ok(SlidingRmse {
        mean: cropped_mean(&map, truth.h, truth.w, crop),
        map,
        shape: [truth.c, truth.h, truth.w],
    })
}

/// Relative average spectral error computed from batch-mean local RMSE.
pub fn relative_average_spectral_error(
    truth: Image<'_>,
    prediction: Image<'_>,
    window_size: usize,
) -> Result<f64> {
    let (map, crop) = sliding_rmse_map(truth, prediction, window_size)?;
    let pixels = truth.h * truth.w;
    let mut local_target = vec![0.0; pixels];
    let total = ((truth.n * truth.c) as f64) * (window_size as f64).powi(2);
    for sample in 0..truth.n {
        for band in 0..truth.c {
            let target = box_mean(
                truth.plane(sample, band),
                truth.h,
                truth.w,
                window_size,
                true,
            );
            for (sum, value) in local_target.iter_mut().zip(target) {
                *sum += value / total;
            }
        }
    }
    for (i, target) in local_target.iter_mut().enumerate() {
        let norm = map
            .chunks_exact(pixels)
            .fold(0.0_f64, |est, band| est.hypot(band[i]));
        *target = 100.0 * (norm / (truth.c as f64).sqrt()) / *target;
    }
    Ok(cropped_mean(&local_target, truth.h, truth.w, crop))
}

fn sliding_rmse_map(
    truth: Image<'_>,
    prediction: Image<'_>,
    window_size: usize,
) -> Result<(Vec<f64>, usize)> {
    truth.match_shape(prediction)?;
    // Python's round at half integers chooses the even integer.
    let crop = window_size / 2 + usize::from(window_size % 4 == 3);
    if window_size == 0 || crop >= truth.h.min(truth.w) {
        return Err(MetricError::new(
            "rounded half window size must be smaller than both image dimensions",
        ));
    }
    let pixels = truth.h * truth.w;
    let mut map = vec![0.0; truth.c * pixels];
    let mut squared_error = vec![0.0; pixels];
    for sample in 0..truth.n {
        for band in 0..truth.c {
            for ((out, &a), &b) in squared_error
                .iter_mut()
                .zip(truth.plane(sample, band))
                .zip(prediction.plane(sample, band))
            {
                *out = (a - b).powi(2);
            }
            let filtered = box_mean(&squared_error, truth.h, truth.w, window_size, true);
            for (out, error) in map[band * pixels..(band + 1) * pixels]
                .iter_mut()
                .zip(filtered)
            {
                *out += error.sqrt() / truth.n as f64;
            }
        }
    }
    Ok((map, crop))
}

fn cropped_mean(map: &[f64], h: usize, w: usize, crop: usize) -> f64 {
    if crop == 0 || 2 * crop >= h.min(w) {
        return f64::NAN;
    }
    let bands = map.len() / (h * w);
    let count = bands * (h - 2 * crop) * (w - 2 * crop);
    map.chunks_exact(h * w)
        .flat_map(|band| {
            band.chunks_exact(w)
                .skip(crop)
                .take(h - 2 * crop)
                .flat_map(|row| &row[crop..w - crop])
        })
        .map(|value| value / count as f64)
        .sum()
}

fn box_mean(values: &[f64], h: usize, w: usize, size: usize, reflect: bool) -> Vec<f64> {
    let offset = (size / 2) as isize;
    let mut temporary = vec![0.0; values.len()];
    let mut output = vec![0.0; values.len()];
    let sample = |index: isize, length: usize| {
        if reflect {
            Some(mirror(index, length, true))
        } else {
            usize::try_from(index).ok().filter(|&index| index < length)
        }
    };
    for (index, value) in temporary.iter_mut().enumerate() {
        let (y, x) = (index / w, index % w);
        *value = (0..size)
            .filter_map(|i| sample((x + i) as isize - offset, w))
            .map(|column| values[y * w + column] / size as f64)
            .sum();
    }
    for (index, value) in output.iter_mut().enumerate() {
        let (y, x) = (index / w, index % w);
        *value = (0..size)
            .filter_map(|i| sample((y + i) as isize - offset, h))
            .map(|row| temporary[row * w + x] / size as f64)
            .sum();
    }
    output
}

#[derive(Clone, Copy, Debug, Default)]
pub enum MsSsimNormalize {
    #[default]
    Relu,
    Simple,
    None,
}

#[derive(Clone, Copy, Debug)]
pub struct MsSsimOptions<'a> {
    pub gaussian_kernel: bool,
    pub sigma: [f64; 2],
    pub kernel_size: [usize; 2],
    pub data_range: Option<DataRange>,
    pub k1: f64,
    pub k2: f64,
    pub betas: &'a [f64],
    pub normalize: MsSsimNormalize,
}

impl Default for MsSsimOptions<'_> {
    fn default() -> Self {
        Self {
            gaussian_kernel: true,
            sigma: [1.5; 2],
            kernel_size: [11; 2],
            data_range: None,
            k1: 0.01,
            k2: 0.03,
            betas: &[0.0448, 0.2856, 0.3001, 0.2363, 0.1333],
            normalize: MsSsimNormalize::Relu,
        }
    }
}

/// Per-image multiscale SSIM for 2D image batches using 2×2 average pooling.
pub fn multiscale_structural_similarity_index_measure(
    truth: Image<'_>,
    prediction: Image<'_>,
    options: MsSsimOptions<'_>,
) -> Result<Vec<f64>> {
    truth.match_shape(prediction)?;
    if options.betas.is_empty() || options.betas.iter().any(|value| !value.is_finite()) {
        return Err(MetricError::new(
            "MS-SSIM requires at least one finite beta",
        ));
    }
    if options
        .kernel_size
        .iter()
        .any(|&size| size == 0 || size % 2 == 0)
        || options
            .sigma
            .iter()
            .any(|&value| !value.is_finite() || value <= 0.0)
        || !options.k1.is_finite()
        || !options.k2.is_finite()
    {
        return Err(MetricError::new(
            "MS-SSIM requires positive odd kernel sizes, positive sigma, and finite k1 and k2",
        ));
    }
    let levels = options.betas.len();
    let size = u32::try_from(levels)
        .ok()
        .and_then(|levels| 1_usize.checked_shl(levels));
    if size.is_none_or(|size| size > truth.h.min(truth.w)) {
        return Err(MetricError::new(
            "image dimensions are too small for the number of MS-SSIM scales",
        ));
    }
    let divisor = (levels - 1).max(1).pow(2);
    if truth.h / divisor < options.kernel_size[0] || truth.w / divisor < options.kernel_size[1] {
        return Err(MetricError::new(
            "image dimensions are too small for the MS-SSIM kernel and number of scales",
        ));
    }
    let radii = if options.gaussian_kernel {
        options.sigma.map(|sigma| (3.5 * sigma + 0.5) as usize)
    } else {
        options.kernel_size.map(|size| size / 2)
    };
    let last_height = truth.h >> (levels - 1);
    let last_width = truth.w >> (levels - 1);
    if radii[0] >= last_height || radii[1] >= last_width {
        return Err(MetricError::new(
            "MS-SSIM reflection padding must fit the final scale",
        ));
    }
    let windows = [0, 1].map(|axis| {
        let size = 2 * radii[axis] + 1;
        if options.gaussian_kernel {
            gaussian(size, options.sigma[axis])
        } else {
            vec![1.0 / size as f64; size]
        }
    });
    let mut actual = truth.data.to_vec();
    let mut estimated = prediction.data.to_vec();
    let (mut h, mut w) = (truth.h, truth.w);
    let mut product = vec![1.0; truth.n];
    for (level, &beta) in options.betas.iter().enumerate() {
        let a = Image {
            data: &actual,
            h,
            w,
            ..truth
        };
        let b = Image {
            data: &estimated,
            h,
            w,
            ..prediction
        };
        let last = level + 1 == levels;
        let scores = ms_ssim_scale(a, b, &windows, options.into(), !last, None)?;
        for (value, score) in product.iter_mut().zip(scores) {
            let normalized = match options.normalize {
                MsSsimNormalize::Simple => (score + 1.0) / 2.0,
                MsSsimNormalize::Relu if score < 0.0 => 0.0,
                _ => score,
            };
            *value *= normalized.powf(beta);
        }
        if !last {
            actual = average_pool(a);
            estimated = average_pool(b);
            h /= 2;
            w /= 2;
        }
    }
    Ok(product)
}

#[derive(Clone, Copy)]
pub struct SsimOptions {
    pub gaussian_kernel: bool,
    pub sigma: [f64; 2],
    pub kernel_size: [usize; 2],
    pub data_range: Option<DataRange>,
    pub k1: f64,
    pub k2: f64,
}

impl From<MsSsimOptions<'_>> for SsimOptions {
    fn from(options: MsSsimOptions<'_>) -> Self {
        Self {
            gaussian_kernel: options.gaussian_kernel,
            sigma: options.sigma,
            kernel_size: options.kernel_size,
            data_range: options.data_range,
            k1: options.k1,
            k2: options.k2,
        }
    }
}

#[derive(Clone, Copy)]
pub enum SsimAuxiliary {
    None,
    Map,
    Contrast,
}

/// Single-scale SSIM for 2D batches, with optional full map or cropped contrast.
pub fn structural_similarity_index_measure(
    truth: Image<'_>,
    prediction: Image<'_>,
    options: SsimOptions,
    auxiliary: SsimAuxiliary,
) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
    truth.match_shape(prediction)?;
    if options
        .kernel_size
        .iter()
        .any(|&size| size.is_multiple_of(2))
        || options.sigma.iter().any(|&s| !s.is_finite() || s <= 0.0)
        || !options.k1.is_finite()
        || !options.k2.is_finite()
    {
        return Err(MetricError::new(
            "SSIM requires positive odd kernel sizes, positive sigma, and finite k1 and k2",
        ));
    }
    let radii = if options.gaussian_kernel {
        options.sigma.map(|sigma| (3.5 * sigma + 0.5) as usize)
    } else {
        options.kernel_size.map(|size| size / 2)
    };
    if radii[0] >= truth.h || radii[1] >= truth.w {
        return Err(MetricError::new(
            "SSIM reflection padding must fit both image axes",
        ));
    }
    let windows = [0, 1].map(|axis| {
        let size = 2 * radii[axis] + 1;
        if options.gaussian_kernel {
            gaussian(size, options.sigma[axis])
        } else {
            vec![1.0 / size as f64; size]
        }
    });
    let mut map = matches!(auxiliary, SsimAuxiliary::Map).then(|| vec![0.0; truth.data.len()]);
    let result = ms_ssim_scale(
        truth,
        prediction,
        &windows,
        options,
        false,
        map.as_deref_mut(),
    )?;
    if matches!(auxiliary, SsimAuxiliary::Contrast) {
        map = Some(ms_ssim_scale(
            truth, prediction, &windows, options, true, None,
        )?);
    }
    Ok((result, map))
}

fn ms_ssim_scale(
    truth: Image<'_>,
    prediction: Image<'_>,
    windows: &[Vec<f64>; 2],
    options: SsimOptions,
    contrast: bool,
    mut map: Option<&mut [f64]>,
) -> Result<Vec<f64>> {
    let image_range = |values: &[f64]| {
        let (min, max) = values
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), &v| {
                (min.min(v), max.max(v))
            });
        max - min
    };
    let range = match options.data_range {
        None => image_range(truth.data).max(image_range(prediction.data)),
        Some(DataRange::Fixed(range)) => range,
        Some(DataRange::Clamp([low, high])) => high - low,
    };
    if !range.is_finite() || range < 0.0 || (range == 0.0 && options.data_range.is_some()) {
        return Err(MetricError::new(
            "data range must be positive and finite when supplied",
        ));
    }
    let clip = |value: f64| match options.data_range {
        Some(DataRange::Clamp([low, high])) => value.clamp(low, high),
        _ => value,
    };
    let [vertical, horizontal] = windows;
    let (rh, rw) = (vertical.len() / 2, horizontal.len() / 2);
    if contrast && (rh == 0 || rw == 0 || 2 * rh >= truth.h || 2 * rw >= truth.w) {
        return Ok(vec![f64::NAN; truth.n]);
    }
    let (row, column) = if contrast { (rh, rw) } else { (0, 0) };
    let factor = 1.0 / (truth.c * (truth.h - 2 * row) * (truth.w - 2 * column)) as f64;
    let c1 = (options.k1 * range).powi(2);
    let c2 = (options.k2 * range).powi(2);
    let mut output = vec![0.0; truth.n];
    for (sample, score) in output.iter_mut().enumerate() {
        for band in 0..truth.c {
            let a = truth.plane(sample, band);
            let b = prediction.plane(sample, band);
            for y in row..truth.h - row {
                for x in column..truth.w - column {
                    let mut moments = [0.0; 5];
                    for (dy, &wy) in vertical.iter().enumerate() {
                        let yi = mirror((y + dy) as isize - rh as isize, truth.h, false);
                        for (dx, &wx) in horizontal.iter().enumerate() {
                            let xi = mirror((x + dx) as isize - rw as isize, truth.w, false);
                            let index = yi * truth.w + xi;
                            accumulate_moments(
                                &mut moments,
                                clip(a[index]),
                                clip(b[index]),
                                wx * wy,
                            );
                        }
                    }
                    let [a, b, aa, bb, ab] = moments;
                    let variance = (aa - a * a).max(0.0) + (bb - b * b).max(0.0);
                    let cs = (2.0 * (ab - a * b) + c2) / (variance + c2);
                    let value = if contrast {
                        cs
                    } else {
                        (2.0 * a * b + c1) / (a * a + b * b + c1) * cs
                    };
                    if let Some(map) = map.as_deref_mut() {
                        let i = ((sample * truth.c + band) * truth.h + y) * truth.w + x;
                        map[i] = value;
                    }
                    *score += factor * value;
                }
            }
        }
    }
    Ok(output)
}

fn average_pool(image: Image<'_>) -> Vec<f64> {
    let mut pooled = Vec::with_capacity(image.n * image.c * (image.h / 2) * (image.w / 2));
    for plane in image.data.chunks_exact(image.h * image.w) {
        for y in 0..image.h / 2 {
            for x in 0..image.w / 2 {
                let top = 2 * y * image.w + 2 * x;
                let bottom = top + image.w;
                pooled
                    .push((plane[top] + plane[top + 1] + plane[bottom] + plane[bottom + 1]) / 4.0);
            }
        }
    }
    pooled
}

#[cfg(test)]
mod vision_tests {
    use super::*;

    fn close(value: f64, expected: f64) {
        assert!((value - expected).abs() < 1e-11, "{value} != {expected}");
    }

    #[test]
    fn band_errors_and_spectral_angles_have_known_values() {
        let truth = Image::new(&[2.0, 2.0, 4.0, 4.0], &[2, 1, 2]).unwrap();
        let prediction = Image::new(&[3.0, 3.0, 6.0, 6.0], &[2, 1, 2]).unwrap();
        close(
            error_relative_global_dimensionless_synthesis(truth, prediction, 4.0).unwrap()[0],
            12.5,
        );
        let truth = Image::new(&[1.0, 0.0, 0.0, 1.0], &[2, 1, 2]).unwrap();
        let prediction = Image::new(&[0.0, 1.0, 1.0, 0.0], &[2, 1, 2]).unwrap();
        assert_eq!(
            spectral_angle_mapper(truth, prediction).unwrap(),
            vec![std::f64::consts::FRAC_PI_2; 2]
        );
    }

    #[test]
    fn gradients_and_variation_respect_the_image_edges() {
        let image = Image::new(&[1.0, 3.0, 2.0, 8.0], &[2, 2]).unwrap();
        assert_eq!(total_variation(image), [14.0]);
        assert_eq!(
            image_gradients(image),
            (vec![1.0, 5.0, 0.0, 0.0], vec![2.0, 0.0, 6.0, 0.0])
        );
    }

    #[test]
    fn psnrb_keeps_nominal_block_counts_for_partial_blocks() {
        let truth = Image::new(&[0.0; 9], &[3, 3]).unwrap();
        let prediction =
            Image::new(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], &[3, 3]).unwrap();
        let expected = -10.0 * (1.0 / 3.0 + 3.0 / (7.0 * 3.0_f64.log2())).log10();
        close(
            peak_signal_noise_ratio_with_blocked_effect(
                truth,
                prediction,
                DataRange::Fixed(1.0),
                2,
            )
            .unwrap(),
            expected,
        );
    }

    #[test]
    fn local_image_scores_have_known_scaling_and_crop() {
        let truth = Image::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], &[3, 3]).unwrap();
        let prediction =
            Image::new(&[2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0], &[3, 3]).unwrap();
        let quality = universal_image_quality_map(truth, prediction, [3, 3], [1.5, 1.5]).unwrap();
        assert_eq!(quality.shape, [1, 1, 1, 1]);
        close(quality.values[0], 0.64);
        let truth = Image::new(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let prediction = Image::new(&[-1.0, -2.0, -3.0, -4.0], &[2, 2]).unwrap();
        close(
            spatial_correlation_coefficient(truth, prediction, 2, None).unwrap()[0],
            -1.0,
        );
        let truth = Image::new(&[2.0; 9], &[3, 3]).unwrap();
        let prediction = Image::new(&[3.0; 9], &[3, 3]).unwrap();
        let rmse = root_mean_squared_error_using_sliding_window(truth, prediction, 2).unwrap();
        assert_eq!(rmse.shape, [1, 3, 3]);
        assert_eq!(rmse.map, vec![1.0; 9]);
        close(rmse.mean, 1.0);
        close(
            relative_average_spectral_error(truth, prediction, 2).unwrap(),
            200.0,
        );
    }

    #[test]
    fn ms_ssim_multiplies_cropped_contrasts_and_final_similarity() {
        let truth = Image::new(&[1.0; 16], &[4, 4]).unwrap();
        let prediction = Image::new(&[2.0; 16], &[4, 4]).unwrap();
        let value = multiscale_structural_similarity_index_measure(
            truth,
            prediction,
            MsSsimOptions {
                gaussian_kernel: false,
                data_range: Some(DataRange::Fixed(2.0)),
                kernel_size: [3; 2],
                betas: &[0.5, 0.5],
                ..Default::default()
            },
        )
        .unwrap();
        close(value[0], (4.0004_f64 / 5.0004).sqrt());
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub enum PanReduction {
    #[default]
    Mean,
    Sum,
    None,
}

#[derive(Clone, Copy, Debug)]
pub struct PanOptions {
    pub norm_order: usize,
    pub window_size: usize,
    pub reduction: PanReduction,
}

impl Default for PanOptions {
    fn default() -> Self {
        Self {
            norm_order: 1,
            window_size: 7,
            reduction: PanReduction::Mean,
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum PanScore {
    Scalar(f64),
    PerBand(Vec<f64>),
}

/// Power mean of changes in Gaussian local UQI between pairs of spectral bands.
/// Each comparison first averages UQI over the batch and its valid spatial windows.
pub fn spectral_distortion_index(ms: Image<'_>, fused: Image<'_>, p: usize) -> Result<f64> {
    if p == 0 {
        return Err(MetricError::new(
            "spectral distortion order must be positive",
        ));
    }
    if (ms.n, ms.c) != (fused.n, fused.c) {
        return Err(MetricError::new(
            "multispectral images must have the same batch and channel counts",
        ));
    }
    let mut changes = Vec::new();
    for band in 0..ms.c {
        for other in band + 1..ms.c {
            let low = pan_band_uqi(&ms, band, &ms, other)?;
            let high = pan_band_uqi(&fused, band, &fused, other)?;
            changes.push((low - high).abs());
        }
    }
    Ok(pan_power_mean(&changes, p, true))
}

/// Compare local UQI between corresponding multispectral and panchromatic bands.
/// With no supplied low-resolution panchromatic image, degrade PAN by a symmetric box filter and bilinear resize.
pub fn spatial_distortion_index(
    fused: Image<'_>,
    ms: Image<'_>,
    pan: Image<'_>,
    pan_lr: Option<Image<'_>>,
    options: PanOptions,
) -> Result<PanScore> {
    if options.norm_order == 0 || options.window_size == 0 {
        return Err(MetricError::new(
            "norm_order and window_size must be positive",
        ));
    }
    if options.window_size >= ms.h.min(ms.w) {
        return Err(MetricError::new(
            "window_size must be smaller than both multispectral dimensions",
        ));
    }
    if (fused.n, fused.c, fused.h, fused.w) != (pan.n, pan.c, pan.h, pan.w)
        || (fused.n, fused.c) != (ms.n, ms.c)
    {
        return Err(MetricError::new(
            "fused and PAN images must match, and MS must share the batch and channel counts",
        ));
    }
    if !fused.h.is_multiple_of(ms.h) || !fused.w.is_multiple_of(ms.w) {
        return Err(MetricError::new(
            "fused height and width must be multiples of the multispectral dimensions",
        ));
    }
    let degraded;
    let pan_lr = match pan_lr {
        Some(image) => {
            if (image.n, image.c, image.h, image.w) != (ms.n, ms.c, ms.h, ms.w) {
                return Err(MetricError::new(
                    "low-resolution PAN must match the multispectral image shape",
                ));
            }
            image
        }
        None => {
            degraded = pan_low_resolution(&pan, ms.h, ms.w, options.window_size);
            Image {
                data: &degraded,
                n: ms.n,
                c: ms.c,
                h: ms.h,
                w: ms.w,
            }
        }
    };
    let changes = (0..ms.c)
        .map(|band| {
            let low = pan_band_uqi(&ms, band, &pan_lr, band)?;
            let high = pan_band_uqi(&fused, band, &pan, band)?;
            Ok((low - high).abs())
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(match options.reduction {
        PanReduction::None => PanScore::PerBand(changes),
        PanReduction::Mean => PanScore::Scalar(pan_power_mean(&changes, options.norm_order, true)),
        PanReduction::Sum => PanScore::Scalar(pan_power_mean(&changes, options.norm_order, false)),
    })
}

/// Combine spectral and spatial distortions with nonnegative relevance exponents.
pub fn quality_with_no_reference(
    fused: Image<'_>,
    ms: Image<'_>,
    pan: Image<'_>,
    pan_lr: Option<Image<'_>>,
    options: PanOptions,
    alpha: f64,
    beta: f64,
) -> Result<PanScore> {
    if !(alpha.is_finite() && beta.is_finite()) || alpha < 0.0 || beta < 0.0 {
        return Err(MetricError::new(
            "alpha and beta must be finite and nonnegative",
        ));
    }
    let spectral = spectral_distortion_index(ms, fused, options.norm_order)?;
    let score = |spatial: f64| (1.0 - spectral).powf(alpha) * (1.0 - spatial).powf(beta);
    Ok(
        match spatial_distortion_index(fused, ms, pan, pan_lr, options)? {
            PanScore::Scalar(spatial) => PanScore::Scalar(score(spatial)),
            PanScore::PerBand(spatial) => {
                PanScore::PerBand(spatial.into_iter().map(score).collect())
            }
        },
    )
}

fn pan_band_uqi(left: &Image<'_>, a: usize, right: &Image<'_>, b: usize) -> Result<f64> {
    let mut total = 0.0;
    for batch in 0..left.n {
        let left_band = Image {
            data: left.plane(batch, a),
            n: 1,
            c: 1,
            h: left.h,
            w: left.w,
        };
        let right_band = Image {
            data: right.plane(batch, b),
            n: 1,
            c: 1,
            h: right.h,
            w: right.w,
        };
        total += universal_image_quality_index(left_band, right_band, [11, 11], [1.5, 1.5])?[0];
    }
    Ok(total / left.n as f64)
}

fn pan_power_mean(values: &[f64], order: usize, mean: bool) -> f64 {
    if values.iter().any(|value| value.is_nan()) {
        return f64::NAN;
    }
    let scale = values.iter().copied().fold(0.0, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    let order = order as f64;
    let sum: f64 = values
        .iter()
        .map(|&value| (value / scale).powf(order))
        .sum();
    let divisor = if mean { values.len() as f64 } else { 1.0 };
    scale * (sum / divisor).powf(1.0 / order)
}

fn pan_low_resolution(image: &Image<'_>, height: usize, width: usize, window: usize) -> Vec<f64> {
    let shrink_y = image.h / height;
    let shrink_x = image.w / width;
    let radius = window / 2;
    let norm = window as f64;
    let y_centers = (0..height).map(|y| y * shrink_y + (shrink_y - 1) / 2);
    let x_centers = (0..width).map(|x| x * shrink_x + (shrink_x - 1) / 2);
    let y_count = if shrink_y.is_multiple_of(2) { 2 } else { 1 };
    let x_count = if shrink_x.is_multiple_of(2) { 2 } else { 1 };
    let symmetric = |position: usize, size: usize| {
        if position < radius {
            radius - position - 1
        } else {
            let source = position - radius;
            if source < size {
                source
            } else {
                size - 1 - (source - size)
            }
        }
    };
    let mut result = Vec::with_capacity(image.n * image.c * height * width);
    let mut horizontal = vec![0.0; image.h * width];
    for batch in 0..image.n {
        for channel in 0..image.c {
            let plane = image.plane(batch, channel);
            for (row, output) in plane
                .chunks_exact(image.w)
                .zip(horizontal.chunks_exact_mut(width))
            {
                for (value, x) in output.iter_mut().zip(x_centers.clone()) {
                    let mut sum = 0.0;
                    for step in 0..x_count {
                        sum += (0..window)
                            .map(|k| row[symmetric(x + step + k, image.w)])
                            .sum::<f64>();
                    }
                    *value = sum / (norm * x_count as f64);
                }
            }
            for y in y_centers.clone() {
                for x in 0..width {
                    let mut sum = 0.0;
                    for step in 0..y_count {
                        sum += (0..window)
                            .map(|k| horizontal[symmetric(y + step + k, image.h) * width + x])
                            .sum::<f64>();
                    }
                    result.push(sum / (norm * y_count as f64));
                }
            }
        }
    }
    result
}

#[cfg(test)]
mod pansharpening_tests {
    use super::*;

    #[test]
    fn symmetric_pan_degradation_matches_even_window_and_half_pixel_geometry() {
        let gradient: Vec<_> = (0..36).map(|i| (10 * (i / 6) + (i % 6)) as f64).collect();
        let image = Image {
            data: &gradient,
            n: 1,
            c: 1,
            h: 6,
            w: 6,
        };
        let degraded = pan_low_resolution(&image, 3, 3, 2);
        assert_eq!(
            degraded,
            [2.75, 4.5, 6.5, 20.25, 22.0, 24.0, 40.25, 42.0, 44.0]
        );
    }

    #[test]
    fn pan_scores_agree_with_analytic_quality_of_scaled_bands() {
        let base: Vec<_> = (0..121)
            .map(|i| (1 + i / 11 + 2 * (i % 11)) as f64)
            .collect();
        let scaled = |factor| {
            base.iter()
                .copied()
                .chain(base.iter().map(|v| v * factor))
                .collect::<Vec<_>>()
        };
        let low = scaled(2.0);
        let high = scaled(3.0);
        let pan = scaled(1.0);
        let image = |data| Image {
            data,
            n: 1,
            c: 2,
            h: 11,
            w: 11,
        };
        let (ms, fused, pan) = (image(&low), image(&high), image(&pan));
        assert!((spectral_distortion_index(ms, fused, 1).unwrap() - 0.28).abs() < 1e-12);
        let options = PanOptions {
            window_size: 1,
            norm_order: 2,
            reduction: PanReduction::None,
        };
        let PanScore::PerBand(per_band) =
            spatial_distortion_index(fused, ms, pan, None, options).unwrap()
        else {
            panic!("expected scores for each spectral band");
        };
        assert!(per_band[0].abs() < 1e-12);
        assert!((per_band[1] - 0.28).abs() < 1e-12);
        let options = PanOptions {
            reduction: PanReduction::Mean,
            norm_order: 1,
            ..options
        };
        let PanScore::Scalar(score) =
            quality_with_no_reference(fused, ms, pan, None, options, 1.0, 1.0).unwrap()
        else {
            panic!("expected a scalar score");
        };
        assert!((score - 0.6192).abs() < 1e-12);
    }
}

/// Pixel-based visual information fidelity (VIF-P), one score per image.
pub fn visual_information_fidelity(
    truth: Image<'_>,
    prediction: Image<'_>,
    sigma_n_sq: f64,
) -> Result<Vec<f64>> {
    if (truth.n, truth.c, truth.h, truth.w)
        != (prediction.n, prediction.c, prediction.h, prediction.w)
    {
        return Err(MetricError::new("VIF images must have matching shapes"));
    }
    if truth.h < 41 || truth.w < 41 {
        return Err(MetricError::new(
            "VIF requires height and width of at least 41",
        ));
    }
    if !sigma_n_sq.is_finite() || sigma_n_sq <= 0.0 {
        return Err(MetricError::new("sigma_n_sq must be finite and positive"));
    }

    let kernels: Vec<_> = [17, 9, 5, 3].into_iter().map(vif_kernel).collect();
    let mut scores = Vec::with_capacity(truth.n);
    for batch in 0..truth.n {
        let mut score = 0.0;
        for channel in 0..truth.c {
            score += vif_plane(
                truth.plane(batch, channel),
                prediction.plane(batch, channel),
                truth.h,
                truth.w,
                &kernels,
                sigma_n_sq,
            );
        }
        scores.push(score / truth.c as f64);
    }
    Ok(scores)
}

fn vif_kernel(width: usize) -> Vec<f64> {
    let radius = (width / 2) as f64;
    let sigma = width as f64 / 5.0;
    let mut values: Vec<_> = (0..width)
        .map(|index| ((-0.5) * ((index as f64 - radius) / sigma).powi(2)).exp())
        .collect();
    let total = values.iter().sum::<f64>();
    for value in &mut values {
        *value /= total;
    }
    values
}

fn vif_plane(
    truth: &[f64],
    prediction: &[f64],
    mut height: usize,
    mut width: usize,
    kernels: &[Vec<f64>],
    noise: f64,
) -> f64 {
    const EPS: f64 = 1e-10;
    let mut pairs: Vec<_> = truth
        .iter()
        .zip(prediction)
        .map(|(&a, &b)| [a, b])
        .collect();
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for (scale, kernel) in kernels.iter().enumerate() {
        if scale > 0 {
            (pairs, height, width) = vif_blur(&pairs, height, width, kernel, 2);
        }
        let moments: Vec<_> = pairs
            .iter()
            .map(|&[a, b]| [a, b, a * a, b * b, a * b])
            .collect();
        let (blurred, _, _) = vif_blur(&moments, height, width, kernel, 1);
        for [mean_a, mean_b, square_a, square_b, product] in blurred {
            let mut reference_variance = (square_a - mean_a * mean_a).max(0.0);
            let prediction_variance = (square_b - mean_b * mean_b).max(0.0);
            let covariance = product - mean_a * mean_b;
            let mut gain = covariance / (reference_variance + EPS);
            let mut residual = prediction_variance - gain * covariance;
            if reference_variance < EPS {
                gain = 0.0;
                residual = prediction_variance;
                reference_variance = 0.0;
            }
            if prediction_variance < EPS {
                gain = 0.0;
                residual = 0.0;
            }
            if gain < 0.0 {
                gain = 0.0;
                residual = prediction_variance;
            }
            numerator += (gain * gain * reference_variance / (residual.max(EPS) + noise)).ln_1p();
            denominator += (reference_variance / noise).ln_1p();
        }
    }
    numerator / denominator
}

// Valid separable convolution, with optional decimation of the resulting plane.
fn vif_blur<const N: usize>(
    input: &[[f64; N]],
    height: usize,
    width: usize,
    kernel: &[f64],
    stride: usize,
) -> (Vec<[f64; N]>, usize, usize) {
    let out_height = (height - kernel.len()) / stride + 1;
    let out_width = (width - kernel.len()) / stride + 1;
    let mut temporary = vec![[0.0; N]; height * out_width];
    for y in 0..height {
        for x in 0..out_width {
            let edge = y * width + x * stride;
            let result = &mut temporary[y * out_width + x];
            for (i, &weight) in kernel.iter().enumerate() {
                for (value, &pixel) in result.iter_mut().zip(&input[edge + i]) {
                    *value += pixel * weight;
                }
            }
        }
    }
    let mut output = vec![[0.0; N]; out_height * out_width];
    for y in 0..out_height {
        for x in 0..out_width {
            let result = &mut output[y * out_width + x];
            for (i, &weight) in kernel.iter().enumerate() {
                let cell = &temporary[(y * stride + i) * out_width + x];
                for (value, &pixel) in result.iter_mut().zip(cell) {
                    *value += pixel * weight;
                }
            }
        }
    }
    (output, out_height, out_width)
}

#[cfg(test)]
mod vif_tests {
    use super::*;

    #[test]
    fn vif_matches_direct_gaussian_convolution_reference() {
        let (height, width) = (41, 41);
        let truth: Vec<_> = (0..height * width)
            .map(|index| ((3 * (index / width) + 5 * (index % width)) % 17) as f64)
            .collect();
        let prediction: Vec<_> = truth
            .iter()
            .enumerate()
            .map(|(index, &value)| {
                0.75 * value + ((index / width + index % width) % 5) as f64 * 0.125
            })
            .collect();
        let kernels: Vec<_> = [17, 9, 5, 3].into_iter().map(vif_kernel).collect();
        let vif = |prediction: &[f64], noise| {
            vif_plane(&truth, prediction, height, width, &kernels, noise)
        };
        assert!((vif(&prediction, 2.0) - 0.7930952685730007).abs() < 1e-12);
        assert!((vif(&prediction, 0.5) - 0.841249589632007).abs() < 1e-12);

        let inverted: Vec<_> = truth.iter().map(|&value| -value).collect();
        assert_eq!(vif(&inverted, 2.0), 0.0);

        let flat = vec![0.0; truth.len()];
        assert!(vif_plane(&flat, &truth, height, width, &kernels, 2.0).is_nan());
    }
}
