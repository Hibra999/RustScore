use crate::{Options, Value};
use rustscore_core::{image, MetricError, Result};

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    if crate::ssim_3d::supports(name, y_true, y_pred) {
        return crate::ssim_3d::evaluate(name, y_true, y_pred, options);
    }
    if name == "peak_signal_noise_ratio" {
        return crate::image_psnr::evaluate(y_true, y_pred, options);
    }
    if name == "structural_similarity_index_measure" {
        return crate::image_ssim::evaluate(y_true, y_pred, options);
    }
    if crate::image_perceptual::supports_name(name) {
        return crate::image_perceptual::evaluate(name, y_true, y_pred, options);
    }
    if matches!(
        name,
        "kernel_inception_distance"
            | "inception_score"
            | "frechet_inception_distance"
            | "memorization_informed_frechet_inception_distance"
    ) {
        return crate::image_distribution::evaluate(name, y_true, y_pred, options);
    }
    if !matches!(name, "psnr" | "ssim") {
        return crate::vision::evaluate(name, y_true, y_pred, options);
    }
    let (shape, truth) = y_true.numeric_array()?;
    let (prediction_shape, prediction) = y_pred.numeric_array()?;
    if shape.is_empty() || shape != prediction_shape {
        return Err(MetricError::new(
            "reference and predicted images must have the same shape",
        ));
    }
    match name {
        "psnr" => image::psnr(&truth, &prediction, options.number("data_range", 1.0)?),
        "ssim" => {
            let data_range = match (options.get("data_range"), options.get("dynamic_range")) {
                (Value::Null, Value::Null) => 255.0,
                (value, Value::Null) | (Value::Null, value) => value.number()?,
                (left, right) if left.number()? == right.number()? => left.number()?,
                _ => return Err(MetricError::new("data_range and dynamic_range must agree")),
            };
            let channel_axis = match options.get("channel_axis") {
                Value::Null if options.boolean("multichannel", false)? && shape.len() > 2 => {
                    Some(shape.len() - 1)
                }
                Value::Null => None,
                value => Some(value.usize()?),
            };
            image::ssim(
                &truth,
                &prediction,
                &shape,
                data_range,
                options.usize("window_size", 11)?,
                channel_axis,
            )
        }
        _ => return Err(MetricError::new(format!("unknown image metric: {name}"))),
    }
    .map(Value::from)
}
