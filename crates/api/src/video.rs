use crate::{Options, Value};
use rustscore_core::{video, MetricError, Result};

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    if name == "vmaf_from_features" {
        return crate::vmaf::evaluate(y_true, options);
    }
    if name == "vmaf_mean" {
        return video::vmaf_mean(&y_true.numbers()?).map(Value::from);
    }
    let (shape, reference) = y_true.numeric_array()?;
    let (prediction_shape, prediction) = y_pred.numeric_array()?;
    if shape != prediction_shape || !(3..=4).contains(&shape.len()) {
        return Err(MetricError::new(
            "clips must share a (frames, height, width[, channels]) shape",
        ));
    }
    let range = options.number("data_range", 1.0)?;
    match name {
        "video_psnr" => video::video_psnr(
            &reference,
            &prediction,
            reference.len() / shape[0],
            range,
            match options.text("pooling", "global")? {
                "global" => false,
                "mean" => true,
                _ => return Err(MetricError::new("pooling must be 'global' or 'mean'")),
            },
        ),
        "video_ssim" => video::video_ssim(
            &reference,
            &prediction,
            &shape[1..],
            range,
            options.usize("window_size", 11)?,
            (shape.len() == 4).then_some(2),
        ),
        _ => Err(MetricError::new(format!("unknown video metric: {name}"))),
    }
    .map(Value::from)
}
