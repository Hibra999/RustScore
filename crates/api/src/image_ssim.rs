use crate::{image_psnr, Options, Value};
use rustscore_core::vision::{self, Image, SsimAuxiliary, SsimOptions};
use rustscore_core::{MetricError, Result};

pub fn evaluate(y_true: &Value, y_pred: &Value, options: &Options<'_>) -> Result<Value> {
    let (shape, reference) = y_true.numeric_array()?;
    let (prediction_shape, prediction) = y_pred.numeric_array()?;
    if shape != prediction_shape {
        return Err(MetricError::new("SSIM input arrays must share their shape"));
    }
    let auxiliary = match (
        options.boolean("return_full_image", false)?,
        options.boolean("return_contrast_sensitivity", false)?,
    ) {
        (false, false) => SsimAuxiliary::None,
        (true, false) => SsimAuxiliary::Map,
        (false, true) => SsimAuxiliary::Contrast,
        (true, true) => {
            return Err(MetricError::new(
                "choose the SSIM map or contrast sensitivity",
            ))
        }
    };
    let ssim = SsimOptions {
        gaussian_kernel: options.boolean("gaussian_kernel", true)?,
        sigma: pair(options.get("sigma"), 1.5, Value::number)?,
        kernel_size: pair(options.get("kernel_size"), 11, Value::usize)?,
        data_range: match options.get("data_range") {
            Value::Null => None,
            value => Some(image_psnr::data_range(value)?),
        },
        k1: options.number("k1", 0.01)?,
        k2: options.number("k2", 0.03)?,
    };
    let (scores, detail) = vision::structural_similarity_index_measure(
        Image::new(&reference, &shape)?,
        Image::new(&prediction, &shape)?,
        ssim,
        auxiliary,
    )?;
    let score = match options.get("reduction") {
        Value::Text(name) if name == "sum" => Value::from(scores.iter().sum::<f64>()),
        Value::Text(name) if name == "mean" || name == "elementwise_mean" => {
            Value::from(scores.iter().sum::<f64>() / scores.len() as f64)
        }
        Value::Null => Value::from(scores),
        Value::Text(name) if name == "none" => Value::from(scores),
        _ => {
            return Err(MetricError::new(
                "reduction must be 'elementwise_mean', 'sum', or 'none'",
            ))
        }
    };
    if let Some(detail) = detail {
        let output = if matches!(auxiliary, SsimAuxiliary::Map) {
            image_psnr::shaped_result(&detail, &shape)
        } else {
            detail.into()
        };
        Ok(Value::Array(vec![score, output]))
    } else {
        Ok(score)
    }
}

fn pair<T: Copy>(value: &Value, default: T, read: impl Fn(&Value) -> Result<T>) -> Result<[T; 2]> {
    match value {
        Value::Null => Ok([default; 2]),
        Value::Array(values) => {
            let [a, b] = values.as_slice() else {
                return Err(MetricError::new(
                    "provide one value or two spatial axis values",
                ));
            };
            Ok([read(a)?, read(b)?])
        }
        value => Ok([read(value)?; 2]),
    }
}
