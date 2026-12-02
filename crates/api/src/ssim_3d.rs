use crate::{image_psnr, Options, Value};
use rustscore_core::ssim_3d::{self, Detail, Volume};
use rustscore_core::vision::{MsSsimNormalize, MsSsimOptions, SsimAuxiliary};
use rustscore_core::{MetricError, Result};

pub fn supports(name: &str, truth: &Value, prediction: &Value) -> bool {
    matches!(
        name,
        "structural_similarity_index_measure" | "multiscale_structural_similarity_index_measure"
    ) && (has_volume_axes(truth) || has_volume_axes(prediction))
}

fn has_volume_axes(mut value: &Value) -> bool {
    for axis in 0..5 {
        let Value::Array(values) = value else {
            return false;
        };
        if axis == 4 {
            return true;
        }
        let Some(first) = values.first() else {
            return false;
        };
        value = first;
    }
    false
}

fn axes<T: Copy>(value: &Value, default: T, read: impl Fn(&Value) -> Result<T>) -> Result<[T; 3]> {
    match value {
        Value::Null => Ok([default; 3]),
        Value::Array(values) => {
            let [d, h, w] = values.as_slice() else {
                return Err(MetricError::new(
                    "provide a scalar or three spatial axis values in D, H, W order",
                ));
            };
            Ok([read(d)?, read(h)?, read(w)?])
        }
        value => Ok([read(value)?; 3]),
    }
}

fn option<'a>(options: &'a Options<'_>, name: &str, default: &'a str) -> Result<&'a str> {
    match options.get(name) {
        Value::Null if options.0.iter().any(|(key, _)| key == name) => Ok("none"),
        Value::Null => Ok(default),
        value => value.text(),
    }
}

fn reduce(scores: Vec<f64>, reduction: &str) -> Result<Value> {
    match reduction {
        "none" => Ok(scores.into()),
        "sum" => Ok(scores.iter().sum::<f64>().into()),
        "mean" | "elementwise_mean" => {
            Ok((scores.iter().sum::<f64>() / scores.len() as f64).into())
        }
        _ => Err(MetricError::new(
            "reduction must be elementwise_mean, sum, or none",
        )),
    }
}

pub fn evaluate(
    name: &str,
    truth: &Value,
    prediction: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let (shape, truth) = truth.numeric_array()?;
    let (pred_shape, prediction) = prediction.numeric_array()?;
    let truth = Volume::new(&truth, &shape)?;
    let prediction = Volume::new(&prediction, &pred_shape)?;
    let settings = ssim_3d::Options {
        gaussian_kernel: options.boolean("gaussian_kernel", true)?,
        sigma: axes(options.get("sigma"), 1.5, Value::number)?,
        kernel_size: axes(options.get("kernel_size"), 11, Value::usize)?,
        data_range: match options.get("data_range") {
            Value::Null => None,
            value => Some(image_psnr::data_range(value)?),
        },
        k1: options.number("k1", 0.01)?,
        k2: options.number("k2", 0.03)?,
    };
    let reduction = option(options, "reduction", "elementwise_mean")?;
    if name == "multiscale_structural_similarity_index_measure" {
        let defaults = MsSsimOptions::default();
        let supplied;
        let betas = match options.get("betas") {
            Value::Null => defaults.betas,
            value => {
                supplied = value.numbers()?;
                &supplied
            }
        };
        let normalize = match option(options, "normalize", "relu")? {
            "relu" => MsSsimNormalize::Relu,
            "simple" => MsSsimNormalize::Simple,
            "none" => MsSsimNormalize::None,
            _ => return Err(MetricError::new("normalize must be relu, simple, or none")),
        };
        return reduce(
            ssim_3d::multiscale_structural_similarity(
                truth, prediction, settings, betas, normalize,
            )?,
            reduction,
        );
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
    let (scores, detail) = ssim_3d::structural_similarity(truth, prediction, settings, auxiliary)?;
    let score = reduce(scores, reduction)?;
    Ok(match detail {
        Detail::None => score,
        Detail::Contrast(contrast) => vec![score, contrast.into()].into(),
        Detail::Map { shape, values } => {
            vec![score, image_psnr::shaped_result(&values, &shape)].into()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_volumes_and_keeps_auxiliary_shape() {
        let name = "structural_similarity_index_measure";
        let truth = Value::from(vec![vec![vec![vec![vec![0.2, 0.4, 0.3, 0.5, 0.6]; 4]; 4]]]);
        assert!(supports(name, &truth, &truth));
        let planar = Value::from(vec![vec![1.0]]);
        assert!(!supports(name, &planar, &planar));
        let mut keys = vec![
            ("sigma".to_owned(), 0.65.into()),
            ("kernel_size".to_owned(), 3_usize.into()),
            ("data_range".to_owned(), 1.0.into()),
            ("return_full_image".to_owned(), Value::Bool(true)),
        ];
        let result = evaluate(name, &truth, &truth, &Options(&keys)).unwrap();
        let output = result.array().unwrap();
        assert_eq!(output[0].number().unwrap(), 1.0);
        let (shape, map) = output[1].numeric_array().unwrap();
        assert_eq!(shape, [1, 1, 4, 4, 3]);
        assert!(map.iter().all(|&value| value == 1.0));

        keys.push(("reduction".to_owned(), Value::Null));
        let result = evaluate(name, &truth, &truth, &Options(&keys)).unwrap();
        assert_eq!(result.array().unwrap()[0].numbers().unwrap(), [1.0]);
    }
}
