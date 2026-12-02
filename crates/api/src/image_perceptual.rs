use crate::{Options, Value};
use rustscore_core::image_perceptual::{self, FeatureLayer};
use rustscore_core::{MetricError, Result};

pub fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "lpips_from_features"
            | "dists_from_features"
            | "arniqa_from_features"
            | "perceptual_path_length_from_distances"
    )
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    match name {
        "lpips_from_features" => image_perceptual::lpips(
            &layers(y_true, y_pred)?,
            &options.get("layer_weights").numbers()?,
        )
        .map(Value::from),
        "dists_from_features" => image_perceptual::dists(
            &layers(y_true, y_pred)?,
            &options.get("alpha_weights").numbers()?,
            &options.get("beta_weights").numbers()?,
        )
        .map(Value::from),
        "arniqa_from_features" => arniqa(y_true, y_pred, options),
        "perceptual_path_length_from_distances" => {
            let quantile = |key| match options.get(key) {
                Value::Null => Ok(None),
                value => value.number().map(Some),
            };
            let (mean, sd, distances) = image_perceptual::perceptual_path_length(
                &y_true.numbers()?,
                options.number("epsilon", 1e-4)?,
                quantile("lower_discard")?,
                quantile("upper_discard")?,
            )?;
            Ok(Value::Array(vec![mean.into(), sd.into(), distances.into()]))
        }
        _ => Err(MetricError::new(format!(
            "unknown perceptual image metric: {name}"
        ))),
    }
}

fn layers(y_true: &Value, y_pred: &Value) -> Result<Vec<FeatureLayer>> {
    let truth = y_true.array()?;
    let predicted = y_pred.array()?;
    if truth.len() != predicted.len() {
        return Err(MetricError::new(
            "the encoder outputs must share their layer order",
        ));
    }
    truth
        .iter()
        .zip(predicted)
        .map(|(a, b)| {
            let (shape, actual) = a.numeric_array()?;
            let (predicted_shape, predicted) = b.numeric_array()?;
            if shape.len() != 3 || predicted_shape != shape {
                return Err(MetricError::new(
                    "paired encoder maps must share shape (channels,height,width)",
                ));
            }
            FeatureLayer::new(actual, predicted, shape[0])
        })
        .collect()
}

fn arniqa(full: &Value, half: &Value, options: &Options<'_>) -> Result<Value> {
    let (shape, full) = full.numeric_array()?;
    let (half_shape, half) = half.numeric_array()?;
    if shape != half_shape || !(1..=2).contains(&shape.len()) {
        return Err(MetricError::new(
            "full and half scale encodings must share their shape",
        ));
    }
    let rating_max = match options.text("regressor_dataset", "koniq10k")? {
        "koniq10k" => 100.0,
        "kadid10k" => 5.0,
        _ => {
            return Err(MetricError::new(
                "regressor_dataset must be 'koniq10k' or 'kadid10k'",
            ))
        }
    };
    let coefficients = options.get("coefficients").numbers()?;
    let bias = options.number("bias", 0.0)?;
    let dim = shape[shape.len() - 1];
    let scores = full
        .chunks_exact(dim)
        .zip(half.chunks_exact(dim))
        .map(|(a, b)| image_perceptual::arniqa_regression(a, b, &coefficients, bias, rating_max));
    match options.text("reduction", "mean")? {
        "mean" => Ok((scores.sum::<Result<f64>>()? / (full.len() / dim) as f64).into()),
        "sum" => scores.sum::<Result<f64>>().map(Value::from),
        "none" => scores.collect::<Result<Vec<_>>>().map(Value::from),
        _ => Err(MetricError::new(
            "reduction must be 'mean', 'sum', or 'none'",
        )),
    }
}
