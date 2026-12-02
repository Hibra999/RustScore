use crate::{Options, Value};
use rustscore_core::vision::{
    self, DataRange, Image, MsSsimNormalize, MsSsimOptions, PanOptions, PanReduction, PanScore,
};
use rustscore_core::{MetricError, Result};

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let (truth_shape, truth_data) = y_true.numeric_array()?;
    let truth = input_image(name, &truth_data, &truth_shape)?;
    match name {
        "total_variation" => return reduce(vision::total_variation(truth), options, "sum"),
        "image_gradients" => {
            let (dy, dx) = vision::image_gradients(truth);
            return Ok(vec![reshape(&dy, &truth_shape), reshape(&dx, &truth_shape)].into());
        }
        _ => {}
    }
    let (prediction_shape, prediction_data) = y_pred.numeric_array()?;
    let prediction = input_image(name, &prediction_data, &prediction_shape)?;
    let score = match name {
        "error_relative_global_dimensionless_synthesis" => {
            return reduce(
                vision::error_relative_global_dimensionless_synthesis(
                    truth,
                    prediction,
                    options.number("ratio", 4.0)?,
                )?,
                options,
                "elementwise_mean",
            )
        }
        "spectral_angle_mapper" => {
            let scores = vision::spectral_angle_mapper(truth, prediction)?;
            if options.text("reduction", "elementwise_mean")? == "none" {
                let [n, _, h, w] = truth.dimensions();
                return Ok(reshape(&scores, &[n, h, w]));
            }
            return reduce(scores, options, "elementwise_mean");
        }
        "universal_image_quality_index" => {
            let kernel = pair(options.get("kernel_size"), 11, Value::usize)?;
            let sigma = pair(options.get("sigma"), 1.5, Value::number)?;
            let map = vision::universal_image_quality_map(truth, prediction, kernel, sigma)?;
            if options.text("reduction", "elementwise_mean")? == "none" {
                return Ok(reshape(&map.values, &map.shape));
            }
            return reduce(map.values, options, "elementwise_mean");
        }
        "peak_signal_noise_ratio_with_blocked_effect" => {
            let range = data_range(options.get("data_range"))?
                .ok_or_else(|| MetricError::new("data_range is required for PSNR-B"))?;
            vision::peak_signal_noise_ratio_with_blocked_effect(
                truth,
                prediction,
                range,
                options.usize("block_size", 8)?,
            )?
        }
        "spatial_correlation_coefficient" => {
            let filter = match options.get("hp_filter") {
                Value::Null => None,
                value => Some(value.matrix()?),
            };
            return reduce(
                vision::spatial_correlation_coefficient(
                    truth,
                    prediction,
                    options.usize("window_size", 8)?,
                    filter.as_deref(),
                )?,
                options,
                "mean",
            );
        }
        "root_mean_squared_error_using_sliding_window" => {
            let result = vision::root_mean_squared_error_using_sliding_window(
                truth,
                prediction,
                options.usize("window_size", 8)?,
            )?;
            if options.boolean("return_rmse_map", false)? {
                return Ok(vec![result.mean.into(), reshape(&result.map, &result.shape)].into());
            }
            result.mean
        }
        "relative_average_spectral_error" => vision::relative_average_spectral_error(
            truth,
            prediction,
            options.usize("window_size", 8)?,
        )?,
        "visual_information_fidelity" => {
            return reduce(
                vision::visual_information_fidelity(
                    truth,
                    prediction,
                    options.number("sigma_n_sq", 2.0)?,
                )?,
                options,
                "mean",
            )
        }
        "multiscale_structural_similarity_index_measure" => {
            return ms_ssim(truth, prediction, options);
        }
        "spectral_distortion_index" => {
            let reduction = pan_reduction(options)?;
            let score =
                vision::spectral_distortion_index(truth, prediction, options.usize("p", 1)?)?;
            if matches!(reduction, PanReduction::None) && truth.dimensions()[1] == 1 {
                return Ok(vec![vec![score]].into());
            }
            score
        }
        "spatial_distortion_index" | "quality_with_no_reference" => {
            return spatial_distortion(name, truth, prediction, options);
        }
        _ => return Err(MetricError::new(format!("unknown image metric: {name}"))),
    };
    Ok(score.into())
}

fn input_image<'a>(name: &str, values: &'a [f64], shape: &[usize]) -> Result<Image<'a>> {
    if name == "spatial_correlation_coefficient" {
        if let [n, h, w] = shape {
            return Image::new(values, &[*n, 1, *h, *w]);
        }
    }
    Image::new(values, shape)
}

fn reduce(values: Vec<f64>, options: &Options<'_>, default: &str) -> Result<Value> {
    match options.text("reduction", default)? {
        "mean" | "elementwise_mean" => {
            Ok((values.iter().sum::<f64>() / values.len() as f64).into())
        }
        "sum" => Ok(values.iter().sum::<f64>().into()),
        "none" => Ok(values.into()),
        _ => Err(MetricError::new(
            "reduction must be mean, elementwise_mean, sum, or none",
        )),
    }
}

fn reshape(values: &[f64], shape: &[usize]) -> Value {
    if shape.len() == 1 {
        return values.to_vec().into();
    }
    let stride: usize = shape[1..].iter().product();
    (0..shape[0])
        .map(|i| reshape(&values[i * stride..(i + 1) * stride], &shape[1..]))
        .collect::<Vec<_>>()
        .into()
}

fn pair<T: Copy>(value: &Value, default: T, parse: fn(&Value) -> Result<T>) -> Result<[T; 2]> {
    match value {
        Value::Null => Ok([default; 2]),
        Value::Array(items) => {
            let [first, second] = items.as_slice() else {
                return Err(MetricError::new("expected two window dimensions"));
            };
            Ok([parse(first)?, parse(second)?])
        }
        value => Ok([parse(value)?; 2]),
    }
}

fn data_range(value: &Value) -> Result<Option<DataRange>> {
    match value {
        Value::Null => Ok(None),
        Value::Array(_) => Ok(Some(DataRange::Clamp(pair(value, 1.0, Value::number)?))),
        value => Ok(Some(DataRange::Fixed(value.number()?))),
    }
}

fn ms_ssim(truth: Image<'_>, prediction: Image<'_>, options: &Options<'_>) -> Result<Value> {
    let weights;
    let betas = match options.get("betas") {
        Value::Null => MsSsimOptions::default().betas,
        value => {
            weights = value.numbers()?;
            &weights
        }
    };
    let normalize = match options.text("normalize", "relu")? {
        "relu" => MsSsimNormalize::Relu,
        "simple" => MsSsimNormalize::Simple,
        "none" => MsSsimNormalize::None,
        _ => return Err(MetricError::new("normalize must be relu, simple, or none")),
    };
    let scores = vision::multiscale_structural_similarity_index_measure(
        truth,
        prediction,
        MsSsimOptions {
            betas,
            normalize,
            gaussian_kernel: options.boolean("gaussian_kernel", true)?,
            sigma: pair(options.get("sigma"), 1.5, Value::number)?,
            kernel_size: pair(options.get("kernel_size"), 11, Value::usize)?,
            data_range: data_range(options.get("data_range"))?,
            k1: options.number("k1", 0.01)?,
            k2: options.number("k2", 0.03)?,
        },
    )?;
    reduce(scores, options, "elementwise_mean")
}

fn pan_reduction(options: &Options<'_>) -> Result<PanReduction> {
    match options.text("reduction", "mean")? {
        "mean" | "elementwise_mean" => Ok(PanReduction::Mean),
        "sum" => Ok(PanReduction::Sum),
        "none" => Ok(PanReduction::None),
        _ => Err(MetricError::new("reduction must be mean, sum, or none")),
    }
}

fn spatial_distortion(
    name: &str,
    truth: Image<'_>,
    prediction: Image<'_>,
    options: &Options<'_>,
) -> Result<Value> {
    let (shape, pan) = options.get("pan").numeric_array()?;
    let pan = Image::new(&pan, &shape)?;
    let low = match options.get("pan_lr") {
        Value::Null => None,
        value => Some(value.numeric_array()?),
    };
    let pan_lr = low
        .as_ref()
        .map(|(shape, values)| Image::new(values, shape))
        .transpose()?;
    let pan_options = PanOptions {
        norm_order: options.usize("norm_order", 1)?,
        window_size: options.usize("window_size", 7)?,
        reduction: pan_reduction(options)?,
    };
    let score = if name == "quality_with_no_reference" {
        vision::quality_with_no_reference(
            prediction,
            truth,
            pan,
            pan_lr,
            pan_options,
            options.number("alpha", 1.0)?,
            options.number("beta", 1.0)?,
        )?
    } else {
        vision::spatial_distortion_index(prediction, truth, pan, pan_lr, pan_options)?
    };
    Ok(match score {
        PanScore::Scalar(score) => score.into(),
        PanScore::PerBand(scores) => scores.into(),
    })
}
