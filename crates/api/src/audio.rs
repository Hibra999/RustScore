use crate::{Options, Value};
use rustscore_core::audio;
use rustscore_core::{MetricError, Result};

fn shaped_values(shape: &[usize], values: &mut impl Iterator<Item = f64>) -> Value {
    match shape.split_first() {
        Some((&length, rest)) => {
            Value::Array((0..length).map(|_| shaped_values(rest, values)).collect())
        }
        None => values
            .next()
            .expect("score count matches the batch dimensions")
            .into(),
    }
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let (dimensions, target) = y_true.numeric_array()?;
    let (prediction_dimensions, predictions) = y_pred.numeric_array()?;
    if dimensions != prediction_dimensions {
        return Err(MetricError::new(
            "reference and estimated audio arrays must have equal shapes",
        ));
    }
    let axes = match name {
        "signal_noise_ratio"
        | "scale_invariant_signal_noise_ratio"
        | "scale_invariant_signal_distortion_ratio" => 1,
        "source_aggregated_signal_distortion_ratio" => 2,
        "complex_scale_invariant_signal_noise_ratio" => 3,
        _ => return Err(MetricError::new(format!("unknown audio metric: {name}"))),
    };
    if dimensions.len() < axes || (axes == 3 && dimensions.last() != Some(&2)) {
        return Err(MetricError::new(match axes {
            2 => "SA-SDR requires array shape (..., speaker, time)",
            3 => "complex SI-SNR requires array shape (..., frequency, time, 2)",
            _ => "audio signals require a time axis",
        }));
    }
    let (batch, signal) = dimensions.split_at(dimensions.len() - axes);
    let width = signal.iter().product();
    let zero_mean = options.boolean("zero_mean", false)?;
    let scale_invariant = options.boolean("scale_invariant", true)?;
    let epsilon = options.number("epsilon", f64::EPSILON)?;
    let scores = target
        .chunks_exact(width)
        .zip(predictions.chunks_exact(width))
        .map(|(actual, estimate)| match name {
            "signal_noise_ratio" => audio::signal_noise_ratio(actual, estimate, zero_mean, epsilon),
            "scale_invariant_signal_noise_ratio" => {
                audio::scale_invariant_signal_noise_ratio(actual, estimate, epsilon)
            }
            "scale_invariant_signal_distortion_ratio" => {
                audio::scale_invariant_signal_distortion_ratio(actual, estimate, zero_mean, epsilon)
            }
            "source_aggregated_signal_distortion_ratio" => {
                audio::source_aggregated_signal_distortion_ratio(
                    actual,
                    estimate,
                    signal[1],
                    scale_invariant,
                    zero_mean,
                    epsilon,
                )
            }
            _ => audio::complex_scale_invariant_signal_noise_ratio(
                actual, estimate, signal[0], signal[1], zero_mean, epsilon,
            ),
        })
        .collect::<Result<Vec<_>>>()?;
    match options.text("reduction", "none")? {
        "none" => Ok(shaped_values(batch, &mut scores.into_iter())),
        "mean" => Ok((scores.iter().sum::<f64>() / scores.len() as f64).into()),
        _ => Err(MetricError::new("audio reduction must be 'none' or 'mean'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_scores_retain_outer_dimensions_and_reduce_on_request() {
        let truth = Value::from(vec![vec![vec![1.0, 1.0], vec![2.0, 2.0]]]);
        let pred = Value::from(vec![vec![vec![0.0, 0.0], vec![0.0, 0.0]]]);
        let expected = Value::from(vec![vec![0.0, 0.0]]);
        assert_eq!(
            evaluate("signal_noise_ratio", &truth, &pred, &Options(&[])).unwrap(),
            expected
        );
        let options = [("reduction".into(), Value::Text("mean".into()))];
        assert_eq!(
            evaluate("signal_noise_ratio", &truth, &pred, &Options(&options)).unwrap(),
            0.0.into()
        );
        assert!(evaluate(
            "complex_scale_invariant_signal_noise_ratio",
            &truth,
            &Value::from(vec![1.0, 1.0]),
            &Options(&[])
        )
        .is_err());
    }
}
