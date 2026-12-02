use crate::{Options, Value};
use rustscore_core::shape::{procrustes_disparity, torch::procrustes_fit};
use rustscore_core::{MetricError, Result};

pub fn evaluate(y_true: &Value, y_pred: &Value, options: &Options<'_>) -> Result<Value> {
    let (shape, actual) = y_true.numeric_array()?;
    let (prediction_shape, predicted) = y_pred.numeric_array()?;
    if shape != prediction_shape {
        return Err(MetricError::new("point clouds must have the same shape"));
    }
    let &[samples, points, coordinates] = shape.as_slice() else {
        return Err(MetricError::new(
            "provide point clouds with shape batch × points × coordinates",
        ));
    };
    let size = points * coordinates;
    let pairs = actual.chunks_exact(size).zip(predicted.chunks_exact(size));
    if !options.boolean("return_all", false)? {
        let disparities = pairs
            .map(|(actual, predicted)| procrustes_disparity(actual, predicted, coordinates))
            .collect::<Result<Vec<_>>>();
        return Ok(disparities.map_or_else(|_| fallback(samples, coordinates), Value::from));
    }
    let mut disparities = Vec::with_capacity(samples);
    let mut scales = Vec::with_capacity(samples);
    let mut rotations = Vec::with_capacity(samples);
    for (actual, predicted) in pairs {
        let Ok(fit) = procrustes_fit(actual, predicted, coordinates) else {
            return Ok(fallback(samples, coordinates));
        };
        disparities.push(fit.disparity);
        scales.push(vec![fit.scale]);
        rotations.push(fit.rotation);
    }
    Ok(vec![
        Value::from(disparities),
        Value::from(scales),
        Value::from(rotations),
    ]
    .into())
}

fn fallback(samples: usize, coordinates: usize) -> Value {
    let identity: Vec<Vec<f64>> = (0..coordinates)
        .map(|row| {
            (0..coordinates)
                .map(|column| f64::from(u8::from(row == column)))
                .collect()
        })
        .collect();
    vec![Value::from(0.0), vec![1.0; samples].into(), identity.into()].into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_rotation_in_torch_orientation_and_explicit_fallback() {
        let cloud = vec![
            vec![0.0, 0.0],
            vec![2.0, 0.0],
            vec![1.0, 1.0],
            vec![-1.0, 2.0],
        ];
        let actual = vec![cloud.clone(), cloud].into();
        let predicted = vec![
            vec![
                vec![-1.0, 3.0],
                vec![0.0, 5.0],
                vec![-0.2, 4.0],
                vec![-5.0, 3.0],
            ],
            vec![
                vec![7.0, -3.0],
                vec![3.0, -3.0],
                vec![5.0, -1.0],
                vec![9.0, 1.0],
            ],
        ]
        .into();
        let keys = [("return_all".to_string(), Value::Bool(true))];
        let result = evaluate(&actual, &predicted, &Options(&keys)).unwrap();
        let result = result.array().unwrap();
        let scales = result[1].matrix().unwrap();
        let (shape, rotation) = result[2].numeric_array().unwrap();
        assert_eq!(shape, [2, 2, 2]);
        let disparities = result[0].numbers().unwrap();
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} differs from {b}");
        close(disparities[0], 0.15150190050119416);
        close(disparities[1], 0.0);
        close(scales[0][0], 0.9211395657004456);
        close(scales[1][0], 1.0);
        for (a, b) in rotation.into_iter().zip([
            0.5921354410730932,
            0.8058384574002244,
            -0.8058384574002244,
            0.592135441073093,
            -1.0,
            0.0,
            0.0,
            1.0,
        ]) {
            close(a, b);
        }
        let scores = evaluate(&actual, &predicted, &Options(&[]))
            .unwrap()
            .numbers()
            .unwrap();
        close(scores[0], disparities[0]);
        close(scores[1], disparities[1]);
        let missing = vec![vec![vec![0.0; 2]; 4]; 2].into();
        assert_eq!(
            evaluate(&actual, &missing, &Options(&[])).unwrap(),
            fallback(2, 2)
        );
    }
}
