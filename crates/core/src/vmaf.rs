//! Inference for libvmaf RBF support-vector regression models on extracted frame features.

use crate::{MetricError, Result};
use serde_json::Value;

struct RbfModel {
    gamma: f64,
    rho: f64,
    support: Vec<(f64, Vec<f64>)>,
}

impl RbfModel {
    fn parse(source: &str, features: usize) -> Result<Self> {
        let (metadata, rows) = source
            .split_once("\nSV\n")
            .ok_or_else(|| MetricError::new("missing libsvm support vectors"))?;
        let header = |key: &str| {
            metadata.lines().find_map(|row| {
                let (name, value) = row.split_once(' ')?;
                (key == name).then_some(value.trim())
            })
        };
        if header("svm_type") != Some("nu_svr") || header("kernel_type") != Some("rbf") {
            return Err(MetricError::new(
                "VMAF requires a libsvm nu-SVR model with an RBF kernel",
            ));
        }
        let gamma = finite(header("gamma"))?;
        let rho = finite(header("rho"))?;
        if gamma <= 0.0 {
            return Err(MetricError::new("RBF gamma must be positive"));
        }
        let mut support = Vec::new();
        for row in rows.lines().filter(|line| !line.trim().is_empty()) {
            let mut fields = row.split_ascii_whitespace();
            let weight = finite(fields.next())?;
            let mut vector = vec![0.0; features];
            let mut last = 0;
            for field in fields {
                let (index, value) = field
                    .split_once(':')
                    .ok_or_else(|| MetricError::new("invalid libsvm vector field"))?;
                let index = index
                    .parse::<usize>()
                    .map_err(|_| MetricError::new("invalid libsvm feature index"))?;
                if index <= last || index > features {
                    return Err(MetricError::new(
                        "libsvm indices must be sorted in the model feature range",
                    ));
                }
                vector[index - 1] = finite(Some(value))?;
                last = index;
            }
            support.push((weight, vector));
        }
        let count = header("total_sv").and_then(|n| n.parse::<usize>().ok());
        if support.is_empty() || count != Some(support.len()) {
            return Err(MetricError::new(
                "libsvm support-vector count does not match the model",
            ));
        }
        Ok(Self {
            gamma,
            rho,
            support,
        })
    }

    fn predict(&self, features: &[f64]) -> f64 {
        let scale = self.gamma.sqrt();
        self.support
            .iter()
            .map(|(weight, vector)| {
                let distance = features
                    .iter()
                    .zip(vector)
                    .map(|(a, b)| ((a - b) * scale).powi(2))
                    .sum::<f64>();
                weight * (-distance).exp()
            })
            .sum::<f64>()
            - self.rho
    }
}

fn finite(text: Option<&str>) -> Result<f64> {
    text.and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite())
        .ok_or_else(|| MetricError::new("expected a finite number in libsvm data"))
}

fn json_numbers(value: &Value, expected: usize) -> Result<Vec<f64>> {
    let array = value
        .as_array()
        .filter(|a| a.len() == expected)
        .ok_or_else(|| {
            MetricError::new("VMAF model parameter count does not match its features")
        })?;
    array
        .iter()
        .map(|value| {
            value
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| MetricError::new("VMAF model parameters must be finite numbers"))
        })
        .collect()
}

/// Reads standard libvmaf JSON with a finite, single RBF regression model.
/// Feature columns follow `model_dict.feature_names`, and each row represents a frame.
pub fn vmaf_scores(
    features: &[Vec<f64>],
    model_json: &str,
    enable_transform: bool,
    enable_clip: bool,
) -> Result<Vec<f64>> {
    let root: Value = serde_json::from_str(model_json)
        .map_err(|e| MetricError::new(format!("invalid VMAF model JSON: {e}")))?;
    let params = &root["model_dict"];
    let dim = params["feature_names"]
        .as_array()
        .filter(|items| !items.is_empty() && items.iter().all(Value::is_string))
        .map(Vec::len)
        .ok_or_else(|| MetricError::new("VMAF needs an ordered feature_names list"))?;
    if features.is_empty()
        || features
            .iter()
            .any(|f| f.len() != dim || f.iter().any(|v| !v.is_finite()))
    {
        return Err(MetricError::new(
            "frame features must be finite and follow model feature_names",
        ));
    }
    let (slopes, intercepts) = match params["norm_type"].as_str() {
        Some("none") | None => (vec![1.0; dim + 1], vec![0.0; dim + 1]),
        Some("linear_rescale") => (
            json_numbers(&params["slopes"], dim + 1)?,
            json_numbers(&params["intercepts"], dim + 1)?,
        ),
        _ => return Err(MetricError::new("unsupported VMAF normalization")),
    };
    if slopes[0] == 0.0 {
        return Err(MetricError::new(
            "VMAF output normalization slope must be nonzero",
        ));
    }
    let source = params["model"]
        .as_str()
        .ok_or_else(|| MetricError::new("VMAF model_dict needs a libsvm model string"))?;
    let source = if source.contains('\r') {
        std::borrow::Cow::Owned(source.replace("\r\n", "\n"))
    } else {
        std::borrow::Cow::Borrowed(source)
    };
    let model = RbfModel::parse(&source, dim)?;
    let transform = if enable_transform {
        Some(Transform::parse(&params["score_transform"])?)
    } else {
        None
    };
    let clip = if enable_clip && !params["score_clip"].is_null() {
        let bounds = json_numbers(&params["score_clip"], 2)?;
        if bounds[0] > bounds[1] {
            return Err(MetricError::new("VMAF clipping bounds must be ordered"));
        }
        Some([bounds[0], bounds[1]])
    } else {
        None
    };

    features
        .iter()
        .map(|frame| {
            let normalized = frame
                .iter()
                .zip(&slopes[1..])
                .zip(&intercepts[1..])
                .map(|((&value, &slope), &intercept)| value * slope + intercept)
                .collect::<Vec<_>>();
            if normalized.iter().any(|v| !v.is_finite()) {
                return Err(MetricError::new("VMAF feature normalization overflowed"));
            }
            let prediction = (model.predict(&normalized) - intercepts[0]) / slopes[0];
            let prediction = transform
                .as_ref()
                .map_or(prediction, |t| t.apply(prediction));
            let prediction = clip.map_or(prediction, |[low, high]| prediction.clamp(low, high));
            if !prediction.is_finite() {
                return Err(MetricError::new("VMAF model produced a nonfinite score"));
            }
            Ok(prediction)
        })
        .collect()
}

struct Transform {
    coefficients: [f64; 3],
    upper: bool,
    lower: bool,
}

impl Transform {
    fn parse(params: &Value) -> Result<Self> {
        if params.get("knots").is_some_and(|v| !v.is_null()) {
            return Err(MetricError::new(
                "VMAF transform knot tables are outside polynomial mode",
            ));
        }
        let coefficient = |key, default| match params.get(key) {
            None => Ok(default),
            Some(value) => value
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| MetricError::new("VMAF transform coefficients must be finite")),
        };
        let flag = |key| {
            params[key]
                .as_bool()
                .unwrap_or(params[key].as_str() == Some("true"))
        };
        Ok(Self {
            coefficients: [
                coefficient("p0", 0.0)?,
                coefficient("p1", 1.0)?,
                coefficient("p2", 0.0)?,
            ],
            upper: flag("out_lte_in"),
            lower: flag("out_gte_in"),
        })
    }

    fn apply(&self, input: f64) -> f64 {
        let [p0, p1, p2] = self.coefficients;
        let output = p0 + p1 * input + p2 * input.powi(2);
        let output = if self.upper {
            output.min(input)
        } else {
            output
        };
        if self.lower {
            output.max(input)
        } else {
            output
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vmaf_applies_rbf_normalization_polynomial_and_clipping_in_order() {
        let model=serde_json::json!({"model_dict":{
            "model":"svm_type nu_svr\nkernel_type rbf\ngamma 1\nrho 0\ntotal_sv 1\nSV\n20 1:0\n",
            "feature_names":["feature"], "norm_type":"linear_rescale",
            "slopes":[2,2],"intercepts":[0,-1],"score_transform":{"p1":2,"out_gte_in":"true"},"score_clip":[0,15],
        }}).to_string();
        let output = vmaf_scores(&[vec![0.5], vec![1.0]], &model, true, true).unwrap();
        assert_eq!(output[0], 15.0);
        assert!((output[1] - 20.0 * (-1.0f64).exp()).abs() < 1e-12);
        assert!(vmaf_scores(&[vec![0.0, 1.0]], &model, true, true).is_err());
    }
}
