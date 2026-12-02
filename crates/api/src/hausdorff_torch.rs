use crate::{Options, Value};
use rustscore_core::segmentation::hausdorff_torch::{self, Distance};
use rustscore_core::segmentation_batch::Mask;
use rustscore_core::{MetricError, Result};

pub fn evaluate(y_true: &Value, y_pred: &Value, options: &Options<'_>) -> Result<Value> {
    let reference = Tensor::read(y_true)?;
    let prediction = Tensor::read(y_pred)?;
    let (reference_channels, prediction_channels) = match options.text("input_format", "one-hot")? {
        "one-hot" => (true, true),
        "index" => (false, false),
        "mixed" if reference.shape.len() == prediction.shape.len() + 1 => (true, false),
        "mixed" if prediction.shape.len() == reference.shape.len() + 1 => (false, true),
        _ => {
            return Err(MetricError::new(
                "input_format must select one-hot, index or one array of each",
            ))
        }
    };
    let classes = options.get("num_classes").usize()?;
    let (samples, shape) = reference.axes(reference_channels, classes)?;
    let (predicted_samples, predicted_shape) = prediction.axes(prediction_channels, classes)?;
    if samples != predicted_samples || shape != predicted_shape {
        return Err(MetricError::new(
            "Hausdorff mask batch and spatial shapes must match",
        ));
    }
    let spatial = shape.iter().product();
    let (actual, actual_channels) = reference.mask(reference_channels, classes, spatial)?;
    let (estimated, estimated_channels) = prediction.mask(prediction_channels, classes, spatial)?;
    let mask = |values, channels| {
        if channels {
            Mask::Channels(values)
        } else {
            Mask::Index(values)
        }
    };
    let spacing = match options.get("spacing") {
        Value::Null => None,
        value => Some(value.numbers()?),
    };
    let settings = hausdorff_torch::Options {
        include_background: options.boolean("include_background", false)?,
        distance: match options.text("distance_metric", "euclidean")? {
            "euclidean" => Distance::Euclidean,
            "chessboard" => Distance::Chessboard,
            "taxicab" => Distance::Taxicab,
            _ => {
                return Err(MetricError::new(
                    "distance_metric must be euclidean, chessboard or taxicab",
                ))
            }
        },
        spacing: spacing.as_deref(),
        directed: options.boolean("directed", false)?,
    };
    hausdorff_torch::hausdorff_distance(
        mask(&actual, actual_channels),
        mask(&estimated, estimated_channels),
        samples,
        classes,
        shape,
        settings,
    )
    .map(Value::from)
}

struct Tensor<'a> {
    shape: Vec<usize>,
    values: Vec<&'a Value>,
}

impl<'a> Tensor<'a> {
    fn read(value: &'a Value) -> Result<Self> {
        let mut shape = Vec::new();
        let mut first = value;
        while let Value::Array(items) = first {
            shape.push(items.len());
            if shape.len() > 5 {
                return Err(MetricError::new("Hausdorff arrays have at most five axes"));
            }
            first = items
                .first()
                .ok_or_else(|| MetricError::new("Hausdorff mask axes cannot be empty"))?;
        }
        let mut values = Vec::new();
        Self::flatten(value, &shape, &mut values)?;
        Ok(Self { shape, values })
    }

    fn flatten(value: &'a Value, shape: &[usize], values: &mut Vec<&'a Value>) -> Result<()> {
        if let Some((&size, tail)) = shape.split_first() {
            let items = value.array()?;
            if items.len() != size {
                return Err(MetricError::new(
                    "Hausdorff masks must be rectangular arrays",
                ));
            }
            for item in items {
                Self::flatten(item, tail, values)?;
            }
        } else {
            values.push(value);
        }
        Ok(())
    }

    fn axes(&self, channels: bool, classes: usize) -> Result<(usize, &[usize])> {
        match self.shape.as_slice() {
            [samples, count, spatial @ ..]
                if channels && *count == classes && (2..=3).contains(&spatial.len()) =>
            {
                Ok((*samples, spatial))
            }
            [samples, spatial @ ..] if !channels && (2..=3).contains(&spatial.len()) => {
                Ok((*samples, spatial))
            }
            _ => Err(MetricError::new(
                "Hausdorff masks need a batch axis, optional class axis and 2D or 3D spatial axes",
            )),
        }
    }

    fn mask(&self, channels: bool, classes: usize, spatial: usize) -> Result<(Vec<i64>, bool)> {
        if !channels
            || !self
                .values
                .iter()
                .any(|value| matches!(value, Value::Float(_)))
        {
            let indices = self
                .values
                .iter()
                .map(|value| value.integer())
                .collect::<Result<_>>()?;
            return Ok((indices, channels));
        }
        let logits: Vec<_> = self
            .values
            .iter()
            .map(|value| match value {
                Value::Bool(value) => Ok(f64::from(u8::from(*value))),
                value => value.number(),
            })
            .collect::<Result<_>>()?;
        let mut labels = Vec::with_capacity(logits.len() / classes);
        for sample in logits.chunks_exact(classes * spatial) {
            for index in 0..spatial {
                let mut label = 0;
                let mut best = sample[index];
                for class in 1..classes {
                    let candidate = sample[class * spatial + index];
                    if candidate > best {
                        best = candidate;
                        label = class;
                    }
                }
                labels.push(label as i64);
            }
        }
        Ok((labels, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mixed_logits_and_returns_per_class_scores() {
        let mut truth = vec![vec![0_i64; 5]; 5];
        truth[1][1] = 1;
        let mut background = vec![vec![1.25; 5]; 5];
        let mut foreground = vec![vec![-0.25; 5]; 5];
        for (r, c) in [(1, 1), (3, 4)] {
            background[r][c] = -0.25;
            foreground[r][c] = 1.25;
        }
        let options = [
            ("num_classes".to_string(), 2_i64.into()),
            ("input_format".to_string(), Value::Text("mixed".to_string())),
            ("include_background".to_string(), Value::Bool(true)),
        ];
        let value = evaluate(
            &vec![truth].into(),
            &vec![vec![background, foreground]].into(),
            &Options(&options),
        )
        .unwrap();
        let (shape, values) = value.numeric_array().unwrap();
        assert_eq!(shape, [1, 2]);
        assert_eq!(values[0], 1.0);
        assert!((values[1] - 3.605551242828369).abs() < 2e-7);
    }
}
