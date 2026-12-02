use crate::{Options, Value};
use rustscore_core::segmentation_batch::{Average, DiceWeight, Mask, Overlap};
use rustscore_core::{MetricError, Result};

pub fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "torchmetrics_dice_score" | "torchmetrics_generalized_dice_score" | "torchmetrics_mean_iou"
    )
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let (mut a_shape, reference) = tensor(y_true)?;
    let (mut b_shape, prediction) = tensor(y_pred)?;
    let iou = name == "torchmetrics_mean_iou";
    let (a_channels, b_channels) = match options.text("input_format", "one-hot")? {
        "one-hot" => (true, true),
        "index" => (false, false),
        "mixed" if a_shape.len() + 1 == b_shape.len() => (false, true),
        "mixed" if b_shape.len() + 1 == a_shape.len() => (true, false),
        _ => {
            return Err(MetricError::new(
                "mixed masks require one additional class axis",
            ))
        }
    };
    if iou && !a_channels && !b_channels {
        if a_shape.len() == 1 {
            a_shape.insert(0, 1);
        }
        if b_shape.len() == 1 {
            b_shape.insert(0, 1);
        }
        if a_shape.len() == 2 {
            a_shape.insert(0, 1);
        }
        if b_shape.len() == 2 {
            b_shape.insert(0, 1);
        }
    }
    let split = |shape: Vec<usize>, channels: bool| -> Result<(usize, Vec<usize>, Option<usize>)> {
        match (channels, shape.as_slice()) {
            (true, [samples, classes, spatial @ ..]) if !spatial.is_empty() => {
                Ok((*samples, spatial.to_vec(), Some(*classes)))
            }
            (false, [samples, spatial @ ..]) if !spatial.is_empty() => {
                Ok((*samples, spatial.to_vec(), None))
            }
            _ => Err(MetricError::new(
                "masks need a batch axis and nonempty spatial dimensions",
            )),
        }
    };
    let (samples, spatial, a_classes) = split(a_shape, a_channels)?;
    let (estimated_samples, estimated_spatial, b_classes) = split(b_shape, b_channels)?;
    let classes = match options.get("num_classes") {
        Value::Null => a_classes
            .or(b_classes)
            .ok_or_else(|| MetricError::new("index masks need num_classes"))?,
        value => value.usize()?,
    };
    if samples != estimated_samples
        || spatial != estimated_spatial
        || [a_classes, b_classes]
            .into_iter()
            .flatten()
            .any(|n| n != classes)
    {
        return Err(MetricError::new(
            "segmentation inputs must have matching sample, spatial and class axes",
        ));
    }
    let overlap = Overlap::new(
        if a_channels {
            Mask::Channels(&reference)
        } else {
            Mask::Index(&reference)
        },
        if b_channels {
            Mask::Channels(&prediction)
        } else {
            Mask::Index(&prediction)
        },
        samples,
        classes,
        spatial.into_iter().product(),
        options.boolean("include_background", true)?,
    )?;
    let (scores, per_class) = match name {
        "torchmetrics_dice_score" => {
            let average = match options.get("average") {
                Value::Null => Average::None,
                value => match value.text()? {
                    "micro" => Average::Micro,
                    "macro" => Average::Macro,
                    "weighted" => Average::Weighted,
                    "none" => Average::None,
                    _ => {
                        return Err(MetricError::new(
                            "average must be 'micro', 'macro', 'weighted', or 'none'",
                        ))
                    }
                },
            };
            let global = match options.text("aggregation_level", "samplewise")? {
                "samplewise" => false,
                "global" => true,
                _ => {
                    return Err(MetricError::new(
                        "aggregation_level must be 'samplewise' or 'global'",
                    ))
                }
            };
            (
                overlap.dice(average, global),
                matches!(average, Average::None),
            )
        }
        "torchmetrics_generalized_dice_score" => {
            let weights = match options.text("weight_type", "square")? {
                "linear" => DiceWeight::Linear,
                "simple" => DiceWeight::Simple,
                "square" => DiceWeight::Square,
                _ => {
                    return Err(MetricError::new(
                        "weight_type must be 'linear', 'simple', or 'square'",
                    ))
                }
            };
            let per_class = options.boolean("per_class", false)?;
            (overlap.generalized_dice(weights, per_class), per_class)
        }
        _ => {
            let per_class = options.boolean("per_class", false)?;
            (overlap.mean_iou(per_class), per_class)
        }
    };
    if per_class {
        Ok(scores.into())
    } else {
        Ok(scores
            .into_iter()
            .map(|row| row[0])
            .collect::<Vec<_>>()
            .into())
    }
}

fn tensor(value: &Value) -> Result<(Vec<usize>, Vec<i64>)> {
    let mut dims = Vec::new();
    let mut cursor = value;
    while let Value::Array(row) = cursor {
        dims.push(row.len());
        cursor = row
            .first()
            .ok_or_else(|| MetricError::new("mask axes cannot be empty"))?;
    }
    let mut values = Vec::new();
    flatten(value, &dims, &mut values)?;
    Ok((dims, values))
}

fn flatten(value: &Value, shape: &[usize], output: &mut Vec<i64>) -> Result<()> {
    if let Some((&len, tail)) = shape.split_first() {
        let row = value.array()?;
        if row.len() != len {
            return Err(MetricError::new("mask arrays must be rectangular"));
        }
        for item in row {
            flatten(item, tail, output)?;
        }
    } else {
        output.push(value.integer()?);
    }
    Ok(())
}
