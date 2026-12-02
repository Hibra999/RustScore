use crate::{Options, Value};
use rustscore_core::segmentation::{self, SegmentationMetric};
use rustscore_core::{MetricError, Result};

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    if matches!(name, "mean_iou" | "generalized_dice_score") {
        return class_overlap(name, y_true, y_pred, options);
    }
    let metric = match name {
        "dice_score" => SegmentationMetric::Dice,
        "iou_score" => SegmentationMetric::IoU,
        "sensitivity" => SegmentationMetric::Sensitivity,
        "specificity" => SegmentationMetric::Specificity,
        "precision" | "segmentation_precision" => SegmentationMetric::Precision,
        "hausdorff_distance" => SegmentationMetric::Hausdorff,
        "average_symmetric_surface_distance" | "assd" => {
            SegmentationMetric::AverageSymmetricSurfaceDistance
        }
        _ => {
            return Err(MetricError::new(format!(
                "unknown segmentation metric: {name}"
            )))
        }
    };
    let binary = options.boolean("is_binary", false)?;
    let multiclass = options.boolean("is_multiclass", false)?;
    let probabilistic = options.boolean("is_probabilistic", false)?;
    if multiclass && (binary || probabilistic) {
        return Err(MetricError::new(
            "multiclass mode requires discrete class masks",
        ));
    }
    let (shape, truth) = mask(y_true)?;
    let (prediction_shape, prediction) = if probabilistic {
        let (shape, probabilities) = y_pred.numeric_array()?;
        let labels =
            segmentation::threshold_mask(&probabilities, options.number("threshold", 0.5)?)?;
        (shape, labels)
    } else {
        mask(y_pred)?
    };
    if shape != prediction_shape {
        return Err(MetricError::new(
            "reference and predicted masks must have the same shape",
        ));
    }
    if (binary || probabilistic)
        && truth
            .iter()
            .chain(&prediction)
            .any(|&x| !(0..=1).contains(&x))
    {
        return Err(MetricError::new("binary masks must use labels 0 and 1"));
    }

    let spacing = match options.get("spacing") {
        Value::Null => None,
        value => Some(value.numbers()?),
    };
    let score_label = |label| match metric {
        SegmentationMetric::Hausdorff => match options.get("percentile") {
            Value::Null => segmentation::hausdorff_distance(
                &truth,
                &prediction,
                &shape,
                label,
                spacing.as_deref(),
            ),
            value => segmentation::hausdorff_percentile(
                &truth,
                &prediction,
                &shape,
                label,
                spacing.as_deref(),
                value.number()?,
            ),
        },
        SegmentationMetric::AverageSymmetricSurfaceDistance => {
            segmentation::average_symmetric_surface_distance(
                &truth,
                &prediction,
                &shape,
                label,
                spacing.as_deref(),
            )
        }
        _ => segmentation::overlap_score(
            metric,
            &truth,
            &prediction,
            &shape,
            label,
            options.number("smooth", 1e-6)?,
        ),
    };
    if !multiclass {
        let label = match options.get("label") {
            Value::Null => 1,
            value => value.integer()?,
        };
        return score_label(label).map(Value::from);
    }

    let class_count = options
        .get("n_classes")
        .integer()
        .map_err(|_| MetricError::new("multiclass mode requires integer n_classes"))?;
    let first = i64::from(options.boolean("ignore_background", false)?);
    if class_count <= first
        || truth
            .iter()
            .chain(&prediction)
            .any(|&label| !(0..class_count).contains(&label))
    {
        return Err(MetricError::new(
            "multiclass masks must use labels in [0, n_classes) and select at least one class",
        ));
    }
    let scores = (first..class_count).map(score_label);
    match options.text("average", "macro")? {
        "macro" => Ok(Value::from(
            scores.sum::<Result<f64>>()? / (class_count - first) as f64,
        )),
        "none" => scores.collect::<Result<Vec<f64>>>().map(Value::from),
        _ => Err(MetricError::new("average must be 'macro' or 'none'")),
    }
}

fn class_overlap(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let (shape, truth) = mask(y_true)?;
    let (prediction_shape, prediction) = mask(y_pred)?;
    if shape != prediction_shape {
        return Err(MetricError::new(
            "reference and predicted masks must have the same shape",
        ));
    }
    let ignore = match options.get("ignore_index") {
        Value::Null => None,
        value => Some(value.integer()?),
    };
    let overlap = segmentation::ClassOverlap::new(
        &truth,
        &prediction,
        &shape,
        options.get("n_classes").integer()?,
        options.boolean("include_background", true)?,
        ignore,
    )?;
    if name == "mean_iou" {
        return if options.boolean("per_class", false)? {
            overlap.class_iou().map(Value::from)
        } else {
            Ok(overlap.mean_iou().into())
        };
    }
    let power = match options.text("weight_type", "square")? {
        "linear" => 0,
        "simple" => 1,
        "square" => 2,
        _ => {
            return Err(MetricError::new(
                "weight_type must be 'linear', 'simple', or 'square'",
            ))
        }
    };
    overlap.generalized_dice(power).map(Value::from)
}

fn mask(value: &Value) -> Result<(Vec<usize>, Vec<i64>)> {
    let mut shape = Vec::new();
    let mut first = value;
    while let Value::Array(values) = first {
        shape.push(values.len());
        if shape.len() > 3 {
            return Err(MetricError::new("masks must have two or three dimensions"));
        }
        first = values
            .first()
            .ok_or_else(|| MetricError::new("mask axes cannot be empty"))?;
    }
    let mut data = Vec::new();
    append_labels(value, &shape, &mut data)?;
    Ok((shape, data))
}

fn append_labels(value: &Value, shape: &[usize], data: &mut Vec<i64>) -> Result<()> {
    if let Some((&size, tail)) = shape.split_first() {
        let items = value.array()?;
        if items.len() != size {
            return Err(MetricError::new(
                "all rows of a mask must have the same shape",
            ));
        }
        for item in items {
            append_labels(item, tail, data)?;
        }
    } else {
        data.push(value.integer()?);
    }
    Ok(())
}
