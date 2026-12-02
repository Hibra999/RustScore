use crate::{Options, Value};
use rustscore_core::detection::{BoundingBox, BoxOverlap};
use rustscore_core::detection_batch::{self, Detection};
use rustscore_core::{MetricError, Result};

pub fn supports_name(name: &str) -> bool {
    selection(name).is_some()
}

fn selection(name: &str) -> Option<(BoxOverlap, &'static str)> {
    Some(match name {
        "torchmetrics_intersection_over_union" => (BoxOverlap::IoU, "iou"),
        "torchmetrics_generalized_intersection_over_union" => (BoxOverlap::Generalized, "giou"),
        "torchmetrics_distance_intersection_over_union" => (BoxOverlap::Distance, "diou"),
        "torchmetrics_complete_intersection_over_union" => (BoxOverlap::Complete, "ciou"),
        _ => return None,
    })
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let (metric, key) =
        selection(name).ok_or_else(|| MetricError::new(format!("unknown box report: {name}")))?;
    let format = options.text("box_format", "xyxy")?;
    if !matches!(format, "xyxy" | "xywh" | "cxcywh") {
        return Err(MetricError::new(
            "box_format must be 'xyxy', 'xywh', or 'cxcywh'",
        ));
    }
    let actual = read_images(y_true, format)?;
    let predicted = read_images(y_pred, format)?;
    let threshold = match options.get("iou_threshold") {
        Value::Null => None,
        value => Some(value.number()?),
    };
    let class_metrics = options.boolean("class_metrics", false)?;
    let summary = detection_batch::score_boxes(
        &actual,
        &predicted,
        metric,
        detection_batch::Options {
            threshold,
            respect_labels: options.boolean("respect_labels", true)?,
            class_metrics,
        },
    )?;
    if !class_metrics {
        return Ok(summary.overall.into());
    }
    let names = std::iter::once(Value::Text(key.to_owned()))
        .chain(
            summary
                .per_class
                .iter()
                .map(|(label, _)| Value::Text(format!("{key}/cl_{label}"))),
        )
        .collect::<Vec<_>>();
    let scores = std::iter::once(summary.overall)
        .chain(summary.per_class.into_iter().map(|(_, score)| score))
        .collect::<Vec<_>>();
    Ok(Value::Array(vec![Value::Array(names), scores.into()]))
}

fn read_images(value: &Value, format: &str) -> Result<Vec<Vec<Detection>>> {
    value
        .array()?
        .iter()
        .map(|image| {
            image
                .array()?
                .iter()
                .map(|row| {
                    let [x, y, w, h, label] = row.array()? else {
                        return Err(MetricError::new(
                            "each box must have four coordinates and a class label",
                        ));
                    };
                    let (x, y, w, h) = (x.number()?, y.number()?, w.number()?, h.number()?);
                    let bounds = match format {
                        "xyxy" => [x, y, w, h],
                        "xywh" => [x, y, x + w, y + h],
                        "cxcywh" => [x - w * 0.5, y - h * 0.5, x + w * 0.5, y + h * 0.5],
                        _ => {
                            return Err(MetricError::new(
                                "box_format must be 'xyxy', 'xywh', or 'cxcywh'",
                            ))
                        }
                    };
                    Ok(Detection {
                        bounds: BoundingBox::new(bounds)?,
                        label: label.integer()?,
                    })
                })
                .collect()
        })
        .collect()
}
