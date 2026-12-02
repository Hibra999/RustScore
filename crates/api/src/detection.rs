use crate::{Options, Value};
use rustscore_core::detection::{self, BoundingBox, BoxOverlap};
use rustscore_core::{MetricError, Result};

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    if name == "mean_average_precision" {
        return crate::coco::evaluate(y_true, y_pred, options);
    }
    if matches!(name, "panoptic_quality" | "modified_panoptic_quality") {
        return crate::panoptic::evaluate(name, y_true, y_pred, options);
    }
    let metric = match name {
        "intersection_over_union" => BoxOverlap::IoU,
        "generalized_intersection_over_union" => BoxOverlap::Generalized,
        "distance_intersection_over_union" => BoxOverlap::Distance,
        "complete_intersection_over_union" => BoxOverlap::Complete,
        _ => {
            return Err(MetricError::new(format!(
                "unknown detection metric: {name}"
            )))
        }
    };
    let reference = boxes(y_true)?;
    let predictions = boxes(y_pred)?;
    let overlap = |(&actual, &predicted)| detection::box_overlap(actual, predicted, metric);
    if options.boolean("pairwise", false)? {
        return Ok(reference
            .iter()
            .map(|actual| {
                predictions
                    .iter()
                    .map(|predicted| overlap((actual, predicted)))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
            .into());
    }
    if reference.len() != predictions.len() {
        return Err(MetricError::new(
            "aligned box collections must have the same length",
        ));
    }
    let scores = reference.iter().zip(&predictions).map(overlap);
    match options.text("reduction", "mean")? {
        "mean" => Ok((scores.sum::<f64>() / reference.len() as f64).into()),
        "none" => Ok(scores.collect::<Vec<_>>().into()),
        _ => Err(MetricError::new("reduction must be 'mean' or 'none'")),
    }
}

fn boxes(value: &Value) -> Result<Vec<BoundingBox>> {
    let items = value.array()?;
    match items.first() {
        None => Err(MetricError::new("at least one box is required")),
        Some(Value::Array(_)) => items.iter().map(parse_box).collect(),
        _ => Ok(vec![parse_box(value)?]),
    }
}

fn parse_box(value: &Value) -> Result<BoundingBox> {
    let coordinates = value.numbers()?;
    BoundingBox::new(
        coordinates
            .try_into()
            .map_err(|_| MetricError::new("a box must have four xyxy coordinates"))?,
    )
}
