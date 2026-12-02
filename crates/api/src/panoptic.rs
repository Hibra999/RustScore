use crate::{Options, Value};
use rustscore_core::panoptic::{self, Pixel, Quality};
use rustscore_core::{MetricError, Result};

fn spatial_dimensions(value: &Value, pixels: &mut Vec<Pixel>) -> Result<Vec<usize>> {
    let items = value.array()?;
    if let [category, instance] = items {
        if !items.iter().any(|item| matches!(item, Value::Array(_))) {
            pixels.push([category.integer()?, instance.integer()?]);
            return Ok(vec![2]);
        }
    }
    let (first, remaining) = items
        .split_first()
        .ok_or_else(|| MetricError::new("panoptic image axes must be nonempty"))?;
    let dimensions = spatial_dimensions(first, pixels)?;
    for row in remaining {
        if spatial_dimensions(row, pixels)? != dimensions {
            return Err(MetricError::new(
                "panoptic image arrays must be rectangular",
            ));
        }
    }
    let mut result = Vec::with_capacity(dimensions.len() + 1);
    result.push(items.len());
    result.extend(dimensions);
    Ok(result)
}

fn batch(value: &Value) -> Result<(Vec<usize>, Vec<Vec<Pixel>>)> {
    let mut images = Vec::new();
    let mut common_dimensions = None;
    for row in value.array()? {
        let mut pixels = Vec::new();
        let dimensions = spatial_dimensions(row, &mut pixels)?;
        if dimensions.len() < 2 {
            return Err(MetricError::new(
                "panoptic arrays require shape (batch, spatial..., 2)",
            ));
        }
        if common_dimensions
            .as_ref()
            .is_some_and(|common| common != &dimensions)
        {
            return Err(MetricError::new(
                "panoptic images in a batch must have the same dimensions",
            ));
        }
        common_dimensions = Some(dimensions);
        images.push(pixels);
    }
    let dimensions =
        common_dimensions.ok_or_else(|| MetricError::new("panoptic batches must be nonempty"))?;
    Ok((dimensions, images))
}

fn categories(value: &Value) -> Result<Vec<i64>> {
    match value {
        Value::Null => Ok(Vec::new()),
        value => value.array()?.iter().map(Value::integer).collect(),
    }
}

fn quality_row(quality: Quality) -> Vec<f64> {
    vec![quality.pq, quality.sq, quality.rq]
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let (truth_shape, truth) = batch(y_true)?;
    let (prediction_shape, predicted) = batch(y_pred)?;
    if truth_shape != prediction_shape {
        return Err(MetricError::new(
            "panoptic truth and prediction spatial dimensions must match",
        ));
    }
    let things = categories(options.get("things"))?;
    let stuffs = categories(options.get("stuffs"))?;
    let allow_unknown = options.boolean("allow_unknown_preds_category", false)?;
    if name == "modified_panoptic_quality" {
        return Ok(panoptic::modified_panoptic_quality(
            &truth,
            &predicted,
            &things,
            &stuffs,
            allow_unknown,
        )?
        .into());
    }
    let report = panoptic::panoptic_quality(&truth, &predicted, &things, &stuffs, allow_unknown)?;
    let per_class = options.boolean("return_per_class", false)?;
    let components = options.boolean("return_sq_and_rq", false)?;
    Ok(match (per_class, components) {
        (false, false) => report.mean.pq.into(),
        (false, true) => quality_row(report.mean).into(),
        (true, false) => vec![report
            .per_class
            .into_iter()
            .map(|row| row.pq)
            .collect::<Vec<_>>()]
        .into(),
        (true, true) => report
            .per_class
            .into_iter()
            .map(quality_row)
            .collect::<Vec<_>>()
            .into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatially_nested_images_preserve_class_order_and_report_shape() {
        let frame = Value::from(vec![vec![vec![vec![7_i64, 2], vec![1, 0]]]]);
        let options = [
            ("things".into(), vec![7_i64].into()),
            ("stuffs".into(), vec![1_i64, 8].into()),
            ("return_per_class".into(), Value::Bool(true)),
            ("return_sq_and_rq".into(), Value::Bool(true)),
        ];
        let expected = Value::from(vec![vec![1.0; 3], vec![1.0; 3], vec![0.0; 3]]);
        assert_eq!(
            evaluate("panoptic_quality", &frame, &frame, &Options(&options)).unwrap(),
            expected
        );
        let flattened = Value::from(vec![vec![vec![7_i64, 2], vec![1, 0]]]);
        assert!(evaluate("panoptic_quality", &frame, &flattened, &Options(&options)).is_err());
    }
}
