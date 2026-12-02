use crate::{Options, Value};
use rustscore_core::{video, vmaf, MetricError, Result};

pub fn evaluate(frame_features: &Value, options: &Options<'_>) -> Result<Value> {
    let scores = vmaf::vmaf_scores(
        &frame_features.matrix()?,
        options.get("model_json").text()?,
        options.boolean("enable_transform", false)?,
        options.boolean("enable_clip", true)?,
    )?;
    match options.text("reduction", "mean")? {
        "mean" => video::vmaf_mean(&scores).map(Value::from),
        "none" => Ok(scores.into()),
        _ => Err(MetricError::new("reduction must be 'mean' or 'none'")),
    }
}
