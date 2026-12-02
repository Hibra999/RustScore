use crate::{Options, Value};
use rustscore_core::coco::{self, Annotation, Average, Detection, MapOptions};
use rustscore_core::detection::BoundingBox;
use rustscore_core::{MetricError, Result};

fn annotation(image: &Value, category: &Value, coordinates: &[Value]) -> Result<Annotation> {
    let [x_min, y_min, x_max, y_max] = coordinates else {
        return Err(MetricError::new(
            "detection boxes must have four xyxy coordinates",
        ));
    };
    Ok(Annotation {
        image: image.integer()?,
        category: category.integer()?,
        bounds: BoundingBox::new([
            x_min.number()?,
            y_min.number()?,
            x_max.number()?,
            y_max.number()?,
        ])?,
    })
}

fn optional_numbers(value: &Value) -> Result<Option<Vec<f64>>> {
    match value {
        Value::Null => Ok(None),
        value => value.numbers().map(Some),
    }
}

pub fn evaluate(y_true: &Value, y_pred: &Value, options: &Options<'_>) -> Result<Value> {
    let truth = y_true
        .array()?
        .iter()
        .map(|row| {
            let [image, category, coordinates @ ..] = row.array()? else {
                return Err(MetricError::new(
                    "ground truth rows require image ID, class ID and xyxy coordinates",
                ));
            };
            annotation(image, category, coordinates)
        })
        .collect::<Result<Vec<_>>>()?;
    let predictions = y_pred.array()?.iter().map(|row| {
        let [image, category, score, coordinates @ ..] = row.array()? else {
            return Err(MetricError::new("prediction rows require image ID, class ID, confidence score and xyxy coordinates"));
        };
        Ok(Detection { annotation: annotation(image, category, coordinates)?, score: score.number()? })
    }).collect::<Result<Vec<_>>>()?;
    let iou_thresholds = optional_numbers(options.get("iou_thresholds"))?;
    let rec_thresholds = optional_numbers(options.get("rec_thresholds"))?;
    let average = match options.text("average", "macro")? {
        "macro" => Average::Macro,
        "micro" => Average::Micro,
        _ => return Err(MetricError::new("average must be macro or micro")),
    };
    Ok(coco::mean_average_precision(
        &truth,
        &predictions,
        MapOptions {
            iou_thresholds: iou_thresholds.as_deref(),
            rec_thresholds: rec_thresholds.as_deref(),
            max_detections: options.usize("max_detections", 100)?,
            average,
        },
    )?
    .into())
}
