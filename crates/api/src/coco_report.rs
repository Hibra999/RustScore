use crate::{Options, Value};
use rustscore_core::coco::{
    default_iou_grid, default_recall_grid,
    report::{self, Prediction, Reference, Region},
};
use rustscore_core::{MetricError, Result};

#[derive(Clone, Copy)]
enum Geometry {
    Xyxy,
    Xywh,
    Cxcywh,
    Mask,
}

impl Geometry {
    fn region(self, value: &Value) -> Result<Region> {
        if matches!(self, Self::Mask) {
            let rows = value.array()?;
            let height = rows.len();
            let width = rows
                .first()
                .map(Value::array)
                .transpose()?
                .map_or(0, <[_]>::len);
            let length = height
                .checked_mul(width)
                .ok_or_else(|| MetricError::new("instance mask is too large"))?;
            let mut pixels = Vec::with_capacity(length);
            for row in rows {
                let row = row.array()?;
                if row.len() != width {
                    return Err(MetricError::new("instance masks must be rectangular"));
                }
                for pixel in row {
                    pixels.push(match pixel.integer()? {
                        0 => false,
                        1 => true,
                        _ => return Err(MetricError::new("instance masks must be binary")),
                    });
                }
            }
            return Ok(Region::Mask {
                height,
                width,
                pixels,
            });
        }
        let [a, b, c, d] = value.array()? else {
            return Err(MetricError::new("a detection box needs four coordinates"));
        };
        let (a, b, c, d) = (a.number()?, b.number()?, c.number()?, d.number()?);
        let bounds = match self {
            Self::Xyxy => [a, b, c, d],
            Self::Xywh => [a, b, a + c, b + d],
            Self::Cxcywh => [a - c * 0.5, b - d * 0.5, a + c * 0.5, b + d * 0.5],
            Self::Mask => unreachable!("masks use separate rows"),
        };
        Ok(Region::Bounds(bounds))
    }
}

fn image_list<T>(
    source: &Value,
    read_record: impl Fn(&[Value]) -> Result<T>,
) -> Result<Vec<Vec<T>>> {
    source
        .array()?
        .iter()
        .map(|image| {
            image
                .array()?
                .iter()
                .map(|row| read_record(row.array()?))
                .collect()
        })
        .collect()
}

pub fn evaluate(y_true: &Value, y_pred: &Value, options: &Options<'_>) -> Result<Value> {
    let geometry = match options.text("iou_type", "bbox")? {
        "segm" => Geometry::Mask,
        "bbox" => match options.text("box_format", "xyxy")? {
            "xyxy" => Geometry::Xyxy,
            "xywh" => Geometry::Xywh,
            "cxcywh" => Geometry::Cxcywh,
            _ => return Err(MetricError::new("box_format must be xyxy, xywh, or cxcywh")),
        },
        _ => return Err(MetricError::new("iou_type must be bbox or segm")),
    };
    let reference = image_list(y_true, |row| {
        let [region, label, rest @ ..] = row else {
            return Err(MetricError::new(
                "reference records need region and label with optional crowd flag and area",
            ));
        };
        let (crowd, report_area) = match rest {
            [] => (false, None),
            [crowd] => (crowd.boolean()?, None),
            [crowd, area] => (crowd.boolean()?, Some(area.number()?)),
            _ => {
                return Err(MetricError::new(
                    "reference records contain at most four fields",
                ))
            }
        };
        Ok(Reference {
            region: geometry.region(region)?,
            label: label.integer()?,
            crowd,
            report_area,
        })
    })?;
    let prediction = image_list(y_pred, |row| {
        let [region, label, score] = row else {
            return Err(MetricError::new(
                "prediction records need region, label and score",
            ));
        };
        Ok(Prediction {
            region: geometry.region(region)?,
            label: label.integer()?,
            score: score.number()?,
        })
    })?;
    let default_iou = default_iou_grid();
    let default_recall = default_recall_grid();
    let threshold = |key, default: &[f64]| match options.get(key) {
        Value::Null => Ok(default.to_vec()),
        value => value.numbers(),
    };
    let thresholds = threshold("iou_thresholds", &default_iou)?;
    let recall_grid = threshold("rec_thresholds", &default_recall)?;
    let max_detections = match options.get("max_detection_thresholds") {
        Value::Null => [1, 10, 100],
        value => {
            let [a, b, c] = value.array()? else {
                return Err(MetricError::new(
                    "max_detection_thresholds needs three limits",
                ));
            };
            [a.usize()?, b.usize()?, c.usize()?]
        }
    };
    let micro = match options.text("average", "macro")? {
        "macro" => false,
        "micro" => true,
        _ => return Err(MetricError::new("average must be macro or micro")),
    };
    let result = report::report(
        &reference,
        &prediction,
        &report::Options {
            thresholds: &thresholds,
            recall_grid: &recall_grid,
            max_detections,
            micro,
            class_metrics: options.boolean("class_metrics", false)?,
        },
    )?;
    let [a, b, c] = max_detections;
    let mut names = [
        "map",
        "map_50",
        "map_75",
        "map_small",
        "map_medium",
        "map_large",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect::<Vec<_>>();
    names.extend([format!("mar_{a}"), format!("mar_{b}"), format!("mar_{c}")]);
    names.extend(
        ["mar_small", "mar_medium", "mar_large", "map_per_class"]
            .into_iter()
            .map(str::to_owned),
    );
    names.push(format!("mar_{c}_per_class"));
    names.push("classes".to_owned());
    let mut scores = result
        .summary
        .into_iter()
        .map(Value::from)
        .collect::<Vec<_>>();
    scores.extend([
        result.class_precision.into(),
        result.class_recall.into(),
        Value::Array(result.labels.into_iter().map(Value::Integer).collect()),
    ]);
    Ok(Value::Array(vec![
        Value::Array(names.into_iter().map(Value::Text).collect()),
        Value::Array(scores),
    ]))
}
