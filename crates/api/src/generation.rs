use crate::{Options, Value};
use rustscore_core::generation::{self, PerplexityPooling};
use rustscore_core::{MetricError, Result};

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    match name {
        "pass_at_k" => {
            let counts = |value: &Value| {
                value
                    .array()?
                    .iter()
                    .map(Value::usize)
                    .collect::<Result<Vec<_>>>()
            };
            generation::pass_at_k(
                &counts(y_true)?,
                &counts(y_pred)?,
                options.get("k").usize()?,
            )
            .map(Value::from)
        }
        "distinct_n" => {
            let texts = y_true
                .array()?
                .iter()
                .map(Value::text)
                .collect::<Result<Vec<_>>>()?;
            generation::distinct_n(&texts, options.usize("n", 2)?).map(Value::from)
        }
        "perplexity" => perplexity(y_true, y_pred, options),
        "clip_score_from_embeddings" => {
            generation::clip_score(&y_true.matrix()?, &y_pred.matrix()?).map(Value::from)
        }
        "clip_iqa_from_embeddings" => {
            generation::clip_image_quality(&y_true.matrix()?, &y_pred.matrix()?).map(Value::from)
        }
        "lip_vertex_error" => {
            let (shape, reference) = y_true.numeric_array()?;
            let (prediction_shape, prediction) = y_pred.numeric_array()?;
            let [_, vertices, 3] = shape[..] else {
                return Err(MetricError::new(
                    "mesh arrays must use (frames, vertices, 3)",
                ));
            };
            if prediction_shape.len() != 3 || prediction_shape[1..] != shape[1..] {
                return Err(MetricError::new(
                    "mesh arrays must share a vertex count and XYZ order",
                ));
            }
            let indices = options
                .get("mouth_map")
                .array()?
                .iter()
                .map(Value::usize)
                .collect::<Result<Vec<_>>>()?;
            generation::lip_vertex_error(&reference, &prediction, vertices, &indices)
                .map(Value::from)
        }
        "bertscore_from_embeddings" => {
            let weights = |key| match options.get(key) {
                Value::Null => Ok(None),
                value => value.numbers().map(Some),
            };
            generation::bertscore(
                &y_true.matrix()?,
                &y_pred.matrix()?,
                weights("reference_weights")?.as_deref(),
                weights("prediction_weights")?.as_deref(),
            )
            .map(|values| values.to_vec().into())
        }
        _ => Err(MetricError::new(format!(
            "unknown generation metric: {name}"
        ))),
    }
}

fn perplexity(y_true: &Value, y_pred: &Value, options: &Options<'_>) -> Result<Value> {
    let (shape, logits) = y_pred.numeric_array()?;
    let flatten =
        |row: &Value| -> Result<Vec<i64>> { row.array()?.iter().map(Value::integer).collect() };
    let shape_error = || MetricError::new("each target sequence needs a matching logits matrix");
    let (targets, times, classes) = match shape.as_slice() {
        [times, classes] => {
            let row = flatten(y_true)?;
            if row.len() != *times {
                return Err(shape_error());
            }
            (row, *times, *classes)
        }
        [batch, times, classes] => {
            let rows = y_true.array()?;
            if rows.len() != *batch {
                return Err(shape_error());
            }
            let mut output = Vec::with_capacity(batch * times);
            for row in rows {
                let row = flatten(row)?;
                if row.len() != *times {
                    return Err(shape_error());
                }
                output.extend(row);
            }
            (output, *times, *classes)
        }
        _ => return Err(shape_error()),
    };
    let pooling = match options.text("pooling", "token")? {
        "token" => PerplexityPooling::Token,
        "sequence" => PerplexityPooling::Sequence,
        "none" => PerplexityPooling::None,
        _ => {
            return Err(MetricError::new(
                "pooling must be 'token', 'sequence', or 'none'",
            ))
        }
    };
    let ignore_index = match options.get("ignore_index") {
        Value::Null => None,
        value => Some(value.integer()?),
    };
    let scores = generation::perplexity(&targets, &logits, times, classes, ignore_index, pooling)?;
    Ok(if matches!(pooling, PerplexityPooling::None) {
        scores.into()
    } else {
        scores[0].into()
    })
}
