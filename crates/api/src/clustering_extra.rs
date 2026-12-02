use crate::{LabelEncoding, Options, Value};
use rustscore_core::clustering::extra;
use rustscore_core::{MetricError, Result};

type IndicatorMatrix = Vec<Vec<bool>>;

fn labels(value: &Value) -> Result<Vec<i64>> {
    LabelEncoding::new(&[value.array()?])?.vector(value)
}

fn indicators(value: &Value) -> Result<IndicatorMatrix> {
    value
        .array()?
        .iter()
        .map(|row| {
            row.array()?
                .iter()
                .map(|value| match value.integer()? {
                    0 => Ok(false),
                    1 => Ok(true),
                    _ => Err(MetricError::new(
                        "bicluster indicators must be Boolean or 0 and 1",
                    )),
                })
                .collect()
        })
        .collect()
}

fn biclusters(value: &Value) -> Result<(IndicatorMatrix, IndicatorMatrix)> {
    let [rows, columns] = value.array()? else {
        return Err(MetricError::new(
            "each bicluster set must contain row and column indicator matrices",
        ));
    };
    Ok((indicators(rows)?, indicators(columns)?))
}

pub fn supports_name(name: &str) -> bool {
    matches!(
        name,
        "dunn_index" | "cluster_accuracy" | "consensus_score" | "expected_mutual_information"
    )
}

pub fn evaluate(name: &str, x: &Value, y: &Value, options: &Options<'_>) -> Result<Value> {
    let score = match name {
        "dunn_index" => {
            let p = match options.get("p") {
                Value::Float(p) if p.is_infinite() => *p,
                _ => options.number("p", 2.0)?,
            };
            extra::dunn_index(&x.matrix()?, &labels(y)?, p)?
        }
        "cluster_accuracy" => match options.get("num_classes") {
            Value::Null => extra::cluster_accuracy(&labels(x)?, &labels(y)?, None)?,
            classes => {
                let numeric_labels = |value: &Value| {
                    value
                        .array()?
                        .iter()
                        .map(Value::integer)
                        .collect::<Result<Vec<_>>>()
                };
                extra::cluster_accuracy(
                    &numeric_labels(x)?,
                    &numeric_labels(y)?,
                    Some(classes.usize()?),
                )?
            }
        },
        "consensus_score" => {
            if options.text("similarity", "jaccard")? != "jaccard" {
                return Err(MetricError::new("consensus similarity must be jaccard"));
            }
            let (a_rows, a_columns) = biclusters(x)?;
            let (b_rows, b_columns) = biclusters(y)?;
            extra::consensus_score((&a_rows, &a_columns), (&b_rows, &b_columns))?
        }
        "expected_mutual_information" => {
            let counts = x
                .array()?
                .iter()
                .map(|row| {
                    row.array()?
                        .iter()
                        .map(Value::usize)
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?;
            let n_samples = match y {
                Value::Array(values) if values.len() == 1 => values[0].usize()?,
                scalar => scalar.usize()?,
            };
            extra::expected_mutual_information(&counts, n_samples)?
        }
        _ => {
            return Err(MetricError::new(format!(
                "unknown clustering metric: {name}"
            )))
        }
    };
    Ok(score.into())
}
