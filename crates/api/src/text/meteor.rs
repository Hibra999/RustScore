use crate::{Options, Value};
use rustscore_core::text::meteor;
use rustscore_core::{MetricError, Result};

fn tokens(value: &Value) -> Result<Vec<&str>> {
    value.array()?.iter().map(Value::text).collect()
}

fn pairs(value: &Value) -> Result<Vec<(&str, &str)>> {
    match value {
        Value::Null => Ok(Vec::new()),
        value => value
            .array()?
            .iter()
            .map(|row| {
                let [left, right] = row.array()? else {
                    return Err(MetricError::new(
                        "each lexical mapping must be a pair of tokens",
                    ));
                };
                Ok((left.text()?, right.text()?))
            })
            .collect(),
    }
}

pub(super) fn evaluate(
    references: &Value,
    prediction: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let prediction = prediction
        .array()?
        .iter()
        .map(tokens)
        .collect::<Result<Vec<_>>>()?;
    let references = references
        .array()?
        .iter()
        .map(|row| {
            if matches!(row.array()?.first(), Some(Value::Array(_))) {
                row.array()?.iter().map(tokens).collect::<Result<Vec<_>>>()
            } else {
                Ok(vec![tokens(row)?])
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let stem_pairs = pairs(options.get("stem_pairs"))?;
    let synonym_pairs = pairs(options.get("synonym_pairs"))?;
    meteor::meteor(
        &references,
        &prediction,
        meteor::Options {
            alpha: options.number("alpha", 0.9)?,
            beta: options.number("beta", 3.0)?,
            gamma: options.number("gamma", 0.5)?,
            stem_pairs: &stem_pairs,
            synonym_pairs: &synonym_pairs,
        },
    )
    .map(Value::from)
}
