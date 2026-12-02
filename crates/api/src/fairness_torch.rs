use crate::{Options, Value};
use rustscore_core::{
    classification_torch::{Predictions, Tensor},
    fairness_torch::{self, FairnessTask, GroupMetric, GroupResult},
    MetricError, Result,
};

pub fn supports_name(name: &str) -> bool {
    matches!(name, "binary_fairness" | "binary_groups_stat_rates")
}

fn leaves(value: &Value) -> Result<(Vec<usize>, Vec<&Value>)> {
    let mut shape = Vec::new();
    let mut first = value;
    while let Value::Array(items) = first {
        shape.push(items.len());
        first = items
            .first()
            .ok_or_else(|| MetricError::new("tensor axes must be nonempty"))?;
    }
    let mut flat = Vec::new();
    fn append<'a>(value: &'a Value, shape: &[usize], flat: &mut Vec<&'a Value>) -> Result<()> {
        if let Some((&width, remaining)) = shape.split_first() {
            let items = value.array()?;
            if items.len() != width {
                return Err(MetricError::new("tensors must be rectangular"));
            }
            for item in items {
                append(item, remaining, flat)?;
            }
        } else {
            flat.push(value);
        }
        Ok(())
    }
    append(value, &shape, &mut flat)?;
    Ok((shape, flat))
}

fn group_id(mut value: &Value) -> Result<i64> {
    while let Value::Array(items) = value {
        let [item] = items.as_slice() else {
            return Err(MetricError::new("groups require one ID per batch element"));
        };
        value = item;
    }
    value.integer()
}

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let metric = match name {
        "binary_groups_stat_rates" => GroupMetric::StatRates(options.get("num_groups").usize()?),
        "binary_fairness" => GroupMetric::Fairness(match options.text("task", "all")? {
            "demographic_parity" => FairnessTask::DemographicParity,
            "equal_opportunity" => FairnessTask::EqualOpportunity,
            "all" => FairnessTask::Both,
            _ => {
                return Err(MetricError::new(
                    "task must be demographic_parity, equal_opportunity, or all",
                ))
            }
        }),
        _ => return Err(MetricError::new("unknown group metric")),
    };
    let truth_shape;
    let truth_values;
    let truth = if matches!(
        metric,
        GroupMetric::Fairness(FairnessTask::DemographicParity)
    ) {
        None
    } else {
        let (shape, leaves) = leaves(y_true)?;
        truth_shape = shape;
        truth_values = leaves
            .into_iter()
            .map(Value::integer)
            .collect::<Result<Vec<_>>>()?;
        Some(Tensor {
            shape: &truth_shape,
            data: &truth_values,
        })
    };
    let (shape, values) = leaves(y_pred)?;
    let scores;
    let labels;
    let predictions = if values.iter().any(|value| matches!(value, Value::Float(_))) {
        scores = values
            .into_iter()
            .map(|value| match value {
                Value::Bool(value) => Ok(f64::from(*value)),
                value => value.number(),
            })
            .collect::<Result<Vec<_>>>()?;
        Predictions::Scores(Tensor {
            shape: &shape,
            data: &scores,
        })
    } else {
        labels = values
            .into_iter()
            .map(Value::integer)
            .collect::<Result<Vec<_>>>()?;
        Predictions::Labels(Tensor {
            shape: &shape,
            data: &labels,
        })
    };
    let groups = options
        .get("groups")
        .array()?
        .iter()
        .map(group_id)
        .collect::<Result<Vec<_>>>()?;
    let threshold = options.number("threshold", 0.5)?;
    let ignore_index = match options.get("ignore_index") {
        Value::Null => None,
        value => Some(value.integer()?),
    };
    let (names, values) = match fairness_torch::evaluate(
        metric,
        truth,
        predictions,
        &groups,
        threshold,
        ignore_index,
    )? {
        GroupResult::StatRates(rates) => (
            (0..rates.len())
                .map(|index| format!("group_{index}"))
                .collect::<Vec<_>>(),
            rates
                .into_iter()
                .map(|rates| rates.to_vec())
                .collect::<Vec<_>>()
                .into(),
        ),
        GroupResult::Ratios(ratios) => {
            let (names, values): (Vec<_>, Vec<_>) = ratios.into_iter().unzip();
            (names, values.into())
        }
    };
    Ok(Value::Array(vec![
        Value::Array(names.into_iter().map(Value::Text).collect()),
        values,
    ]))
}
