use extendr_api::{error::Result, prelude::*};
use rustscore_api::Value;

fn from_r(value: &Robj, allow_missing: bool) -> Result<Value> {
    if value.is_null() {
        Ok(Value::Null)
    } else if let Some(items) = value.as_list() {
        items
            .values()
            .map(|item| from_r(&item, allow_missing))
            .collect::<Result<_>>()
            .map(Value::Array)
    } else if value.is_na() {
        if allow_missing {
            Ok(Value::Null)
        } else {
            Err(Error::Other("missing values are not supported".to_owned()))
        }
    } else if let Some(value) = value.as_bool() {
        Ok(Value::Bool(value))
    } else if let Some(value) = value.as_integer() {
        Ok(Value::Integer(value.into()))
    } else if let Some(value) = value.as_real() {
        if allow_missing && value.is_nan() {
            Ok(Value::Null)
        } else {
            Ok(Value::Float(value))
        }
    } else if let Some(value) = value.as_str() {
        Ok(Value::Text(value.to_owned()))
    } else {
        Err(Error::Other(
            "expected numbers, strings, or an array of values".to_owned(),
        ))
    }
}

fn to_r(value: Value) -> Robj {
    match value {
        Value::Null => ().into(),
        Value::Bool(value) => value.into(),
        Value::Integer(value) => {
            i32::try_from(value).map_or_else(|_| (value as f64).into(), Into::into)
        }
        Value::Float(value) => value.into(),
        Value::Text(value) => value.into(),
        Value::Array(items) => List::from_values(items.into_iter().map(to_r)).into(),
    }
}

#[extendr]
fn native_evaluate(
    family: &str,
    name: &str,
    y_true: Robj,
    y_pred: Robj,
    options: List,
) -> Result<Robj> {
    let nan_distance = family == "pairwise" && name == "nan_euclidean_distances";
    let interval_score = family == "forecasting" && name == "weighted_interval_score";
    let class_rate = family == "classification"
        && (rustscore_api::classification_rates::supports_name(name)
            || rustscore_api::yardstick_probability::supports_name(name));
    let yardstick = family == "regression" && rustscore_api::yardstick_numeric::supports_name(name);
    let allow_missing = nan_distance || interval_score || class_rate || yardstick || family == "nominal";
    let options = options
        .iter()
        .map(|(key, value)| {
            let allow_missing_option = (nan_distance && key == "missing_values")
                || ((interval_score || class_rate) && key == "case_weights")
                || (yardstick && key == "sample_weights")
                || (name == "class_likelihood_ratios" && key == "replace_undefined_by")
                || (matches!(name, "precision_recall_fscore_support" | "classification_report")
                    && key == "zero_division")
                || (family == "survival" && key == "censoring_weights");
            Ok((key.to_owned(), from_r(&value, allow_missing_option)?))
        })
        .collect::<Result<Vec<_>>>()?;
    rustscore_api::evaluate(
        family,
        name,
        &from_r(&y_true, allow_missing)?,
        &from_r(&y_pred, allow_missing)?,
        &options,
    )
    .map(to_r)
    .map_err(|error| Error::Other(error.to_string()))
}

extendr_module! {
    mod rustscore;
    fn native_evaluate;
}
