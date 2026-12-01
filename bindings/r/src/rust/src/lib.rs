use extendr_api::{error::Result, prelude::*};
use rustscore_api::Value;

fn from_r(value: &Robj) -> Result<Value> {
    if value.is_null() {
        Ok(Value::Null)
    } else if let Some(items) = value.as_list() {
        items
            .values()
            .map(|item| from_r(&item))
            .collect::<Result<_>>()
            .map(Value::Array)
    } else if value.is_na() {
        Err(Error::Other("missing values are not supported".to_owned()))
    } else if let Some(value) = value.as_bool() {
        Ok(Value::Bool(value))
    } else if let Some(value) = value.as_integer() {
        Ok(Value::Integer(value.into()))
    } else if let Some(value) = value.as_real() {
        Ok(Value::Float(value))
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
    let options = options
        .iter()
        .map(|(key, value)| Ok((key.to_owned(), from_r(&value)?)))
        .collect::<Result<Vec<_>>>()?;
    rustscore_api::evaluate(family, name, &from_r(&y_true)?, &from_r(&y_pred)?, &options)
        .map(to_r)
        .map_err(|error| Error::Other(error.to_string()))
}

extendr_module! {
    mod rustscore;
    fn native_evaluate;
}
