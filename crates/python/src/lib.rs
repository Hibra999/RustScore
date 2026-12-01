use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple},
};
use rustscore_api::Value;

fn from_python(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    if value.is_none() {
        Ok(Value::Null)
    } else if value.is_instance_of::<PyBool>() {
        value.extract().map(Value::Bool)
    } else if value.is_instance_of::<PyInt>() {
        value.extract().map(Value::Integer)
    } else if value.is_instance_of::<PyFloat>() {
        value.extract().map(Value::Float)
    } else if value.is_instance_of::<PyString>() {
        value.extract().map(Value::Text)
    } else if let Ok(items) = value.cast::<PyList>() {
        items
            .iter()
            .map(|item| from_python(&item))
            .collect::<PyResult<_>>()
            .map(Value::Array)
    } else if let Ok(items) = value.cast::<PyTuple>() {
        items
            .iter()
            .map(|item| from_python(&item))
            .collect::<PyResult<_>>()
            .map(Value::Array)
    } else {
        Err(PyTypeError::new_err(
            "expected numbers, strings, or an array of values",
        ))
    }
}

fn to_python<'py>(py: Python<'py>, value: Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Value::Null => py.None().into_bound(py),
        Value::Bool(value) => value.into_pyobject(py)?.to_owned().into_any(),
        Value::Integer(value) => value.into_pyobject(py)?.into_any(),
        Value::Float(value) => value.into_pyobject(py)?.into_any(),
        Value::Text(value) => value.into_pyobject(py)?.into_any(),
        Value::Array(items) => {
            let elements = items
                .into_iter()
                .map(|item| to_python(py, item))
                .collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, elements)?.into_any()
        }
    })
}

#[pyfunction]
fn evaluate<'py>(
    py: Python<'py>,
    family: &str,
    name: &str,
    y_true: &Bound<'_, PyAny>,
    y_pred: &Bound<'_, PyAny>,
    options: &Bound<'_, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let y_true = from_python(y_true)?;
    let y_pred = from_python(y_pred)?;
    let options = options
        .iter()
        .map(|(key, value)| Ok((key.extract()?, from_python(&value)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let result = rustscore_api::evaluate(family, name, &y_true, &y_pred, &options)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    to_python(py, result)
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(evaluate, module)?)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
