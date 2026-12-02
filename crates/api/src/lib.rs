//! Shared argument and result conversions for the Python and R bindings.

use rustscore_core::{MetricError, Result};
use std::collections::BTreeSet;

mod audio;
mod classification;
mod clustering;
mod coco;
mod detection;
mod fairness;
mod forecasting;
mod generation;
mod image;
mod image_distribution;
mod pairwise;
mod panoptic;
mod probability;
mod regression;
mod sdr;
mod segmentation;
mod shape;
mod stoi;
mod survival;
mod text;
mod text_overlap;
mod text_ter;
mod video;
mod vision;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Integer(i64),
    Float(f64),
    Text(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn array(&self) -> Result<&[Value]> {
        match self {
            Self::Array(values) => Ok(values),
            _ => Err(MetricError::new("expected an array")),
        }
    }

    pub fn number(&self) -> Result<f64> {
        match self {
            Self::Integer(value) => Ok(*value as f64),
            Self::Float(value) if value.is_finite() => Ok(*value),
            _ => Err(MetricError::new("expected a finite number")),
        }
    }

    pub fn integer(&self) -> Result<i64> {
        match self {
            Self::Integer(value) => Ok(*value),
            Self::Float(value) if value.fract() == 0.0 && value.abs() <= (1_u64 << 53) as f64 => {
                Ok(*value as i64)
            }
            Self::Bool(value) => Ok(i64::from(*value)),
            _ => Err(MetricError::new("expected an integer")),
        }
    }

    pub fn usize(&self) -> Result<usize> {
        usize::try_from(self.integer()?)
            .map_err(|_| MetricError::new("expected a nonnegative integer"))
    }

    pub fn text(&self) -> Result<&str> {
        match self {
            Self::Text(value) => Ok(value),
            _ => Err(MetricError::new("expected a string")),
        }
    }

    pub fn boolean(&self) -> Result<bool> {
        match self {
            Self::Bool(value) => Ok(*value),
            _ => Err(MetricError::new("expected a boolean")),
        }
    }

    pub fn numbers(&self) -> Result<Vec<f64>> {
        self.array()?.iter().map(Self::number).collect()
    }

    pub fn matrix(&self) -> Result<Vec<Vec<f64>>> {
        self.array()?.iter().map(Self::numbers).collect()
    }

    pub fn numeric_array(&self) -> Result<(Vec<usize>, Vec<f64>)> {
        let mut shape = Vec::new();
        let mut first = self;
        while let Self::Array(values) = first {
            shape.push(values.len());
            first = values
                .first()
                .ok_or_else(|| MetricError::new("array axes cannot be empty"))?;
        }
        let mut data = Vec::new();
        self.append_numbers(&shape, &mut data)?;
        Ok((shape, data))
    }

    fn append_numbers(&self, shape: &[usize], data: &mut Vec<f64>) -> Result<()> {
        if let Some((&size, tail)) = shape.split_first() {
            let items = self.array()?;
            if items.len() != size {
                return Err(MetricError::new(
                    "all rows of an array must have the same shape",
                ));
            }
            for item in items {
                item.append_numbers(tail, data)?;
            }
        } else {
            data.push(self.number()?);
        }
        Ok(())
    }
}

impl From<f64> for Value {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl From<i64> for Value {
    fn from(value: i64) -> Self {
        Self::Integer(value)
    }
}

impl From<usize> for Value {
    fn from(value: usize) -> Self {
        Self::Integer(value as i64)
    }
}

impl<T: Into<Value>> From<Vec<T>> for Value {
    fn from(values: Vec<T>) -> Self {
        Self::Array(values.into_iter().map(Into::into).collect())
    }
}

pub struct Options<'a>(&'a [(String, Value)]);

impl Options<'_> {
    pub fn get(&self, name: &str) -> &Value {
        self.0
            .iter()
            .find(|(key, _)| key == name)
            .map_or(&Value::Null, |(_, value)| value)
    }

    pub fn number(&self, name: &str, default: f64) -> Result<f64> {
        match self.get(name) {
            Value::Null => Ok(default),
            value => value.number(),
        }
    }

    pub fn usize(&self, name: &str, default: usize) -> Result<usize> {
        match self.get(name) {
            Value::Null => Ok(default),
            value => value.usize(),
        }
    }

    pub fn text<'a>(&'a self, name: &str, default: &'a str) -> Result<&'a str> {
        match self.get(name) {
            Value::Null => Ok(default),
            value => value.text(),
        }
    }

    pub fn boolean(&self, name: &str, default: bool) -> Result<bool> {
        match self.get(name) {
            Value::Null => Ok(default),
            value => value.boolean(),
        }
    }
}

#[derive(PartialOrd, Ord, PartialEq, Eq)]
enum Label {
    Integer(i64),
    Text(String),
}

impl Label {
    fn read(value: &Value) -> Result<Self> {
        match value {
            Value::Text(text) => Ok(Self::Text(text.clone())),
            _ => value.integer().map(Self::Integer),
        }
    }
}

pub struct LabelEncoding(Vec<Label>);

impl LabelEncoding {
    pub fn new(groups: &[&[Value]]) -> Result<Self> {
        let labels = groups
            .iter()
            .flat_map(|group| group.iter())
            .map(Label::read)
            .collect::<Result<BTreeSet<_>>>()?;
        if matches!(labels.first(), Some(Label::Integer(_)))
            && matches!(labels.last(), Some(Label::Text(_)))
        {
            return Err(MetricError::new(
                "class labels must be all integers or all strings",
            ));
        }
        Ok(Self(labels.into_iter().collect()))
    }

    pub fn encode(&self, value: &Value) -> Result<i64> {
        self.0
            .binary_search(&Label::read(value)?)
            .map(|index| index as i64)
            .map_err(|_| MetricError::new("unknown class label"))
    }

    pub fn vector(&self, value: &Value) -> Result<Vec<i64>> {
        value
            .array()?
            .iter()
            .map(|label| self.encode(label))
            .collect()
    }

    pub fn decode(&self, index: i64) -> Value {
        match &self.0[index as usize] {
            Label::Integer(value) => Value::Integer(*value),
            Label::Text(value) => Value::Text(value.clone()),
        }
    }
}

pub fn evaluate(
    family: &str,
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &[(String, Value)],
) -> Result<Value> {
    let options = &Options(options);
    match family {
        "audio" if name == "signal_distortion_ratio" => sdr::evaluate(y_true, y_pred, options),
        "audio" if name == "short_time_objective_intelligibility" => {
            stoi::evaluate(y_true, y_pred, options)
        }
        "audio" => audio::evaluate(name, y_true, y_pred, options),
        "classification"
            if matches!(
                name,
                "brier_score_loss"
                    | "roc_auc_score"
                    | "average_precision_score"
                    | "roc_curve"
                    | "precision_recall_curve"
            ) =>
        {
            probability::evaluate(name, y_true, y_pred, options)
        }
        "classification" => classification::evaluate(name, y_true, y_pred, options),
        "clustering" => clustering::evaluate(name, y_true, y_pred, options),
        "detection" => detection::evaluate(name, y_true, y_pred, options),
        "fairness" => fairness::evaluate(name, y_true, y_pred, options),
        "forecasting" => forecasting::evaluate(name, y_true, y_pred, options),
        "generation" => generation::evaluate(name, y_true, y_pred, options),
        "image" => image::evaluate(name, y_true, y_pred, options),
        "multimodal" => generation::evaluate(name, y_true, y_pred, options),
        "pairwise" => pairwise::evaluate(name, y_true, y_pred, options),
        "regression" => regression::evaluate(name, y_true, y_pred, options),
        "segmentation" => segmentation::evaluate(name, y_true, y_pred, options),
        "shape" => shape::evaluate(name, y_true, y_pred, options),
        "survival" => survival::evaluate(name, y_true, y_pred, options),
        "text" if matches!(name, "rouge_score" | "squad" | "squad_v2") => {
            text_overlap::evaluate(name, y_true, y_pred, options)
        }
        "text" if name == "translation_edit_rate" => text_ter::evaluate(y_true, y_pred, options),
        "text" => text::evaluate(name, y_true, y_pred, options),
        "video" => video::evaluate(name, y_true, y_pred, options),
        _ => Err(MetricError::new(format!("unknown metric family: {family}"))),
    }
}
