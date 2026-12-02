//! Shared argument and result conversions for the Python and R bindings.

use rustscore_core::{MetricError, Result};
use std::collections::BTreeSet;

mod audio;
mod benchmark;
mod classification;
mod classification_d2;
mod classification_evaluation;
mod classification_likelihood;
pub mod classification_rates;
mod classification_torch;
mod clustering;
mod clustering_extra;
mod coco;
mod coco_report;
mod comparison;
mod correlation;
mod correlation_torch;
mod detection;
mod detection_batch;
mod directional;
mod dnsmos;
mod evaluate_classification_15;
mod evaluate_compat;
mod fairness;
mod fairness_torch;
mod forecasting;
mod generation;
mod hausdorff_torch;
mod image;
mod image_distribution;
mod image_perceptual;
mod image_psnr;
mod image_ssim;
mod nominal;
mod pairwise;
mod pairwise_torch;
mod panoptic;
mod probability;
mod probability_dispatch;
mod probability_operating;
mod probability_torch;
mod ranking_extra;
mod regression;
mod regression_extra;
mod retrieval;
mod rl_reliability;
mod sdr;
mod segmentation;
mod segmentation_batch;
mod shape;
mod shape_torch;
mod sklearn_regression;
mod srmr;
mod ssim_3d;
mod stoi;
mod survival;
mod text;
mod text_overlap;
mod text_ter;
mod torch_regression;
mod torch_regression_compat;
mod video;
mod vision;
mod vmaf;
pub mod yardstick_numeric;
pub mod yardstick_probability;
mod yardstick_residuals;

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
        "audio" if name == "extended_short_time_objective_intelligibility" => {
            stoi::evaluate_extended(y_true, y_pred, options)
        }
        "audio" if name == "dnsmos_p835_postprocess" => dnsmos::evaluate(y_true, y_pred, options),
        "audio" if name == "speech_reverberation_modulation_energy_ratio" => {
            srmr::evaluate(y_true, y_pred, options)
        }
        "audio" => audio::evaluate(name, y_true, y_pred, options),
        "benchmark" => benchmark::evaluate(name, y_true, y_pred, options),
        "classification" | "regression" if evaluate_compat::supports_name(name) => {
            evaluate_compat::evaluate(name, y_true, y_pred, options)
        }
        "classification" if probability_dispatch::supports_name(name) => {
            probability_dispatch::evaluate(name, y_true, y_pred, options)
        }
        "classification" if fairness_torch::supports_name(name) => {
            fairness_torch::evaluate(name, y_true, y_pred, options)
        }
        "classification" if probability_operating::supports_name(name) => {
            probability_operating::evaluate(name, y_true, y_pred, options)
        }
        "classification" if yardstick_probability::supports_name(name) => {
            yardstick_probability::evaluate(name, y_true, y_pred, options)
        }
        "classification" if probability_torch::supports_name(name) => {
            probability_torch::evaluate(name, y_true, y_pred, options)
        }
        "classification" if classification_torch::supports_name(name) => {
            classification_torch::evaluate(name, y_true, y_pred, options)
        }
        "classification" if classification_evaluation::supports_name(name) => {
            classification_evaluation::evaluate(name, y_true, y_pred, options)
        }
        "classification" if matches!(name, "d2_brier_score" | "d2_log_loss_score") => {
            classification_d2::evaluate(name, y_true, y_pred, options)
        }
        "classification" if name == "class_likelihood_ratios" => {
            classification_likelihood::evaluate(y_true, y_pred, options)
        }
        "classification" if classification_rates::supports_name(name) => {
            classification_rates::evaluate(name, y_true, y_pred, options)
        }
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
        "classification" if evaluate_classification_15::supports_name(name) => {
            evaluate_classification_15::evaluate(name, y_true, y_pred, options)
        }
        "classification" => classification::evaluate(name, y_true, y_pred, options),
        "clustering" if clustering_extra::supports_name(name) => {
            clustering_extra::evaluate(name, y_true, y_pred, options)
        }
        "clustering" => clustering::evaluate(name, y_true, y_pred, options),
        "comparison" => comparison::evaluate(name, y_true, y_pred, options),
        "detection" if detection_batch::supports_name(name) => {
            detection_batch::evaluate(name, y_true, y_pred, options)
        }
        "detection" if name == "coco_detection_report" => {
            coco_report::evaluate(y_true, y_pred, options)
        }
        "detection" => detection::evaluate(name, y_true, y_pred, options),
        "fairness" => fairness::evaluate(name, y_true, y_pred, options),
        "forecasting"
            if matches!(
                name,
                "mean_directional_accuracy"
                    | "mean_directional_value"
                    | "mean_directional_percentage_value"
            ) =>
        {
            directional::evaluate(name, y_true, y_pred, options)
        }
        "forecasting" => forecasting::evaluate(name, y_true, y_pred, options),
        "generation" => generation::evaluate(name, y_true, y_pred, options),
        "image" => image::evaluate(name, y_true, y_pred, options),
        "multimodal" => generation::evaluate(name, y_true, y_pred, options),
        "nominal" => nominal::evaluate(name, y_true, y_pred, options),
        "pairwise" if pairwise_torch::supports_name(name) => {
            pairwise_torch::evaluate(name, y_true, y_pred, options)
        }
        "pairwise" => pairwise::evaluate(name, y_true, y_pred, options),
        "ranking" if ranking_extra::supports_name(name) => {
            ranking_extra::evaluate(name, y_true, y_pred, options)
        }
        "regression"
            if matches!(
                name,
                "pearson_corrcoef"
                    | "spearman_corrcoef"
                    | "kendall_rank_corrcoef"
                    | "concordance_corrcoef"
                    | "evaluate_pearsonr"
                    | "evaluate_spearmanr"
            ) =>
        {
            correlation::evaluate(name, y_true, y_pred, options)
        }
        "regression"
            if matches!(
                name,
                "relative_absolute_error"
                    | "rpd"
                    | "rpiq"
                    | "rmse_relative"
                    | "smape"
                    | "d2_absolute_error_score"
                    | "d2_pinball_score"
                    | "d2_tweedie_score"
                    | "mean_poisson_deviance"
                    | "mean_gamma_deviance"
            ) =>
        {
            regression_extra::evaluate(name, y_true, y_pred, options)
        }
        "regression" if torch_regression::supports_name(name) => {
            torch_regression::evaluate(name, y_true, y_pred, options)
        }
        "regression" if torch_regression_compat::supports_name(name) => {
            torch_regression_compat::evaluate(name, y_true, y_pred, options)
        }
        "regression" if yardstick_numeric::supports_name(name) => {
            yardstick_numeric::evaluate(name, y_true, y_pred, options)
        }
        "regression" if sklearn_regression::supports_name(name) => {
            sklearn_regression::evaluate(name, y_true, y_pred, options)
        }
        "regression" if yardstick_residuals::supports_name(name) => {
            yardstick_residuals::evaluate(name, y_true, y_pred, options)
        }
        "regression" if correlation_torch::supports_name(name) => {
            correlation_torch::evaluate(name, y_true, y_pred)
        }
        "regression" => regression::evaluate(name, y_true, y_pred, options),
        "retrieval" => retrieval::evaluate(name, y_true, y_pred, options),
        "reinforcement_learning" => rl_reliability::evaluate(name, y_true, y_pred, options),
        "segmentation" if segmentation_batch::supports_name(name) => {
            segmentation_batch::evaluate(name, y_true, y_pred, options)
        }
        "segmentation" if name == "torchmetrics_hausdorff_distance" => {
            hausdorff_torch::evaluate(y_true, y_pred, options)
        }
        "segmentation" => segmentation::evaluate(name, y_true, y_pred, options),
        "shape" if name == "torchmetrics_procrustes_disparity" => {
            shape_torch::evaluate(y_true, y_pred, options)
        }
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
