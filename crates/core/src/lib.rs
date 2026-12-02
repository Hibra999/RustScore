//! Native implementations of model evaluation metrics.

pub mod audio;
pub mod classification;
pub mod classification_d2;
pub mod classification_evaluation;
pub mod classification_likelihood;
pub mod classification_rates;
pub mod classification_torch;
pub mod clustering;
pub mod coco;
pub mod comparison;
pub mod correlation;
pub mod detection;
pub mod detection_batch;
pub mod directional;
pub mod dnsmos;
pub mod evaluate_classification_15;
pub mod evaluate_compat;
pub mod fairness;
pub mod fairness_torch;
pub mod forecasting;
pub mod generation;
pub mod image;
pub mod image_distribution;
pub mod image_perceptual;
pub mod image_psnr;
pub mod nominal;
pub mod pairwise;
pub mod panoptic;
pub mod probability;
pub mod probability_operating;
pub mod probability_torch;
pub mod ranking_extra;
pub mod regression;
pub mod regression_extra;
pub mod retrieval;
pub mod rl_reliability;
pub mod sdr;
pub mod segmentation;
pub mod segmentation_batch;
pub mod shape;
pub mod sklearn_regression;
pub mod srmr;
pub mod ssim_3d;
pub mod stoi;
pub mod survival;
pub mod text;
pub mod text_overlap;
pub mod text_ter;
pub mod torch_regression;
pub mod torch_regression_compat;
pub mod video;
pub mod vision;
pub mod vmaf;
pub mod yardstick_curves;
pub mod yardstick_numeric;
pub mod yardstick_probability;
pub mod yardstick_residuals;

use std::fmt;

/// Invalid input or an undefined metric.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetricError(String);

impl MetricError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for MetricError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for MetricError {}

pub type Result<T> = std::result::Result<T, MetricError>;
