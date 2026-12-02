//! Native implementations of model evaluation metrics.

pub mod classification;
pub mod clustering;
pub mod coco;
pub mod detection;
pub mod fairness;
pub mod forecasting;
pub mod image;
pub mod image_distribution;
pub mod pairwise;
pub mod panoptic;
pub mod probability;
pub mod regression;
pub mod segmentation;
pub mod shape;
pub mod survival;
pub mod video;
pub mod vision;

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
