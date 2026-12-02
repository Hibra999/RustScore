//! Partition scores with TorchMetrics averaging and degenerate-case conventions.

use super::{expected_information, AverageMethod, Contingency};
use crate::{MetricError, Result};

#[derive(Clone, Copy)]
pub enum PartitionScore {
    Homogeneity,
    Completeness,
    VMeasure {
        beta: f64,
    },
    Information {
        average: AverageMethod,
        adjusted: bool,
    },
}

pub fn score(truth: &[i64], predicted: &[i64], metric: PartitionScore) -> Result<f64> {
    if truth.is_empty() && predicted.is_empty() {
        return match metric {
            PartitionScore::Completeness => Ok(1.0),
            PartitionScore::Information { adjusted: true, .. } => Err(MetricError::new(
                "adjusted mutual information needs nonempty labels",
            )),
            _ => Ok(0.0),
        };
    }
    let table = Contingency::new(truth, predicted)?;
    Ok(match metric {
        PartitionScore::Homogeneity => table.homogeneity_completeness().0,
        PartitionScore::Completeness => table.homogeneity_completeness().1,
        PartitionScore::VMeasure { beta } => {
            let (homogeneity, completeness) = table.homogeneity_completeness();
            if homogeneity + completeness == 0.0 {
                1.0
            } else {
                (1.0 + beta) * homogeneity * completeness / (beta * homogeneity + completeness)
            }
        }
        PartitionScore::Information { average, adjusted } => {
            let mutual = table.information();
            if !adjusted && mutual <= f64::EPSILON {
                return Ok(mutual);
            }
            let (truth_entropy, predicted_entropy) = table.entropies();
            let average = average.combine(truth_entropy, predicted_entropy);
            if adjusted {
                let expected = expected_information(
                    table.sample_count,
                    table.truth.values().copied(),
                    table.prediction.values().copied(),
                );
                let denominator = average - expected;
                let denominator = denominator.abs().max(f64::EPSILON).copysign(denominator);
                (mutual - expected) / denominator
            } else {
                mutual / average
            }
        }
    })
}
