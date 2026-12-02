//! Binary and one-vs-rest confusion statistics with yardstick estimators.

use crate::{MetricError, Result};

#[derive(Clone, Copy, Debug)]
pub enum Rate {
    DetectionPrevalence,
    DetectionRate,
    MissRate,
    FallOut,
    Npv,
    Ppv,
    JIndex,
    Markedness,
    Sensitivity,
    Precision,
    FMeasure { beta: f64 },
    BalancedAccuracy,
    Accuracy,
    Matthews,
    Specificity,
    RocDistance,
    Sedi,
}

#[derive(Clone, Copy, Debug, Default)]
pub enum Estimator {
    #[default]
    Auto,
    Binary,
    Macro,
    Micro,
    MacroWeighted,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RateOptions {
    pub estimator: Estimator,
    pub event_is_second: bool,
    pub prevalence: Option<f64>,
}

#[derive(Clone, Copy, Default)]
struct ClassCounts {
    actual: f64,
    predicted: f64,
    matched: f64,
}

#[derive(Clone, Copy, Default)]
struct Confusion {
    tp: f64,
    fp: f64,
    tn: f64,
    false_negative: f64,
}

impl Confusion {
    fn new(counts: ClassCounts, total: f64) -> Self {
        Self {
            tp: counts.matched,
            fp: (counts.predicted - counts.matched).max(0.0),
            tn: (total - (counts.actual + counts.predicted - counts.matched)).max(0.0),
            false_negative: (counts.actual - counts.matched).max(0.0),
        }
    }

    fn add(&mut self, other: Self) {
        self.tp += other.tp;
        self.fp += other.fp;
        self.tn += other.tn;
        self.false_negative += other.false_negative;
    }

    fn actual_positive(self) -> f64 {
        self.tp + self.false_negative
    }

    fn actual_negative(self) -> f64 {
        self.tn + self.fp
    }

    fn total(self) -> f64 {
        self.actual_positive() + self.actual_negative()
    }
}

fn sedi(sensitivity: f64, false_positive_rate: f64) -> f64 {
    const EPS: f64 = 1e-9;
    let hit = sensitivity.clamp(EPS, 1.0 - EPS);
    let false_alarm = false_positive_rate.clamp(EPS, 1.0 - EPS);
    let (h, f, one_minus_h, one_minus_f) = (
        hit.ln(),
        false_alarm.ln(),
        (1.0 - hit).ln(),
        (1.0 - false_alarm).ln(),
    );
    (f - h - one_minus_f + one_minus_h) / (f + h + one_minus_f + one_minus_h)
}

fn evaluate(rate: Rate, c: Confusion, prevalence: Option<f64>) -> f64 {
    let sensitivity = c.tp / c.actual_positive();
    let specificity = c.tn / c.actual_negative();
    match rate {
        Rate::DetectionPrevalence => (c.tp + c.fp) / c.total(),
        Rate::DetectionRate => c.tp / c.total(),
        Rate::MissRate => c.false_negative / c.actual_positive(),
        Rate::FallOut => c.fp / c.actual_negative(),
        Rate::Sensitivity => sensitivity,
        Rate::Precision => c.tp / (c.tp + c.fp),
        Rate::BalancedAccuracy => (sensitivity + specificity) / 2.0,
        Rate::FMeasure { beta } => {
            let precision = c.tp / (c.tp + c.fp);
            if precision == 0.0 && sensitivity == 0.0 {
                return 0.0;
            }
            let beta_squared = beta * beta;
            (1.0 + beta_squared) * precision * sensitivity
                / (beta_squared * precision + sensitivity)
        }
        Rate::Accuracy | Rate::Matthews => unreachable!("these metrics use global class counts"),
        Rate::Specificity => specificity,
        Rate::RocDistance => (1.0 - sensitivity).hypot(1.0 - specificity),
        Rate::JIndex => sensitivity + specificity - 1.0,
        Rate::Markedness => c.tp / (c.tp + c.fp) + c.tn / (c.tn + c.false_negative) - 1.0,
        Rate::Ppv | Rate::Npv => {
            let p = prevalence.unwrap_or_else(|| c.actual_positive() / c.total());
            if matches!(rate, Rate::Ppv) {
                let hit = sensitivity * p;
                hit / (hit + (1.0 - specificity) * (1.0 - p))
            } else {
                let correct_negative = specificity * (1.0 - p);
                correct_negative / (correct_negative + (1.0 - sensitivity) * p)
            }
        }
        Rate::Sedi => sedi(sensitivity, c.fp / c.actual_negative()),
    }
}

/// A yardstick-style rate over paired class IDs in the range `0..class_count`.
///
/// Explicit class positions allow the caller to keep unobserved levels and choose the event.
pub fn classification_rate(
    metric: Rate,
    truth: &[usize],
    prediction: &[usize],
    class_count: usize,
    case_weights: Option<&[f64]>,
    options: RateOptions,
) -> Result<f64> {
    let estimator = match options.estimator {
        Estimator::Auto if class_count <= 2 => Estimator::Binary,
        Estimator::Auto => Estimator::Macro,
        estimator => estimator,
    };
    if class_count < 2 || (matches!(estimator, Estimator::Binary) && class_count != 2) {
        return Err(MetricError::new(
            "classification rates require two or more classes and binary rates require exactly two",
        ));
    }
    if truth.len() != prediction.len()
        || truth.iter().chain(prediction).any(|&id| id >= class_count)
    {
        return Err(MetricError::new(
            "paired label vectors must have the same length and valid class IDs",
        ));
    }
    if options
        .prevalence
        .is_some_and(|p| !(0.0..=1.0).contains(&p))
    {
        return Err(MetricError::new("prevalence must be in [0, 1]"));
    }
    if case_weights.is_some_and(|weights| {
        weights.len() != truth.len() || weights.iter().any(|&w| !w.is_finite() || w < 0.0)
    }) {
        return Err(MetricError::new(
            "case weights must match the samples and be finite and nonnegative",
        ));
    }
    let mut classes = vec![ClassCounts::default(); class_count];
    let mut total = 0.0;
    for (i, (&actual, &predicted)) in truth.iter().zip(prediction).enumerate() {
        let weight = case_weights.map_or(1.0, |weights| weights[i]);
        total += weight;
        classes[actual].actual += weight;
        classes[predicted].predicted += weight;
        if actual == predicted {
            classes[actual].matched += weight;
        }
    }
    if !total.is_finite() {
        return Err(MetricError::new("case weights must have a finite sum"));
    }
    if matches!(metric, Rate::Accuracy) {
        return Ok(classes.iter().map(|class| class.matched).sum::<f64>() / total);
    }
    if matches!(metric, Rate::Matthews) {
        let mut correct = 0.0;
        let (mut product, mut marg_actual, mut marg_predicted) = (0.0, 0.0, 0.0);
        for class in classes {
            let actual = class.actual / total;
            let predicted = class.predicted / total;
            correct += class.matched / total;
            product += actual * predicted;
            marg_actual += actual * actual;
            marg_predicted += predicted * predicted;
        }
        return Ok((correct - product) / ((1.0 - marg_actual) * (1.0 - marg_predicted)).sqrt());
    }
    if matches!(estimator, Estimator::Binary) {
        let event = Confusion::new(classes[usize::from(options.event_is_second)], total);
        if matches!(metric, Rate::Sedi) {
            return Ok(sedi(
                event.tp / event.actual_positive(),
                1.0 - event.tn / event.actual_negative(),
            ));
        }
        return Ok(evaluate(metric, event, options.prevalence));
    }
    if matches!(estimator, Estimator::Micro) {
        let mut pooled = Confusion::default();
        for class in classes {
            pooled.add(Confusion::new(class, total));
        }
        return Ok(evaluate(metric, pooled, options.prevalence));
    }
    let (mut sum, mut used) = (0.0, 0.0);
    for class in classes {
        let value = evaluate(metric, Confusion::new(class, total), options.prevalence);
        if !value.is_nan() {
            let weight = if matches!(estimator, Estimator::MacroWeighted) {
                class.actual
            } else {
                1.0
            };
            sum += value * weight;
            used += weight;
        }
    }
    Ok(sum / used)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yardstick_weights_and_second_event() {
        let truth = [0, 0, 1, 0, 1, 1];
        let prediction = [0, 1, 1, 0, 0, 1];
        let weights = [2.0, 3.0, 5.0, 7.0, 11.0, 13.0];
        let options = RateOptions {
            event_is_second: true,
            ..Default::default()
        };
        for (metric, expected) in [
            (Rate::DetectionPrevalence, 21.0 / 41.0),
            (Rate::DetectionRate, 18.0 / 41.0),
            (Rate::MissRate, 11.0 / 29.0),
            (Rate::FallOut, 0.25),
            (Rate::Npv, 0.45),
            (Rate::Ppv, 18.0 / 21.0),
            (Rate::JIndex, 0.3706896551724137),
            (Rate::Markedness, 0.30714285714285716),
            (Rate::Sensitivity, 18.0 / 29.0),
            (Rate::Specificity, 0.75),
            (Rate::Sedi, 0.509_915_146_557_237_2),
        ] {
            let actual =
                classification_rate(metric, &truth, &prediction, 2, Some(&weights), options)
                    .unwrap();
            assert!(
                (actual - expected).abs() < 1e-12,
                "{metric:?} {actual} != {expected}"
            );
        }
    }

    #[test]
    fn missing_events_and_micro_aggregation() {
        let truth = [0, 0, 1, 1];
        let prediction = [0, 2, 1, 0];
        let macro_estimate = classification_rate(
            Rate::Sensitivity,
            &truth,
            &prediction,
            3,
            None,
            RateOptions::default(),
        )
        .unwrap();
        assert_eq!(macro_estimate, 0.5);
        let options = RateOptions {
            estimator: Estimator::Micro,
            ..Default::default()
        };
        let micro = classification_rate(Rate::DetectionRate, &truth, &prediction, 3, None, options)
            .unwrap();
        assert_eq!(micro, 1.0 / 6.0);
        assert!(
            classification_rate(Rate::Ppv, &[], &[], 2, None, RateOptions::default())
                .unwrap()
                .is_nan()
        );
    }
}
