//! Evaluate speech errors, chrF, and discrete prediction agreement.

use std::borrow::Cow;

use super::{
    benchmark_tasks::collapse_space_runs, count_ngrams, levenshtein, punctuated_words,
    validate_pairs, validate_references, whitespace, Counts,
};
use crate::{MetricError, Result};

#[path = "python_casing.rs"]
mod python_casing;

#[derive(Clone, Copy)]
pub enum SpeechUnit {
    Word,
    Character,
}

/// JiWER 4 default tokenization and Evaluate's silence handling.
pub fn speech_error_rate(
    reference: &[&str],
    prediction: &[&str],
    unit: SpeechUnit,
    concatenate_texts: bool,
) -> Result<f64> {
    validate_pairs(reference, prediction)?;
    let mut edits = 0;
    let mut reference_tokens = 0;
    let mut count = |distance, tokens| {
        edits += distance;
        reference_tokens += tokens;
    };
    for (&reference, &prediction) in reference.iter().zip(prediction) {
        match unit {
            SpeechUnit::Word => {
                let reference = collapse_space_runs(reference);
                let prediction = collapse_space_runs(prediction);
                let a: Vec<_> = reference
                    .split(' ')
                    .filter(|word| !word.is_empty())
                    .collect();
                let b: Vec<_> = prediction
                    .split(' ')
                    .filter(|word| !word.is_empty())
                    .collect();
                count(levenshtein(&a, &b, 1), a.len());
            }
            SpeechUnit::Character => {
                let a: Vec<_> = reference.trim_matches(whitespace).chars().collect();
                let b: Vec<_> = prediction.trim_matches(whitespace).chars().collect();
                count(levenshtein(&a, &b, 1), a.len());
            }
        }
    }
    if reference_tokens == 0 && !concatenate_texts {
        return Err(MetricError::new(
            "speech error rates require reference tokens in per-segment mode",
        ));
    }
    Ok(edits as f64 / reference_tokens.max(1) as f64)
}

/// Fraction of paired integer predictions that agree.
pub fn exact_agreement(left: &[i64], right: &[i64]) -> Result<f64> {
    if left.len() != right.len() {
        return Err(MetricError::new(
            "both prediction vectors must have the same length",
        ));
    }
    Ok(left.iter().zip(right).filter(|(a, b)| a == b).count() as f64 / left.len() as f64)
}

#[derive(Clone, Copy)]
pub struct ChrfOptions {
    pub char_order: usize,
    pub word_order: usize,
    pub beta: f64,
    pub lowercase: bool,
    pub whitespace: bool,
    pub eps_smoothing: bool,
}

impl Default for ChrfOptions {
    fn default() -> Self {
        Self {
            char_order: 6,
            word_order: 0,
            beta: 2.0,
            lowercase: false,
            whitespace: false,
            eps_smoothing: false,
        }
    }
}

fn f_score(statistics: &[Counts], options: ChrfOptions) -> f64 {
    const EPSILON: f64 = 1e-16;
    let factor = options.beta * options.beta;
    let f_beta = |precision: f64, recall: f64, fallback: f64| {
        let denominator = factor * precision + recall;
        if denominator > 0.0 {
            (1.0 + factor) * precision * recall / denominator
        } else {
            fallback
        }
    };
    let (mut precision, mut recall) = (0.0, 0.0);
    let (mut sum, mut effective) = (0.0, 0);
    for &counts in statistics {
        let p = if counts.prediction != 0.0 {
            counts.matched / counts.prediction
        } else {
            EPSILON
        };
        let r = if counts.truth != 0.0 {
            counts.matched / counts.truth
        } else {
            EPSILON
        };
        if options.eps_smoothing {
            sum += f_beta(p, r, EPSILON);
        } else if counts.truth != 0.0 && counts.prediction != 0.0 {
            precision += p;
            recall += r;
            effective += 1;
        }
    }
    if options.eps_smoothing {
        100.0 * sum / statistics.len() as f64
    } else if effective > 0 {
        100.0 * f_beta(precision / effective as f64, recall / effective as f64, 0.0)
    } else {
        0.0
    }
}

fn prepare(text: &str, lowercase: bool) -> Cow<'_, str> {
    if lowercase {
        Cow::Owned(python_casing::lowercase(text))
    } else {
        Cow::Borrowed(text)
    }
}

fn chrf_chars(text: &str, include_whitespace: bool) -> Vec<char> {
    text.chars()
        .filter(|&c| include_whitespace || !whitespace(c))
        .collect()
}

/// SacreBLEU corpus chrF and chrF++ with effective order or epsilon smoothing.
pub fn chrf_score(
    references: &[Vec<&str>],
    predictions: &[&str],
    options: ChrfOptions,
) -> Result<f64> {
    validate_references(references, predictions)?;
    let Some(first) = references.first() else {
        return Err(MetricError::new("chrF needs at least one sentence"));
    };
    if references.iter().any(|row| row.len() != first.len()) {
        return Err(MetricError::new(
            "chrF requires the same number of references for every prediction",
        ));
    }
    let order = options
        .char_order
        .checked_add(options.word_order)
        .ok_or_else(|| MetricError::new("chrF orders exceed the numeric range"))?;
    if (order == 0 && options.eps_smoothing) || !options.beta.powi(2).is_finite() {
        return Err(MetricError::new(
            "chrF requires a finite beta and a positive order with epsilon smoothing",
        ));
    }
    let mut totals = Vec::new();
    totals
        .try_reserve_exact(order)
        .map_err(|_| MetricError::new("chrF orders exceed available memory"))?;
    totals.resize(order, Counts::default());
    let mut best = totals.clone();
    let mut counts = totals.clone();
    for (references, &prediction) in references.iter().zip(predictions) {
        let prediction = prepare(prediction, options.lowercase);
        let pred_chars = chrf_chars(&prediction, options.whitespace);
        let pred_words = if options.word_order > 0 {
            punctuated_words(&prediction)
        } else {
            Vec::new()
        };
        let mut best_score = -1.0;
        for &reference in references {
            let reference = prepare(reference, options.lowercase);
            let ref_chars = chrf_chars(&reference, options.whitespace);
            let (character_counts, word_counts) = counts.split_at_mut(options.char_order);
            count_ngrams(character_counts, &ref_chars, &pred_chars);
            if !word_counts.is_empty() {
                count_ngrams(word_counts, &punctuated_words(&reference), &pred_words);
            }
            for count in &mut counts {
                if count.truth == 0.0 {
                    count.prediction = 0.0;
                }
            }
            let score = f_score(&counts, options);
            if score > best_score {
                best.copy_from_slice(&counts);
                best_score = score;
            }
        }
        for (total, best) in totals.iter_mut().zip(&best) {
            total.truth += best.truth;
            total.prediction += best.prediction;
            total.matched += best.matched;
        }
    }
    Ok(f_score(&totals, options))
}
