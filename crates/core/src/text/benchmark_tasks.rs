//! Deterministic retrieval, transcription and translation scores for benchmark suites.

use super::translation::{tokenize, Tokenization};
use super::{levenshtein, ngrams, validate_pairs, whitespace};
use crate::{pairwise::torch::unit_rows, MetricError, Result};
use std::collections::HashMap;

fn centered_unit_rows(embeddings: &[Vec<f64>], width: usize) -> Result<Vec<Vec<f64>>> {
    let mut mean = vec![0.0; width];
    let mut centered = Vec::with_capacity(embeddings.len());
    for row in embeddings {
        if row.len() != width {
            return Err(MetricError::new(
                "embedding matrices must share a common nonzero width",
            ));
        }
        let row: Vec<_> = row.iter().map(|&value| f64::from(value as f32)).collect();
        for (mean, &value) in mean.iter_mut().zip(&row) {
            if !value.is_finite() {
                return Err(MetricError::new(
                    "embeddings must fit within finite float32",
                ));
            }
            *mean += value;
        }
        centered.push(row);
    }
    for mean in &mut mean {
        *mean /= embeddings.len() as f64;
    }
    for row in &mut centered {
        for (component, mean) in row.iter_mut().zip(&mean) {
            *component -= mean;
        }
    }
    Ok(unit_rows(&centered))
}

/// Fraction of aligned targets in the top ten cosine neighbors after separate mean centering.
/// Equal distances are ordered by target row index. Zero-norm rows rank last.
pub fn indic_precision_at_10(reference: &[Vec<f64>], prediction: &[Vec<f64>]) -> Result<f64> {
    let width = reference.first().map_or(0, Vec::len);
    if width == 0 || reference.len() != prediction.len() {
        return Err(MetricError::new(
            "provide one reference vector per prediction with nonzero width",
        ));
    }
    let reference = centered_unit_rows(reference, width)?;
    let prediction = centered_unit_rows(prediction, width)?;
    let mut matched = 0;
    for (index, query) in prediction.iter().enumerate() {
        let distance = |candidate: &[f64]| {
            let dot = query.iter().zip(candidate).map(|(a, b)| a * b).sum::<f64>();
            if dot.is_nan() {
                f64::INFINITY
            } else {
                (1.0 - dot).clamp(0.0, 2.0)
            }
        };
        let correct = distance(&reference[index]);
        let mut better = 0;
        for (candidate, row) in reference.iter().enumerate() {
            if candidate != index {
                let other = distance(row);
                better += usize::from(other < correct || (other == correct && candidate < index));
                if better == 10 {
                    break;
                }
            }
        }
        matched += usize::from(better < 10);
    }
    Ok(matched as f64 / prediction.len() as f64)
}

pub(super) fn collapse_space_runs(text: &str) -> String {
    let text = text.trim_matches(whitespace);
    let mut chars = text.chars().peekable();
    let mut result = String::with_capacity(text.len());
    while let Some(ch) = chars.next() {
        if whitespace(ch) && chars.next_if(|&next| whitespace(next)).is_some() {
            while chars.next_if(|&next| whitespace(next)).is_some() {}
            result.push(' ');
        } else {
            result.push(ch);
        }
    }
    result
}

/// XTREME-S micro WER and CER under JiWER 4 transforms and sentence boundaries.
/// In corpus mode, a silent reference corpus returns the count of inserted tokens.
pub fn xtreme_s_asr(
    reference: &[&str],
    prediction: &[&str],
    concatenate_texts: bool,
) -> Result<(f64, f64)> {
    validate_pairs(reference, prediction)?;
    let mut word_errors = 0;
    let mut character_errors = 0;
    let mut reference_words = 0;
    let mut reference_chars = 0;
    for (&truth, &prediction) in reference.iter().zip(prediction) {
        let a = collapse_space_runs(truth);
        let b = collapse_space_runs(prediction);
        let a: Vec<_> = a.split(' ').filter(|word| !word.is_empty()).collect();
        let b: Vec<_> = b.split(' ').filter(|word| !word.is_empty()).collect();
        word_errors += levenshtein(&a, &b, 1);
        reference_words += a.len();

        let a: Vec<_> = truth.trim_matches(whitespace).chars().collect();
        let b: Vec<_> = prediction.trim_matches(whitespace).chars().collect();
        character_errors += levenshtein(&a, &b, 1);
        reference_chars += a.len();
    }
    let rate = |edits: usize, references: usize| {
        if references == 0 && !concatenate_texts {
            Err(MetricError::new(
                "per-segment XTREME-S error rates require a nonempty reference corpus",
            ))
        } else {
            Ok(edits as f64 / references.max(1) as f64)
        }
    };
    Ok((
        rate(word_errors, reference_words)?,
        rate(character_errors, reference_chars)?,
    ))
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum BleuSmoothing {
    None,
    #[default]
    Exp,
    Floor(f64),
    AddK(f64),
}

/// CoVoST2 corpus BLEU on a 0–100 scale with the SacreBLEU smoothing conventions.
pub fn covost2_bleu(
    reference: &[&str],
    prediction: &[&str],
    tokenization: Tokenization,
    lowercase: bool,
    smoothing: BleuSmoothing,
    use_effective_order: bool,
) -> Result<f64> {
    let reference: Vec<_> = reference.iter().map(std::slice::from_ref).collect();
    standard_corpus_bleu(
        &reference,
        prediction,
        tokenization,
        lowercase,
        smoothing,
        use_effective_order,
    )
}

/// SacreBLEU score with nearest reference lengths and maximum clipped n-gram frequencies.
pub fn standard_corpus_bleu(
    references: &[&[&str]],
    prediction: &[&str],
    tokenization: Tokenization,
    lowercase: bool,
    smoothing: BleuSmoothing,
    use_effective_order: bool,
) -> Result<f64> {
    if references.is_empty()
        || references.len() != prediction.len()
        || references.iter().any(|row| row.is_empty())
    {
        return Err(MetricError::new(
            "BLEU requires a nonempty corpus and one or more references per prediction",
        ));
    }
    if let BleuSmoothing::Floor(value) | BleuSmoothing::AddK(value) = smoothing {
        if !value.is_finite() || value < 0.0 {
            return Err(MetricError::new(
                "BLEU smoothing value must be finite and nonnegative",
            ));
        }
    }
    let prepare = |text: &str| {
        let text = text.trim_end_matches(whitespace);
        if lowercase {
            tokenize(&text.to_lowercase(), tokenization)
        } else {
            tokenize(text, tokenization)
        }
    };
    let mut matches = [0.0; 4];
    let mut totals = [0.0; 4];
    let mut truth_length = 0;
    let mut pred_length = 0;
    for (&truth, &prediction) in references.iter().zip(prediction) {
        let truth: Vec<_> = truth.iter().map(|sentence| prepare(sentence)).collect();
        let prediction = prepare(prediction);
        let prediction: Vec<_> = prediction.split_whitespace().collect();
        let truth: Vec<Vec<_>> = truth
            .iter()
            .map(|sentence| sentence.split_whitespace().collect())
            .collect();
        truth_length += truth
            .iter()
            .map(Vec::len)
            .min_by_key(|&length| (length.abs_diff(prediction.len()), length))
            .expect("reference groups are nonempty");
        pred_length += prediction.len();
        for order in 1..=4.min(prediction.len()) {
            let mut expected = HashMap::new();
            for truth in &truth {
                for (gram, count) in ngrams(truth, order) {
                    let maximum = expected.entry(gram).or_default();
                    *maximum = count.max(*maximum);
                }
            }
            let overlap: usize = ngrams(&prediction, order)
                .into_iter()
                .map(|(gram, count)| count.min(expected.get(gram).copied().unwrap_or_default()))
                .sum();
            matches[order - 1] += overlap as f64;
            totals[order - 1] += (prediction.len() - order + 1) as f64;
        }
    }
    if matches[0] == 0.0 {
        return Ok(0.0);
    }
    let mut log_precision = 0.0;
    let mut effective_order = 4;
    let mut smooth_factor = 1.0;
    for index in 0..4 {
        let (mut clipped, mut total) = (matches[index], totals[index]);
        if index > 0 {
            if let BleuSmoothing::AddK(value) = smoothing {
                clipped += value;
                total += value;
            }
        }
        if total == 0.0 {
            if use_effective_order {
                break;
            }
            return Ok(0.0);
        }
        if use_effective_order {
            effective_order = index + 1;
        }
        let numerator = if clipped > 0.0 {
            clipped
        } else {
            match smoothing {
                BleuSmoothing::Exp => {
                    smooth_factor *= 2.0;
                    1.0 / smooth_factor
                }
                BleuSmoothing::Floor(value) => value,
                _ => return Ok(0.0),
            }
        };
        log_precision += (numerator / total).ln();
    }
    let log_penalty = (1.0 - truth_length as f64 / pred_length as f64).min(0.0);
    Ok(100.0 * (log_penalty + log_precision / effective_order as f64).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transcriptions_apply_distinct_word_and_character_transforms() {
        let scores = xtreme_s_asr(&["a\tx", "  y   z "], &["a x", " y z "], false).unwrap();
        assert_eq!(scores, (2.0 / 3.0, 3.0 / 8.0));
        assert_eq!(xtreme_s_asr(&[""], &["a b"], true).unwrap(), (2.0, 3.0));
    }

    #[test]
    fn covost2_respects_effective_order_and_uses_hundred_point_scale() {
        let score = |effective| {
            covost2_bleu(
                &["a b"],
                &["a b"],
                Tokenization::ThirteenA,
                false,
                BleuSmoothing::Exp,
                effective,
            )
            .unwrap()
        };
        assert_eq!(score(false), 0.0);
        assert_eq!(score(true), 100.0);
    }
}
