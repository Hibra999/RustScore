//! Deterministic text accuracy, edit-distance, and translation metrics.

use crate::{MetricError, Result};
use std::collections::HashMap;
use std::hash::Hash;

pub mod benchmark_tasks;
pub mod evaluate_13;
pub mod evaluate_16;
pub mod meteor;
pub mod sequence;
pub mod translation;

fn validate_pairs(truth: &[&str], prediction: &[&str]) -> Result<()> {
    if truth.len() != prediction.len() {
        return Err(MetricError::new(
            "reference and prediction corpora must have the same length",
        ));
    }
    Ok(())
}

fn levenshtein<T: Eq>(a: &[T], b: &[T], substitution_cost: usize) -> usize {
    let (rows, columns) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut costs: Vec<_> = (0..=columns.len()).collect();
    let substitution_cost = substitution_cost.min(2);
    for (r, token) in rows.iter().enumerate() {
        let mut diagonal = costs[0];
        costs[0] = r + 1;
        for (c, other) in columns.iter().enumerate() {
            let above = costs[c + 1];
            let adjacent = costs[c].min(above) + 1;
            costs[c + 1] =
                adjacent.min(diagonal + if token == other { 0 } else { substitution_cost });
            diagonal = above;
        }
    }
    costs[columns.len()]
}

/// One Levenshtein distance per sentence, over Unicode code points.
pub fn edit_distance(
    truth: &[&str],
    prediction: &[&str],
    substitution_cost: usize,
) -> Result<Vec<usize>> {
    validate_pairs(truth, prediction)?;
    Ok(truth
        .iter()
        .zip(prediction)
        .map(|(truth, prediction)| {
            let a: Vec<_> = truth.chars().collect();
            let b: Vec<_> = prediction.chars().collect();
            levenshtein(&a, &b, substitution_cost)
        })
        .collect())
}

#[derive(Clone, Copy, Debug)]
pub enum SpeechMetric {
    WordErrorRate,
    CharErrorRate,
    MatchErrorRate,
    WordInformationPreserved,
    WordInformationLost,
}

fn whitespace(ch: char) -> bool {
    ch.is_whitespace() || ('\u{001c}'..='\u{001f}').contains(&ch)
}

fn words(sentence: &str) -> Vec<&str> {
    sentence
        .split(whitespace)
        .filter(|part| !part.is_empty())
        .collect()
}

/// Corpus-level error and information scores using TorchMetrics denominators.
pub fn speech_score(truth: &[&str], prediction: &[&str], metric: SpeechMetric) -> Result<f64> {
    validate_pairs(truth, prediction)?;
    if matches!(metric, SpeechMetric::CharErrorRate) {
        let edits: f64 = edit_distance(truth, prediction, 1)?
            .into_iter()
            .map(|n| n as f64)
            .sum();
        let chars: f64 = truth.iter().map(|text| text.chars().count() as f64).sum();
        return Ok(edits / chars);
    }
    let (mut edits, mut ref_words, mut pred_words, mut longest) = (0.0, 0.0, 0.0, 0.0);
    for (&a, &b) in truth.iter().zip(prediction) {
        let a = words(a);
        let b = words(b);
        edits += levenshtein(&a, &b, 1) as f64;
        ref_words += a.len() as f64;
        pred_words += b.len() as f64;
        longest += a.len().max(b.len()) as f64;
    }
    Ok(match metric {
        SpeechMetric::WordErrorRate => edits / ref_words,
        SpeechMetric::MatchErrorRate => edits / longest,
        SpeechMetric::WordInformationPreserved | SpeechMetric::WordInformationLost => {
            let preserved = longest - edits;
            let wip = (preserved / ref_words) * (preserved / pred_words);
            if matches!(metric, SpeechMetric::WordInformationLost) {
                1.0 - wip
            } else {
                wip
            }
        }
        SpeechMetric::CharErrorRate => unreachable!("character scoring returns early"),
    })
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ExactMatchOptions {
    pub ignore_case: bool,
    pub ignore_punctuation: bool,
    pub ignore_numbers: bool,
}

/// Mean exact equality, optionally normalizing case and removing ASCII punctuation or digits.
pub fn exact_match(truth: &[&str], prediction: &[&str], options: ExactMatchOptions) -> Result<f64> {
    validate_pairs(truth, prediction)?;
    let normalize = |value: &str| -> String {
        let value = if options.ignore_case {
            value.to_lowercase()
        } else {
            value.to_owned()
        };
        value
            .chars()
            .filter(|ch| {
                !(options.ignore_punctuation && ch.is_ascii_punctuation()
                    || options.ignore_numbers && ch.is_ascii_digit())
            })
            .collect()
    };
    let matches = truth
        .iter()
        .zip(prediction)
        .filter(|(a, b)| {
            if options.ignore_case || options.ignore_punctuation || options.ignore_numbers {
                normalize(a) == normalize(b)
            } else {
                a == b
            }
        })
        .count();
    Ok(matches as f64 / truth.len() as f64)
}

fn validate_references(truth: &[Vec<&str>], prediction: &[&str]) -> Result<()> {
    if truth.len() != prediction.len() || truth.iter().any(Vec::is_empty) {
        return Err(MetricError::new(
            "provide one or more references for every prediction",
        ));
    }
    Ok(())
}

fn ngrams<T: Eq + Hash>(tokens: &[T], order: usize) -> HashMap<&[T], usize> {
    let mut counts = HashMap::new();
    for gram in tokens.windows(order) {
        *counts.entry(gram).or_insert(0) += 1;
    }
    counts
}

#[derive(Clone, Copy, Debug)]
pub struct BleuOptions<'a> {
    pub n_gram: usize,
    pub smooth: bool,
    pub weights: Option<&'a [f64]>,
}

impl Default for BleuOptions<'_> {
    fn default() -> Self {
        Self {
            n_gram: 4,
            smooth: false,
            weights: None,
        }
    }
}

/// Corpus BLEU with TorchMetrics whitespace tokenization and closest-reference lengths.
pub fn bleu_score(
    truth: &[Vec<&str>],
    prediction: &[&str],
    options: BleuOptions<'_>,
) -> Result<f64> {
    validate_references(truth, prediction)?;
    if options.n_gram == 0
        || options.weights.is_some_and(|weights| {
            weights.len() != options.n_gram || weights.iter().any(|w| !w.is_finite() || *w < 0.0)
        })
    {
        return Err(MetricError::new(
            "BLEU requires a positive order and matching finite nonnegative weights",
        ));
    }
    let hypotheses: Vec<_> = prediction.iter().map(|text| words(text)).collect();
    if hypotheses.iter().map(Vec::len).max().unwrap_or(0) < options.n_gram {
        return Ok(0.0);
    }
    let mut ref_len = 0.0;
    let mut pred_len = 0.0;
    let mut matched = vec![0.0; options.n_gram];
    let mut total = vec![0.0; options.n_gram];
    for (row, predicted) in truth.iter().zip(hypotheses) {
        let references: Vec<_> = row.iter().map(|text| words(text)).collect();
        let closest = references
            .iter()
            .min_by_key(|row| row.len().abs_diff(predicted.len()))
            .expect("at least one reference was validated");
        ref_len += closest.len() as f64;
        pred_len += predicted.len() as f64;
        for order in 1..=options.n_gram.min(predicted.len()) {
            let mut best = HashMap::new();
            for reference in &references {
                for (gram, count) in ngrams(reference, order) {
                    let current = best.entry(gram).or_insert(0);
                    *current = count.max(*current);
                }
            }
            for (gram, count) in ngrams(&predicted, order) {
                matched[order - 1] += count.min(best.get(gram).copied().unwrap_or(0)) as f64;
                total[order - 1] += count as f64;
            }
        }
    }
    if matched.contains(&0.0) {
        return Ok(0.0);
    }
    let mut log_score = 0.0;
    for (index, (hit, count)) in matched.into_iter().zip(total).enumerate() {
        let smooth = f64::from(options.smooth && index > 0);
        let precision = (hit + smooth) / (count + smooth);
        let weight = options
            .weights
            .map_or(1.0 / options.n_gram as f64, |w| w[index]);
        log_score += weight * precision.ln();
    }
    let penalty = (1.0_f64 - ref_len / pred_len).min(0.0);
    Ok((log_score + penalty).exp())
}

#[derive(Clone, Copy, Debug)]
pub struct ChrfOptions {
    pub n_char_order: usize,
    pub n_word_order: usize,
    pub beta: f64,
    pub lowercase: bool,
    pub whitespace: bool,
}

impl Default for ChrfOptions {
    fn default() -> Self {
        Self {
            n_char_order: 6,
            n_word_order: 2,
            beta: 2.0,
            lowercase: false,
            whitespace: false,
        }
    }
}

#[derive(Debug)]
pub struct ChrfScore {
    pub corpus: f64,
    pub sentences: Vec<f64>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Counts {
    matched: f64,
    truth: f64,
    prediction: f64,
}

/// TorchMetrics chrF, averaging F-scores over all requested n-gram orders.
pub fn chrf_score(
    truth: &[Vec<&str>],
    prediction: &[&str],
    options: ChrfOptions,
) -> Result<ChrfScore> {
    validate_references(truth, prediction)?;
    let beta_squared = options.beta.powi(2);
    if options.n_char_order == 0 || options.beta < 0.0 || !beta_squared.is_finite() {
        return Err(MetricError::new(
            "chrF requires a positive character order and a finite nonnegative beta",
        ));
    }
    let order = options
        .n_char_order
        .checked_add(options.n_word_order)
        .ok_or_else(|| MetricError::new("chrF orders exceed the numeric range"))?;
    let mut totals = Vec::new();
    totals
        .try_reserve_exact(order)
        .map_err(|_| MetricError::new("chrF orders exceed available memory"))?;
    totals.resize(order, Counts::default());
    let f_score = |counts: &[Counts]| {
        counts
            .iter()
            .map(|entry| {
                if entry.matched == 0.0 {
                    return 0.0;
                }
                let p = entry.matched / entry.prediction;
                let r = entry.matched / entry.truth;
                (1.0 + beta_squared) * p * r / (beta_squared * p + r).max(1e-16)
            })
            .sum::<f64>()
            / order as f64
    };
    let mut sentences = Vec::with_capacity(prediction.len());
    for (references, &hypothesis) in truth.iter().zip(prediction) {
        let lower = options.lowercase.then(|| hypothesis.to_lowercase());
        let hypothesis = lower.as_deref().unwrap_or(hypothesis);
        let hyp_chars = characters(hypothesis, options.whitespace);
        let hyp_words = punctuated_words(hypothesis);
        let mut best = 0.0;
        let mut counts_best = vec![Counts::default(); order];
        let mut counts = vec![Counts::default(); order];
        for &reference in references {
            let lower = options.lowercase.then(|| reference.to_lowercase());
            let reference = lower.as_deref().unwrap_or(reference);
            let ref_chars = characters(reference, options.whitespace);
            let ref_words = punctuated_words(reference);
            let (chars, words) = counts.split_at_mut(options.n_char_order);
            count_ngrams(chars, &ref_chars, &hyp_chars);
            count_ngrams(words, &ref_words, &hyp_words);
            let score = f_score(&counts);
            if score > best {
                best = score;
                counts_best.copy_from_slice(&counts);
            }
        }
        for (index, (total, best)) in totals.iter_mut().zip(counts_best).enumerate() {
            total.truth += best.truth;
            total.matched += best.matched;
            let windows = if index < options.n_char_order {
                hyp_chars.len().saturating_sub(index)
            } else {
                hyp_words.len().saturating_sub(index - options.n_char_order)
            };
            total.prediction += windows as f64;
        }
        sentences.push(best);
    }
    Ok(ChrfScore {
        corpus: f_score(&totals),
        sentences,
    })
}

fn count_ngrams<T: Eq + Hash>(counts: &mut [Counts], truth: &[T], prediction: &[T]) {
    for (index, count) in counts.iter_mut().enumerate() {
        let order = index + 1;
        let mut hits = 0;
        if order <= truth.len().min(prediction.len()) {
            let available = ngrams(truth, order);
            hits = ngrams(prediction, order)
                .into_iter()
                .map(|(gram, count)| count.min(available.get(gram).copied().unwrap_or(0)))
                .sum();
        }
        *count = Counts {
            matched: hits as f64,
            truth: truth.len().saturating_sub(index) as f64,
            prediction: prediction.len().saturating_sub(index) as f64,
        };
    }
}

fn characters(text: &str, whitespace_sensitive: bool) -> Vec<char> {
    if whitespace_sensitive {
        text.chars().collect()
    } else {
        text.trim_matches(whitespace)
            .chars()
            .filter(|&ch| ch != ' ')
            .collect()
    }
}

fn punctuated_words(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    for word in words(text) {
        let bytes = word.as_bytes();
        if bytes.len() > 1 && bytes[bytes.len() - 1].is_ascii_punctuation() {
            let (word, tail) = word.split_at(bytes.len() - 1);
            parts.extend([word, tail]);
        } else if bytes.len() > 1 && bytes[0].is_ascii_punctuation() {
            let (head, word) = word.split_at(1);
            parts.extend([head, word]);
        } else {
            parts.push(word);
        }
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn edit_and_char_error_use_unicode_scalars_and_count_whitespace() {
        assert_eq!(
            edit_distance(&["kitten", "Éa"], &["sitting", "Àa"], 1).unwrap(),
            [3, 1]
        );
        assert_eq!(edit_distance(&["é"], &["e\u{0301}"], 2).unwrap(), [3]);
        close(
            speech_score(&["é a"], &["éa!"], SpeechMetric::CharErrorRate).unwrap(),
            2.0 / 3.0,
        );
        assert!(edit_distance(&["one"], &[], 1).is_err());
    }

    #[test]
    fn speech_rates_preserve_torchmetrics_denominators() {
        let truth = ["a b c", "d e f g"];
        let prediction = ["b a c", "d e extras x g"];
        close(
            speech_score(&truth, &prediction, SpeechMetric::WordErrorRate).unwrap(),
            4.0 / 7.0,
        );
        close(
            speech_score(&truth, &prediction, SpeechMetric::MatchErrorRate).unwrap(),
            0.5,
        );
        close(
            speech_score(&truth, &prediction, SpeechMetric::WordInformationPreserved).unwrap(),
            2.0 / 7.0,
        );
        close(
            speech_score(&truth, &prediction, SpeechMetric::WordInformationLost).unwrap(),
            5.0 / 7.0,
        );
        assert_eq!(
            speech_score(&[""], &["hello"], SpeechMetric::WordErrorRate).unwrap(),
            f64::INFINITY
        );
        assert!(speech_score(&[""], &[""], SpeechMetric::WordErrorRate)
            .unwrap()
            .is_nan());
        close(
            speech_score(&["a\u{001c}b"], &["a\tb"], SpeechMetric::WordErrorRate).unwrap(),
            0.0,
        );
    }

    #[test]
    fn exact_match_combines_flags_without_removing_whitespace() {
        let options = ExactMatchOptions {
            ignore_case: true,
            ignore_punctuation: true,
            ignore_numbers: true,
        };
        close(
            exact_match(&["Hello, 42!", "ABC?"], &["hello ", "xyz2"], options).unwrap(),
            0.5,
        );
        close(exact_match(&["hello "], &["hello"], options).unwrap(), 0.0);
        close(exact_match(&["café"], &["CAFÉ"], options).unwrap(), 1.0);
    }

    #[test]
    fn bleu_clips_orders_and_uses_the_first_closest_reference() {
        let references = [vec!["the cat is on the mat"]];
        close(
            bleu_score(&references, &["the cat is on the rug"], Default::default()).unwrap(),
            (1.0_f64 / 3.0).powf(0.25),
        );
        close(
            bleu_score(
                &references,
                &["the cat"],
                BleuOptions {
                    smooth: true,
                    ..Default::default()
                },
            )
            .unwrap(),
            0.0,
        );
        let references = [vec!["a b c d", "a b"]];
        close(
            bleu_score(
                &references,
                &["a b c"],
                BleuOptions {
                    n_gram: 2,
                    ..Default::default()
                },
            )
            .unwrap(),
            (-1.0_f64 / 3.0).exp(),
        );
        assert!(bleu_score(&[vec![]], &["a"], Default::default()).is_err());
    }

    #[test]
    fn chrf_includes_unavailable_orders_and_chooses_best_reference() {
        let options = ChrfOptions {
            n_char_order: 2,
            n_word_order: 0,
            ..Default::default()
        };
        let score = chrf_score(&[vec!["ddd", "abd"]], &["abc"], options).unwrap();
        close(score.corpus, 7.0 / 12.0);
        close(score.sentences[0], 7.0 / 12.0);
        close(
            chrf_score(&[vec!["abd"]], &["abc"], Default::default())
                .unwrap()
                .corpus,
            7.0 / 48.0,
        );
        let options = ChrfOptions {
            n_char_order: 1,
            n_word_order: 1,
            lowercase: true,
            ..Default::default()
        };
        close(
            chrf_score(&[vec!["Hola!"]], &["HOLA !"], options)
                .unwrap()
                .corpus,
            1.0,
        );
    }
}
