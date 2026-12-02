//! Corpus translation and simplification metrics with explicit tokenization.

use super::{bleu_score, ngrams, validate_references, BleuOptions};
use crate::{MetricError, Result};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Tokenization {
    #[default]
    ThirteenA,
    Whitespace,
    Character,
}

fn whitespace(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '\u{1c}'..='\u{1f}')
}

fn separate_pairs(text: &str, matches: impl Fn(char, char) -> bool, punct_first: bool) -> String {
    let mut output = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(first) = chars.next() {
        if let Some(second) = chars.next_if(|&second| matches(first, second)) {
            if punct_first {
                output.extend([' ', first, ' ', second]);
            } else {
                output.extend([first, ' ', second, ' ']);
            }
        } else {
            output.push(first);
        }
    }
    output
}

fn western_punctuation(text: &str) -> String {
    let mut punct = String::with_capacity(text.len());
    for ch in text.chars() {
        if matches!(ch, ' '..='&' | '('..='+' | '/' | ':'..='@' | '['..='`' | '{'..='~') {
            punct.extend([' ', ch, ' ']);
        } else {
            punct.push(ch);
        }
    }
    let separator = |ch| matches!(ch, '.' | ',');
    let punct = separate_pairs(&punct, |a, b| !a.is_ascii_digit() && separator(b), false);
    let punct = separate_pairs(&punct, |a, b| separator(a) && !b.is_ascii_digit(), true);
    separate_pairs(&punct, |a, b| a.is_ascii_digit() && b == '-', false)
}

fn normalized(text: &str) -> String {
    text.split(whitespace)
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

pub(super) fn tokenize(text: &str, tokenization: Tokenization) -> String {
    match tokenization {
        Tokenization::Whitespace => normalized(text),
        Tokenization::Character => {
            let mut output = String::with_capacity(text.len());
            for ch in text.chars().filter(|&ch| !whitespace(ch)) {
                if !output.is_empty() {
                    output.push(' ');
                }
                output.push(ch);
            }
            output
        }
        Tokenization::ThirteenA => {
            let text = text
                .replace("<skipped>", "")
                .replace("-\n", "")
                .replace('\n', " ");
            let text = if text.contains('&') {
                text.replace("&quot;", "\"")
                    .replace("&amp;", "&")
                    .replace("&lt;", "<")
                    .replace("&gt;", ">")
            } else {
                text
            };
            normalized(&western_punctuation(&format!(" {text} ")))
        }
    }
}

/// Google BLEU, or GLEU. Select the best reference per segment and aggregate clipped hits.
pub fn google_bleu(
    references: &[Vec<&str>],
    predictions: &[&str],
    min_len: usize,
    max_len: usize,
    tokenization: Tokenization,
) -> Result<f64> {
    validate_references(references, predictions)?;
    if min_len == 0 || min_len > max_len {
        return Err(MetricError::new("require 1 <= min_len <= max_len"));
    }
    let counts = |length: usize| {
        (min_len..=length.min(max_len))
            .map(|order| length - order + 1)
            .sum::<usize>()
    };
    let mut hits = 0_u128;
    let mut possible = 0_u128;
    for (reference_rows, prediction) in references.iter().zip(predictions) {
        let prediction = tokenize(prediction, tokenization);
        let prediction: Vec<_> = prediction.split_whitespace().collect();
        let predicted_counts: Vec<_> = (min_len..=prediction.len().min(max_len))
            .map(|order| ngrams(&prediction, order))
            .collect();
        let predicted_total = counts(prediction.len());
        let (mut best_hit, mut best_total) = (0, 0);
        for reference in reference_rows {
            let reference = tokenize(reference, tokenization);
            let reference: Vec<_> = reference.split_whitespace().collect();
            let total = predicted_total.max(counts(reference.len()));
            if total == 0 {
                continue;
            }
            let matched: usize = predicted_counts
                .iter()
                .enumerate()
                .map(|(index, predicted)| {
                    ngrams(&reference, min_len + index)
                        .into_iter()
                        .map(|(gram, count)| count.min(predicted.get(gram).copied().unwrap_or(0)))
                        .sum::<usize>()
                })
                .sum();
            if best_total == 0
                || matched as f64 / total as f64 > best_hit as f64 / best_total as f64
            {
                best_hit = matched;
                best_total = total;
            }
        }
        hits += best_hit as u128;
        possible += best_total as u128;
    }
    Ok(if possible == 0 {
        0.0
    } else {
        hits as f64 / possible as f64
    })
}

/// TorchMetrics SacreBLEU with 13a, whitespace, or character tokenization.
pub fn sacre_bleu_score(
    references: &[Vec<&str>],
    predictions: &[&str],
    tokenization: Tokenization,
    lowercase: bool,
    options: BleuOptions<'_>,
) -> Result<f64> {
    validate_references(references, predictions)?;
    let prepare = |text| {
        let text = tokenize(text, tokenization);
        if lowercase {
            text.to_lowercase()
        } else {
            text
        }
    };
    let prepared_predictions: Vec<_> = predictions
        .iter()
        .map(|&sentence| prepare(sentence))
        .collect();
    let prepared_references: Vec<Vec<_>> = references
        .iter()
        .map(|refs| refs.iter().map(|&sentence| prepare(sentence)).collect())
        .collect();
    let predictions = prepared_predictions
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let references = prepared_references
        .iter()
        .map(|refs| refs.iter().map(String::as_str).collect())
        .collect::<Vec<_>>();
    bleu_score(&references, &predictions, options)
}

fn ratio(hit: f64, total: f64) -> f64 {
    if total == 0.0 {
        1.0
    } else {
        hit / total
    }
}

fn harmonic(precision: f64, recall: f64) -> f64 {
    if precision == 0.0 || recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    }
}

fn ordered_ngrams<'a>(tokens: &'a [&'a str], order: usize) -> impl Iterator<Item = &'a [&'a str]> {
    let mut seen = HashSet::new();
    tokens.windows(order).filter(move |&gram| seen.insert(gram))
}

fn sari_order(source: &[&str], prediction: &[&str], references: &[Vec<&str>], order: usize) -> f64 {
    let source_counts = ngrams(source, order);
    let prediction = ngrams(prediction, order);
    let mut reference = HashMap::new();
    for tokens in references {
        for (gram, count) in ngrams(tokens, order) {
            *reference.entry(gram).or_insert(0) += count;
        }
    }
    let weight = references.len() as f64;
    let (mut kept_types, mut keep_precision_sum, mut keep_hits, mut keep_desired) =
        (0.0, 0.0, 0.0, 0.0);
    let (mut deleted_types, mut delete_precision_sum) = (0.0, 0.0);
    for gram in ordered_ngrams(source, order) {
        let source_count = source_counts[gram] as f64 * weight;
        let pred_count = prediction.get(gram).copied().unwrap_or(0) as f64 * weight;
        let ref_count = reference.get(gram).copied().unwrap_or(0) as f64;
        let kept = source_count.min(pred_count);
        let good = kept.min(ref_count);
        if kept > 0.0 {
            kept_types += 1.0;
            keep_precision_sum += good / kept;
        }
        keep_hits += good;
        keep_desired += source_count.min(ref_count);
        let deleted = source_count - kept;
        if deleted > 0.0 {
            deleted_types += 1.0;
            delete_precision_sum += (deleted - ref_count).max(0.0) / deleted;
        }
    }
    let kept = harmonic(
        ratio(keep_precision_sum, kept_types),
        ratio(keep_hits, keep_desired),
    );
    let deleted = ratio(delete_precision_sum, deleted_types);
    let added = prediction
        .keys()
        .filter(|gram| !source_counts.contains_key(*gram));
    let added_good = added
        .clone()
        .filter(|gram| reference.contains_key(**gram))
        .count() as f64;
    let expected_additions = reference
        .keys()
        .filter(|gram| !source_counts.contains_key(*gram))
        .count() as f64;
    let added = harmonic(
        ratio(added_good, added.count() as f64),
        ratio(added_good, expected_additions),
    );
    kept + deleted + added
}

/// SARI with lowercased 13a normalization and a 0–100 scale.
pub fn sari(sources: &[&str], references: &[Vec<&str>], predictions: &[&str]) -> Result<f64> {
    validate_references(references, predictions)?;
    if sources.len() != predictions.len() || sources.is_empty() {
        return Err(MetricError::new(
            "provide a nonempty source, prediction, and reference row for each segment",
        ));
    }
    let normalize = |sentence: &str| tokenize(&sentence.to_lowercase(), Tokenization::ThirteenA);
    let mut total = 0.0;
    for ((source, prediction), refs) in sources.iter().zip(predictions).zip(references) {
        let source = normalize(source);
        let prediction = normalize(prediction);
        let refs: Vec<_> = refs.iter().map(|reference| normalize(reference)).collect();
        // SARI splits on a literal space, so an empty normalized sentence has one empty token.
        let source: Vec<_> = source.split(' ').collect();
        let prediction: Vec<_> = prediction.split(' ').collect();
        let refs: Vec<_> = refs
            .iter()
            .map(|reference| reference.split(' ').collect())
            .collect();
        total += (1..=4)
            .map(|order| sari_order(&source, &prediction, &refs, order))
            .sum::<f64>()
            / 12.0;
    }
    Ok(100.0 * total / sources.len() as f64)
}

fn nist_tokens(text: &str, lowercase: bool, western_lang: bool) -> String {
    let text = text
        .replace("<skipped>", "")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
        .replace("&apos;", "'")
        .replace("&quot;", "\"")
        .replace("&#124;", "|")
        .replace("&#91;", "[")
        .replace("&#93;", "]")
        .replace('\u{2028}', " ");
    if !western_lang {
        return normalized(&text);
    }
    let text = if lowercase { text.to_lowercase() } else { text };
    normalized(&western_punctuation(&format!(" {text} ")))
}

/// NIST MT with information-weighted n-gram precision and the NLTK length penalty.
pub fn nist_mt(
    references: &[Vec<&str>],
    predictions: &[&str],
    n: usize,
    lowercase: bool,
    western_lang: bool,
) -> Result<f64> {
    validate_references(references, predictions)?;
    if n == 0 {
        return Err(MetricError::new("NIST requires a positive n-gram order"));
    }
    let prepare = |text: &str| nist_tokens(text, lowercase, western_lang);
    let prediction_texts: Vec<_> = predictions.iter().map(|text| prepare(text)).collect();
    let reference_texts: Vec<Vec<_>> = references
        .iter()
        .map(|refs| refs.iter().map(|text| prepare(text)).collect())
        .collect();
    let predictions: Vec<Vec<_>> = prediction_texts
        .iter()
        .map(|text| text.split_whitespace().collect())
        .collect();
    let references: Vec<Vec<Vec<_>>> = reference_texts
        .iter()
        .map(|refs| {
            refs.iter()
                .map(|text| text.split_whitespace().collect())
                .collect()
        })
        .collect();
    if predictions.iter().map(Vec::len).max().unwrap_or(0) < n {
        return Err(MetricError::new(
            "NIST requires at least one predicted n-gram of the highest order",
        ));
    }

    let mut frequencies = HashMap::<&[&str], usize>::new();
    let mut reference_words = 0_usize;
    for tokens in references.iter().flatten() {
        reference_words += tokens.len();
        for order in 1..=n.min(tokens.len()) {
            for gram in tokens.windows(order) {
                *frequencies.entry(gram).or_default() += 1;
            }
        }
    }
    let information: HashMap<_, _> = frequencies
        .iter()
        .map(|(&gram, &count)| {
            let prefix = frequencies
                .get(&gram[..gram.len() - 1])
                .copied()
                .unwrap_or(reference_words);
            (
                gram,
                (prefix as f64 / count as f64).ln() / std::f64::consts::LN_2,
            )
        })
        .collect();

    let mut precision = 0.0;
    let (mut ref_len, mut pred_len) = (0.0, 0.0);
    for order in 1..=n {
        let (mut numerator, mut denominator) = (0.0, 0.0);
        for (prediction, reference_rows) in predictions.iter().zip(&references) {
            let predicted_counts = ngrams(prediction, order);
            let grams: Vec<_> = ordered_ngrams(prediction, order).collect();
            let mut best = (0.0, 0);
            for reference in reference_rows {
                let reference_counts = ngrams(reference, order);
                let gain: f64 = grams
                    .iter()
                    .filter_map(|&gram| {
                        let reference_count = *reference_counts.get(gram)?;
                        Some(reference_count.min(predicted_counts[gram]) as f64 * information[gram])
                    })
                    .sum();
                // When precision ties, NLTK chooses the longer reference for the penalty.
                best = if (gain, reference.len()) > best {
                    (gain, reference.len())
                } else {
                    best
                };
            }
            numerator += best.0;
            denominator += prediction.len().saturating_sub(order - 1) as f64;
            ref_len += best.1 as f64;
            pred_len += prediction.len() as f64;
        }
        precision += numerator / denominator;
    }
    if ref_len == 0.0 {
        return Err(MetricError::new(
            "NIST length penalty requires a nonempty reference",
        ));
    }
    let length_ratio = pred_len / ref_len;
    let penalty = if length_ratio < 1.0 {
        let beta = 0.5_f64.ln() / 1.5_f64.ln().powi(2);
        (beta * length_ratio.ln().powi(2)).exp()
    } else {
        1.0
    };
    Ok(precision * penalty)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thirteen_a_keeps_decimals_and_removes_hyphenation() {
        assert_eq!(
            tokenize(
                "a&lt;b costs $3.88; co-\noperate, now!",
                Tokenization::ThirteenA
            ),
            "a < b costs $ 3.88 ; cooperate , now !"
        );
    }

    #[test]
    fn google_bleu_uses_clipped_counts_and_best_references() {
        let refs = [
            vec!["the cat is on the mat", "spare reference"],
            vec!["we read two books"],
        ];
        assert_eq!(
            google_bleu(
                &refs,
                &["the the the the the the the", "we read two books"],
                1,
                4,
                Tokenization::ThirteenA
            )
            .unwrap(),
            12.0 / 32.0
        );
    }

    #[test]
    fn sari_matches_the_evaluate_example_and_handles_empty_sentences() {
        let refs = [vec![
            "About 95 species are currently known .",
            "About 95 species are now accepted .",
            "95 species are now accepted .",
        ]];
        let score = sari(
            &["About 95 species are currently accepted ."],
            &refs,
            &["About 95 you now get in ."],
        )
        .unwrap();
        assert!((score - 26.953601953601954).abs() < 1e-12);
        assert_eq!(sari(&[""], &[vec![""]], &[""]).unwrap(), 100.0);
    }

    #[test]
    fn nist_uses_western_xml_and_requires_each_requested_order() {
        let truth = [vec!["cat &amp; dog"]];
        assert!(
            (nist_mt(&truth, &["cat & dog"], 2, false, true).unwrap() - 3.0_f64.log2()).abs()
                < 1e-14
        );
        assert!(nist_mt(&truth, &["short"], 2, false, true).is_err());
    }
}
