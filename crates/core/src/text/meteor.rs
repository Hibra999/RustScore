//! METEOR alignment for caller-tokenized text and explicit lexical mappings.

use crate::{MetricError, Result};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    pub alpha: f64,
    pub beta: f64,
    pub gamma: f64,
    pub stem_pairs: &'a [(&'a str, &'a str)],
    pub synonym_pairs: &'a [(&'a str, &'a str)],
}

impl Default for Options<'_> {
    fn default() -> Self {
        Self {
            alpha: 0.9,
            beta: 3.0,
            gamma: 0.5,
            stem_pairs: &[],
            synonym_pairs: &[],
        }
    }
}

type Synonyms = BTreeMap<String, BTreeSet<String>>;

fn align(
    prediction: &[&str],
    reference: &[&str],
    (pred_matched, ref_matched): (&mut [bool], &mut [bool]),
    matches: &mut Vec<(usize, usize)>,
    eligible: impl Fn(&str, &str) -> bool,
) {
    for (i, &prediction) in prediction.iter().enumerate().rev() {
        if pred_matched[i] {
            continue;
        }
        if let Some((j, _)) = reference
            .iter()
            .enumerate()
            .rev()
            .find(|(j, target)| !ref_matched[*j] && eligible(prediction, target))
        {
            matches.push((i, j));
            pred_matched[i] = true;
            ref_matched[j] = true;
        }
    }
}

fn sentence_score(
    prediction: &[String],
    reference: &[String],
    stems: &BTreeMap<String, String>,
    synonyms: &Synonyms,
    options: Options<'_>,
) -> f64 {
    let prediction: Vec<_> = prediction.iter().map(String::as_str).collect();
    let reference: Vec<_> = reference.iter().map(String::as_str).collect();
    let mut pred_matched = vec![false; prediction.len()];
    let mut ref_matched = vec![false; reference.len()];
    let mut matches = Vec::with_capacity(prediction.len().min(reference.len()));
    align(
        &prediction,
        &reference,
        (&mut pred_matched, &mut ref_matched),
        &mut matches,
        |a, b| a == b,
    );

    let stem = |word| stems.get(word).map_or(word, String::as_str);
    let stem_prediction: Vec<_> = prediction.iter().copied().map(stem).collect();
    let stem_reference: Vec<_> = reference.iter().copied().map(stem).collect();
    if !stems.is_empty() {
        align(
            &stem_prediction,
            &stem_reference,
            (&mut pred_matched, &mut ref_matched),
            &mut matches,
            |a, b| a == b,
        );
    }
    if !synonyms.is_empty() {
        align(
            &stem_prediction,
            &stem_reference,
            (&mut pred_matched, &mut ref_matched),
            &mut matches,
            |prediction, reference| {
                synonyms
                    .get(prediction)
                    .is_some_and(|synonyms| synonyms.contains(reference))
            },
        );
    }
    if matches.is_empty() {
        return 0.0;
    }
    matches.sort_unstable();
    let chunks = 1 + matches
        .windows(2)
        .filter(|pair| pair[1].0 != pair[0].0 + 1 || pair[1].1 != pair[0].1 + 1)
        .count();
    let count = matches.len() as f64;
    let precision = count / prediction.len() as f64;
    let recall = count / reference.len() as f64;
    let f_mean = precision * recall / (options.alpha * precision + (1.0 - options.alpha) * recall);
    let penalty = options.gamma * (chunks as f64 / count).powf(options.beta);
    (1.0 - penalty) * f_mean
}

/// Mean of the best per-reference METEOR score for each tokenized prediction.
/// Synonym pairs are directed from predicted tokens to reference tokens after stemming.
pub fn meteor(
    references: &[Vec<Vec<&str>>],
    prediction: &[Vec<&str>],
    options: Options<'_>,
) -> Result<f64> {
    if references.is_empty()
        || references.len() != prediction.len()
        || references.iter().any(Vec::is_empty)
    {
        return Err(MetricError::new(
            "provide one or more tokenized references per prediction",
        ));
    }
    if !(0.0..=1.0).contains(&options.alpha)
        || !(0.0..=1.0).contains(&options.gamma)
        || !options.beta.is_finite()
        || options.beta < 0.0
    {
        return Err(MetricError::new(
            "METEOR requires alpha and gamma in [0, 1] and finite nonnegative beta",
        ));
    }
    let mut stems = BTreeMap::new();
    for &(word, stem) in options.stem_pairs {
        let stem = stem.to_lowercase();
        if stems
            .insert(word.to_lowercase(), stem.clone())
            .is_some_and(|old| old != stem)
        {
            return Err(MetricError::new(
                "each METEOR token may map to only one stem",
            ));
        }
    }
    let mut synonyms = Synonyms::new();
    for &(word, synonym) in options.synonym_pairs {
        synonyms
            .entry(word.to_lowercase())
            .or_default()
            .insert(synonym.to_lowercase());
    }
    let tokenize = |tokens: &[&str]| {
        tokens
            .iter()
            .map(|token| token.to_lowercase())
            .collect::<Vec<_>>()
    };
    let mut total = 0.0;
    for (references, prediction) in references.iter().zip(prediction) {
        let prediction = tokenize(prediction);
        let best = references
            .iter()
            .map(|reference| {
                sentence_score(
                    &prediction,
                    &tokenize(reference),
                    &stems,
                    &synonyms,
                    options,
                )
            })
            .fold(0.0, f64::max);
        total += best;
    }
    Ok(total / prediction.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligns_explicit_stems_then_directed_synonyms() {
        let refs = [vec![vec!["running", "Car"]]];
        let pred = [vec!["runs", "automobile"]];
        let options = Options {
            stem_pairs: &[("running", "run"), ("runs", "run")],
            synonym_pairs: &[("automobile", "car")],
            ..Options::default()
        };
        assert_eq!(meteor(&refs, &pred, options).unwrap(), 0.9375);
        assert_eq!(meteor(&refs, &pred, Options::default()).unwrap(), 0.0);
    }
}
