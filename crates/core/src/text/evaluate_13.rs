//! Deterministic answer and text-simplification protocols from Evaluate.

use super::{benchmark_tasks, translation};
use crate::text_overlap::{answer_tokens, best_answer, AnswerScore};
use crate::{MetricError, Result};

// MATH benchmark normalization protocol: Dan Hendrycks, 2021, MIT.
// https://github.com/hendrycks/math/blob/940d1bf8d976b7e2afa9059a52350ffcdc880c1c/modeling/math_equivalence.py
fn latex_groups(input: &str, command: &str, fraction: bool) -> Option<String> {
    let mut spans = input.split(command);
    let mut result = spans.next()?.to_owned();
    for span in spans {
        let mut tail = span.chars();
        let first = tail.next()?;
        result.push_str(command);
        if first == '{' {
            result.push_str(span);
            continue;
        }
        result.extend(['{', first, '}']);
        if fraction {
            let Some(second) = tail.next() else {
                return Some(input.to_owned());
            };
            if second == '{' {
                result.push('{');
            } else {
                result.extend(['{', second, '}']);
            }
        }
        result.push_str(tail.as_str());
    }
    Some(result)
}

fn canonical_integer(integer: &str) -> bool {
    if integer == "0" {
        return true;
    }
    let digits = integer.strip_prefix('-').unwrap_or(integer);
    !digits.is_empty()
        && digits.len() <= 4300
        && !digits.starts_with('0')
        && digits.bytes().all(|digit| digit.is_ascii_digit())
}

fn math_notation(input: &str) -> Option<String> {
    let changes = [
        ("\n", ""),
        (r"\!", ""),
        (r"\\", r"\"),
        ("tfrac", "frac"),
        ("dfrac", "frac"),
        (r"\left", ""),
        (r"\right", ""),
        (r"^{\circ}", ""),
        (r"^\circ", ""),
        (r"\$", ""),
    ];
    let mut normalized = changes
        .into_iter()
        .fold(input.to_owned(), |value, (before, after)| {
            value.replace(before, after)
        });
    if let Some((value, units)) = normalized.split_once(r"\text{ ") {
        if units.contains(r"\text{ ") {
            return None;
        }
        normalized.truncate(value.len());
    }
    normalized = normalized
        .replace(r"\%", "")
        .replace(" .", " 0.")
        .replace("{.", "{0.");
    if normalized.starts_with('.') {
        normalized.insert(0, '0');
    }
    if let Some((left, right)) = normalized.split_once('=') {
        if left.chars().count() <= 2 && !right.contains('=') {
            normalized = right.to_owned();
        }
    }
    normalized = latex_groups(&normalized, r"\sqrt", false)?.replace(' ', "");
    normalized = latex_groups(&normalized, r"\frac", true)?;
    if normalized == "0.5" {
        return Some(r"\frac{1}{2}".to_owned());
    }
    if let Some((left, right)) = normalized.split_once('/') {
        if canonical_integer(left) && canonical_integer(right) {
            return Some(format!(r"\frac{{{left}}}{{{right}}}"));
        }
    }
    Some(normalized)
}

/// Fraction of MATH answer strings which agree after the benchmark's notation rules.
pub fn competition_math(truth: &[Option<&str>], prediction: &[Option<&str>]) -> Result<f64> {
    if truth.is_empty() || truth.len() != prediction.len() {
        return Err(MetricError::new(
            "competition MATH requires paired nonempty answer vectors",
        ));
    }
    let matched = truth
        .iter()
        .zip(prediction)
        .filter(|(left, right)| match (left, right) {
            (Some(left), Some(right)) => match (math_notation(left), math_notation(right)) {
                (Some(a), Some(b)) => a == b,
                _ => left == right,
            },
            _ => left == right,
        })
        .count();
    Ok(matched as f64 / truth.len() as f64)
}

#[derive(Clone, Copy, Debug)]
pub struct WikiSplitScores {
    pub sari: f64,
    pub sacrebleu: f64,
    pub exact: f64,
}

/// WikiSplit SARI, multilingual corpus BLEU with 13a, and normalized exact-match rate.
pub fn wiki_split(
    sources: &[&str],
    truth: &[Vec<&str>],
    prediction: &[&str],
) -> Result<WikiSplitScores> {
    let sari = translation::sari(sources, truth, prediction)?;
    let references: Vec<_> = truth.iter().map(Vec::as_slice).collect();
    let reference_count = references[0].len();
    if references.iter().any(|row| row.len() != reference_count) {
        return Err(MetricError::new(
            "WikiSplit requires the same number of references for every prediction",
        ));
    }
    let sacrebleu = benchmark_tasks::standard_corpus_bleu(
        &references,
        prediction,
        translation::Tokenization::ThirteenA,
        false,
        benchmark_tasks::BleuSmoothing::Exp,
        false,
    )?;
    let matched = references
        .iter()
        .zip(prediction)
        .filter(|(refs, prediction)| {
            let prediction = answer_tokens(prediction);
            refs.iter()
                .any(|reference| answer_tokens(reference) == prediction)
        })
        .count();
    Ok(WikiSplitScores {
        sari,
        sacrebleu,
        exact: 100.0 * matched as f64 / truth.len() as f64,
    })
}

/// SQuAD 1.1 exact match and token overlap after a caller has aligned question IDs.
/// A present answer with zero shared tokens has F1 zero, even when both normalize to empty.
pub fn squad_v1(truth: &[Vec<&str>], prediction: &[Option<&str>]) -> Result<AnswerScore> {
    if truth.is_empty() || truth.len() != prediction.len() {
        return Err(MetricError::new(
            "SQuAD requires one prediction or missing value per question",
        ));
    }
    let mut total = AnswerScore::default();
    for (references, prediction) in truth.iter().zip(prediction) {
        if let Some(prediction) = prediction {
            if references.is_empty() {
                return Err(MetricError::new(
                    "a predicted question requires at least one reference answer",
                ));
            }
            let score = best_answer(references, prediction, false);
            total.exact += score.exact;
            if !answer_tokens(prediction).is_empty() {
                total.f1 += score.f1;
            }
        }
    }
    total.exact *= 100.0 / truth.len() as f64;
    total.f1 *= 100.0 / truth.len() as f64;
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_normalizes_notation_and_preserves_malformed_strings() {
        let actual = [Some(".5"), Some(r"\sqrt{2}"), Some("2/4"), Some(r"\frac\!")];
        let predicted = [
            Some(r"\frac12"),
            Some(r"\sqrt2"),
            Some("1/2"),
            Some(r"\frac"),
        ];
        assert_eq!(competition_math(&actual, &predicted).unwrap(), 0.5);
    }

    #[test]
    fn squad_counts_empty_normalized_matches_in_exact_only() {
        let result = squad_v1(&[vec!["the"], vec!["unanswered"]], &[Some("!?"), None]).unwrap();
        assert_eq!(result.exact, 50.0);
        assert_eq!(result.f1, 0.0);
    }
}
