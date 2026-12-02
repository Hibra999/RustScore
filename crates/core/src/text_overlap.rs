//! Text-overlap scores for summarization and question answering.

use crate::{MetricError, Result};
use std::collections::HashMap;
use std::hash::Hash;

fn counts<T: Eq + Hash>(items: impl Iterator<Item = T>) -> HashMap<T, usize> {
    let mut counts = HashMap::new();
    for item in items {
        *counts.entry(item).or_insert(0) += 1;
    }
    counts
}

fn overlap<T: Eq + Hash>(a: HashMap<T, usize>, b: HashMap<T, usize>) -> usize {
    a.into_iter()
        .map(|(item, n)| n.min(*b.get(&item).unwrap_or(&0)))
        .sum()
}

#[derive(Clone, Copy, Debug)]
pub enum RougeKey {
    Ngram(usize),
    Lcs,
    SummaryLcs,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RougeScore {
    pub precision: f64,
    pub recall: f64,
    pub fmeasure: f64,
}

impl RougeScore {
    fn from_overlap(hits: usize, truth_len: usize, pred_len: usize) -> Self {
        if hits == 0 {
            return Self::default();
        }
        Self {
            precision: hits as f64 / pred_len as f64,
            recall: hits as f64 / truth_len as f64,
            fmeasure: 2.0 * hits as f64 / (pred_len as f64 + truth_len as f64),
        }
    }

    fn add(&mut self, score: Self) {
        self.precision += score.precision;
        self.recall += score.recall;
        self.fmeasure += score.fmeasure;
    }

    fn divide(self, divisor: usize) -> Self {
        Self {
            precision: self.precision / divisor as f64,
            recall: self.recall / divisor as f64,
            fmeasure: self.fmeasure / divisor as f64,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum RougeAccumulate {
    Mean,
    Best,
}

fn rouge_tokens(document: &str) -> Vec<String> {
    document
        .to_lowercase()
        .split(|ch: char| !ch.is_ascii_alphanumeric())
        .filter(|token| !token.is_empty())
        .map(str::to_owned)
        .collect()
}

fn lcs_row(truth_token: &str, predictions: &[String], prior: &[usize], current: &mut [usize]) {
    for (index, token) in predictions.iter().enumerate() {
        current[index + 1] = if truth_token == token {
            prior[index] + 1
        } else {
            prior[index + 1].max(current[index])
        };
    }
}

fn lcs_length(truth: &[String], prediction: &[String]) -> usize {
    let (rows, columns) = if truth.len() > prediction.len() {
        (truth, prediction)
    } else {
        (prediction, truth)
    };
    let mut current = vec![0; columns.len() + 1];
    let mut prior = current.clone();
    for token in rows {
        lcs_row(token, columns, &prior, &mut current);
        std::mem::swap(&mut prior, &mut current);
    }
    prior[columns.len()]
}

fn lcs_mark(truth: &[String], prediction: &[String], included: &mut [bool]) {
    let mut table = Vec::with_capacity(truth.len() + 1);
    table.push(vec![0; prediction.len() + 1]);
    for token in truth {
        let mut next = vec![0; prediction.len() + 1];
        lcs_row(
            token,
            prediction,
            table.last().expect("initialized LCS row"),
            &mut next,
        );
        table.push(next);
    }
    let (mut row, mut column) = (truth.len(), prediction.len());
    while row > 0 && column > 0 {
        if truth[row - 1] == prediction[column - 1] {
            included[row - 1] = true;
            row -= 1;
            column -= 1;
        } else if table[row][column - 1] > table[row - 1][column] {
            column -= 1;
        } else {
            row -= 1;
        }
    }
}

fn summary_lcs(truth: &[Vec<String>], prediction: &[Vec<String>]) -> RougeScore {
    let truth_len = truth.iter().map(Vec::len).sum();
    let pred_len = prediction.iter().map(Vec::len).sum();
    let mut available = counts(prediction.iter().flatten());
    let mut hits = 0;
    for reference in truth {
        let mut included = vec![false; reference.len()];
        for hypothesis in prediction {
            lcs_mark(reference, hypothesis, &mut included);
        }
        for (token, included) in reference.iter().zip(included) {
            if included {
                let count = available.entry(token).or_default();
                if *count > 0 {
                    *count -= 1;
                    hits += 1;
                }
            }
        }
    }
    RougeScore::from_overlap(hits, truth_len, pred_len)
}

struct RougeDocument {
    tokens: Vec<String>,
    lines: Vec<Vec<String>>,
}

impl RougeDocument {
    fn new(text: &str, summary: bool) -> Self {
        Self {
            tokens: rouge_tokens(text),
            lines: if summary {
                text.split('\n').map(rouge_tokens).collect()
            } else {
                Vec::new()
            },
        }
    }
}

fn rouge_pair(truth: &RougeDocument, prediction: &RougeDocument, key: RougeKey) -> RougeScore {
    match key {
        RougeKey::Ngram(n) => {
            let refs = truth.tokens.windows(n);
            let preds = prediction.tokens.windows(n);
            let (truth_len, pred_len) = (refs.len(), preds.len());
            RougeScore::from_overlap(overlap(counts(refs), counts(preds)), truth_len, pred_len)
        }
        RougeKey::Lcs => RougeScore::from_overlap(
            lcs_length(&truth.tokens, &prediction.tokens),
            truth.tokens.len(),
            prediction.tokens.len(),
        ),
        RougeKey::SummaryLcs => summary_lcs(&truth.lines, &prediction.lines),
    }
}

/// Compute corpus-mean ROUGE for each key, preserving the requested order.
/// Summary LCS treats explicit newline boundaries as sentence boundaries.
pub fn rouge_score(
    truth: &[Vec<&str>],
    prediction: &[&str],
    keys: &[RougeKey],
    accumulate: RougeAccumulate,
) -> Result<Vec<RougeScore>> {
    if truth.is_empty() || truth.len() != prediction.len() || truth.iter().any(Vec::is_empty) {
        return Err(MetricError::new(
            "ROUGE requires one or more references per prediction",
        ));
    }
    if keys.is_empty()
        || keys
            .iter()
            .any(|key| matches!(key, RougeKey::Ngram(0 | 10..)))
    {
        return Err(MetricError::new(
            "ROUGE requires one or more valid metric keys",
        ));
    }
    let summary = keys.iter().any(|key| matches!(key, RougeKey::SummaryLcs));
    let mut total = vec![RougeScore::default(); keys.len()];
    let mut row = total.clone();
    for (references, prediction) in truth.iter().zip(prediction) {
        let hypothesis = RougeDocument::new(prediction, summary);
        row.fill(RougeScore::default());
        for reference in references {
            let reference = RougeDocument::new(reference, summary);
            for (score, &key) in row.iter_mut().zip(keys) {
                let candidate = rouge_pair(&reference, &hypothesis, key);
                match accumulate {
                    RougeAccumulate::Mean => score.add(candidate),
                    RougeAccumulate::Best if candidate.fmeasure > score.fmeasure => {
                        *score = candidate
                    }
                    RougeAccumulate::Best => {}
                }
            }
        }
        for (total, score) in total.iter_mut().zip(&row) {
            total.add(match accumulate {
                RougeAccumulate::Mean => score.divide(references.len()),
                RougeAccumulate::Best => *score,
            });
        }
    }
    Ok(total
        .into_iter()
        .map(|score| score.divide(truth.len()))
        .collect())
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AnswerScore {
    pub exact: f64,
    pub f1: f64,
}

impl AnswerScore {
    fn add(&mut self, score: Self) {
        self.exact += score.exact;
        self.f1 += score.f1;
    }

    fn percentage(self, total: usize) -> Self {
        Self {
            exact: 100.0 * self.exact / total as f64,
            f1: 100.0 * self.f1 / total as f64,
        }
    }
}

pub(crate) fn answer_tokens(text: &str) -> Vec<String> {
    let bare: String = text
        .to_lowercase()
        .chars()
        .filter(|ch| !ch.is_ascii_punctuation())
        .collect();
    let mut normalized = String::with_capacity(bare.len());
    let mut start = 0;
    for (position, ch) in bare.char_indices() {
        if !ch.is_alphanumeric() {
            push_answer_word(&mut normalized, &bare[start..position]);
            normalized.push(ch);
            start = position + ch.len_utf8();
        }
    }
    push_answer_word(&mut normalized, &bare[start..]);
    normalized
        .split(|ch: char| ch.is_whitespace() || ('\u{001c}'..='\u{001f}').contains(&ch))
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect()
}

fn push_answer_word(output: &mut String, word: &str) {
    if matches!(word, "a" | "an" | "the") {
        output.push(' ');
    } else {
        output.push_str(word);
    }
}

pub(crate) fn best_answer(references: &[&str], prediction: &str, v2: bool) -> AnswerScore {
    let prediction = answer_tokens(prediction);
    let mut best = AnswerScore::default();
    let mut has_nonempty = false;
    for &reference in references {
        let reference = answer_tokens(reference);
        if v2 && reference.is_empty() {
            continue;
        }
        has_nonempty = true;
        if reference == prediction {
            return AnswerScore {
                exact: 1.0,
                f1: 1.0,
            };
        }
        let common = overlap(counts(reference.iter()), counts(prediction.iter()));
        let f1 = RougeScore::from_overlap(common, reference.len(), prediction.len()).fmeasure;
        best.f1 = best.f1.max(f1);
    }
    if v2 && !has_nonempty && prediction.is_empty() {
        return AnswerScore {
            exact: 1.0,
            f1: 1.0,
        };
    }
    best
}

/// SQuAD answer normalization, exact match, and token F1 on a 0–100 scale.
pub fn squad(truth: &[Vec<&str>], prediction: &[Option<&str>]) -> Result<AnswerScore> {
    if truth.is_empty() || truth.len() != prediction.len() || truth.iter().any(Vec::is_empty) {
        return Err(MetricError::new(
            "SQuAD requires one or more references per question",
        ));
    }
    let mut score = AnswerScore::default();
    for (references, prediction) in truth.iter().zip(prediction) {
        if let Some(prediction) = prediction {
            score.add(best_answer(references, prediction, false));
        }
    }
    Ok(score.percentage(truth.len()))
}

#[derive(Clone, Copy, Debug)]
pub struct SquadV2Score {
    pub overall: AnswerScore,
    pub total: usize,
    pub answerable: Option<(AnswerScore, usize)>,
    pub unanswerable: Option<(AnswerScore, usize)>,
    pub best: AnswerScore,
    pub best_exact_threshold: f64,
    pub best_f1_threshold: f64,
}

/// SQuAD 2.0 with no-answer probabilities and the official best-threshold sweep.
pub fn squad_v2(
    truth: &[Vec<&str>],
    prediction: &[&str],
    probabilities: &[f64],
    threshold: f64,
) -> Result<SquadV2Score> {
    if truth.is_empty() || truth.len() != prediction.len() || truth.len() != probabilities.len() {
        return Err(MetricError::new(
            "SQuAD v2 requires predictions and probabilities for each question",
        ));
    }
    if !threshold.is_finite() || probabilities.iter().any(|p| !(0.0..=1.0).contains(p)) {
        return Err(MetricError::new(
            "no-answer probabilities must be in [0, 1] and threshold finite",
        ));
    }
    let raw: Vec<_> = truth
        .iter()
        .zip(prediction)
        .map(|(refs, text)| best_answer(refs, text, true))
        .collect();
    let mut answerable = AnswerScore::default();
    let mut unanswerable = AnswerScore::default();
    let mut overall = AnswerScore::default();
    let mut has_answer_count = 0;
    for ((refs, &probability), &original) in truth.iter().zip(probabilities).zip(&raw) {
        let has_answer = !refs.is_empty();
        let score = if probability > threshold {
            let value = f64::from(!has_answer);
            AnswerScore {
                exact: value,
                f1: value,
            }
        } else {
            original
        };
        overall.add(score);
        if has_answer {
            has_answer_count += 1;
            answerable.add(score);
        } else {
            unanswerable.add(score);
        }
    }
    let no_answer_count = truth.len() - has_answer_count;
    let mut index: Vec<_> = (0..truth.len()).collect();
    index.sort_by(|&a, &b| {
        probabilities[a]
            .partial_cmp(&probabilities[b])
            .expect("validated finite probabilities")
    });
    let mut current = AnswerScore {
        exact: no_answer_count as f64,
        f1: no_answer_count as f64,
    };
    let mut best = current;
    let (mut best_exact_threshold, mut best_f1_threshold) = (0.0, 0.0);
    for i in index {
        if !truth[i].is_empty() {
            current.add(raw[i]);
        } else if !prediction[i].is_empty() {
            current.add(AnswerScore {
                exact: -1.0,
                f1: -1.0,
            });
        }
        if current.exact > best.exact {
            best.exact = current.exact;
            best_exact_threshold = probabilities[i];
        }
        if current.f1 > best.f1 {
            best.f1 = current.f1;
            best_f1_threshold = probabilities[i];
        }
    }
    Ok(SquadV2Score {
        overall: overall.percentage(truth.len()),
        total: truth.len(),
        answerable: (has_answer_count > 0)
            .then(|| (answerable.percentage(has_answer_count), has_answer_count)),
        unanswerable: (no_answer_count > 0)
            .then(|| (unanswerable.percentage(no_answer_count), no_answer_count)),
        best: best.percentage(truth.len()),
        best_exact_threshold,
        best_f1_threshold,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn rouge_tokenizes_ascii_and_counts_duplicated_ngrams() {
        let scores = rouge_score(
            &[vec!["CAFÉ a-b, a 12"]],
            &["caf a b b 12"],
            &[RougeKey::Ngram(1), RougeKey::Ngram(2), RougeKey::Lcs],
            RougeAccumulate::Best,
        )
        .unwrap();
        close(scores[0].fmeasure, 4.0 / 5.0);
        close(scores[1].fmeasure, 0.5);
        close(scores[2].fmeasure, 4.0 / 5.0);
        assert!(rouge_score(
            &[vec!["a"]],
            &["a"],
            &[RougeKey::Ngram(0)],
            RougeAccumulate::Best
        )
        .is_err());
    }

    #[test]
    fn rouge_summary_lcs_respects_lines_and_clips_duplicates() {
        let scores = rouge_score(
            &[vec!["alpha beta\ngamma alpha", "nothing matches"]],
            &["gamma alpha\nalpha beta"],
            &[RougeKey::Lcs, RougeKey::SummaryLcs],
            RougeAccumulate::Mean,
        )
        .unwrap();
        close(scores[0].fmeasure, 0.25);
        close(scores[1].fmeasure, 0.5);
        let score = rouge_score(
            &[vec!["a a\na"]],
            &["a"],
            &[RougeKey::SummaryLcs],
            RougeAccumulate::Best,
        )
        .unwrap()[0];
        close(score.precision, 1.0);
        close(score.recall, 1.0 / 3.0);
    }

    #[test]
    fn squad_maximizes_exact_and_token_f1_over_alternatives() {
        let score = squad(
            &[
                vec!["An Arctic fox!", "silver fox"],
                vec!["read this"],
                vec!["other"],
            ],
            &[Some("ARCTIC Fox."), Some("read"), None],
        )
        .unwrap();
        close(score.exact, 100.0 / 3.0);
        close(score.f1, 500.0 / 9.0);
        assert_eq!(
            answer_tokens("A—Fox The\u{1f}cat the—other"),
            ["—fox", "cat", "—other"]
        );
        close(squad(&[vec![""]], &[Some("the")]).unwrap().f1, 100.0);
    }

    #[test]
    fn squad_v2_thresholded_groups_and_best_sweep() {
        let references = [vec!["red apple"], vec![], vec!["The Tree", "Oak"], vec![]];
        let predictions = ["apple", "wrong", "tree", ""];
        let score = squad_v2(&references, &predictions, &[0.1, 0.8, 0.6, 0.2], 0.6).unwrap();
        close(score.overall.exact, 75.0);
        close(score.overall.f1, 275.0 / 3.0);
        close(score.answerable.unwrap().0.exact, 50.0);
        close(score.unanswerable.unwrap().0.f1, 100.0);
        close(score.best.exact, 75.0);
        close(score.best_exact_threshold, 0.6);
        close(score.best_f1_threshold, 0.6);
        assert!(squad_v2(&references, &predictions, &[0.0; 4], f64::NAN).is_err());
    }
}
