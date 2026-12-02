//! Translation edit rate with the bounded TERCOM shift search used by TorchMetrics.

use crate::{MetricError, Result};
use std::cmp::Reverse;

const SHIFT_LENGTH: usize = 9;
const SHIFT_DISTANCE: usize = 50;
const SHIFT_CANDIDATES: usize = 1_000;
const IMPOSSIBLE: usize = usize::MAX / 4;

#[derive(Clone, Copy)]
enum Step {
    Diagonal,
    Source,
    Target,
}

#[derive(Clone, Copy)]
struct Cell {
    distance: usize,
    step: Step,
}

struct Alignment {
    distance: usize,
    source_errors: Vec<bool>,
    target_errors: Vec<bool>,
    target_offsets: Vec<usize>,
}

fn distance_table(source: &[&str], target: &[&str]) -> Vec<Vec<Cell>> {
    let mut table = vec![
        vec![
            Cell {
                distance: IMPOSSIBLE,
                step: Step::Diagonal
            };
            target.len() + 1
        ];
        source.len() + 1
    ];
    for (distance, cell) in table[0].iter_mut().enumerate() {
        *cell = Cell {
            distance,
            step: Step::Target,
        };
    }
    let ratio = target.len() as f64 / source.len().max(1) as f64;
    let half_width = if ratio > 50.0 {
        (ratio / 2.0 + 25.0).ceil() as usize
    } else {
        25
    };
    for i in 1..=source.len() {
        let center = (i as f64 * ratio).floor() as usize;
        let start = center.saturating_sub(half_width);
        let end = if i == source.len() {
            target.len() + 1
        } else {
            (center + half_width).min(target.len() + 1)
        };
        for j in start..end {
            let from_source = Cell {
                distance: table[i - 1][j].distance + 1,
                step: Step::Source,
            };
            if j == 0 {
                table[i][j] = from_source;
                continue;
            }
            let from_diagonal = Cell {
                distance: table[i - 1][j - 1].distance
                    + usize::from(source[i - 1] != target[j - 1]),
                step: Step::Diagonal,
            };
            let from_target = Cell {
                distance: table[i][j - 1].distance + 1,
                step: Step::Target,
            };
            let best = [from_diagonal, from_source, from_target]
                .into_iter()
                .min_by_key(|cell| cell.distance)
                .expect("three steps");
            if best.distance < IMPOSSIBLE {
                table[i][j] = best;
            }
        }
    }
    table
}

fn alignment(source: &[&str], target: &[&str]) -> Alignment {
    let table = distance_table(source, target);
    let (mut row, mut col) = (source.len(), target.len());
    let mut alignment = Alignment {
        distance: table[row][col].distance,
        source_errors: vec![false; row],
        target_errors: vec![false; col],
        target_offsets: vec![0; col],
    };
    while row > 0 || col > 0 {
        match table[row][col].step {
            Step::Diagonal => {
                let error = source[row - 1] != target[col - 1];
                alignment.source_errors[row - 1] = error;
                alignment.target_errors[col - 1] = error;
                alignment.target_offsets[col - 1] = row;
                row -= 1;
                col -= 1;
            }
            Step::Source => {
                alignment.source_errors[row - 1] = true;
                row -= 1;
            }
            Step::Target => {
                alignment.target_errors[col - 1] = true;
                alignment.target_offsets[col - 1] = row;
                col -= 1;
            }
        }
    }
    alignment
}

fn move_span(tokens: &mut [&str], start: usize, length: usize, dest: usize) {
    if dest < start {
        tokens[dest..start + length].rotate_right(length);
    } else {
        let end = if dest > start + length {
            dest
        } else {
            (length + dest).min(tokens.len())
        };
        tokens[start..end].rotate_left(length);
    }
}

fn shifted_distance(mut source: Vec<&str>, target: &[&str]) -> usize {
    if target.is_empty() {
        return 0;
    }
    let mut shifts = 0;
    let mut candidates = 0;
    let mut next = source.clone();
    loop {
        let trace = alignment(&source, target);
        if trace.distance == 0 {
            return shifts;
        }
        let mut best = (0, 0, Reverse(0), Reverse(0));
        'spans: for start in 0..source.len() {
            let first = start.saturating_sub(SHIFT_DISTANCE);
            let last = (start + SHIFT_DISTANCE + 1).min(target.len());
            for position in first..last {
                let max_length = SHIFT_LENGTH
                    .min(source.len() - start)
                    .min(target.len() - position);
                for length in 1..=max_length {
                    if source[start + length - 1] != target[position + length - 1] {
                        break;
                    }
                    if !trace.source_errors[start..start + length].contains(&true)
                        || !trace.target_errors[position..position + length].contains(&true)
                        || trace.target_offsets[position]
                            .checked_sub(1)
                            .is_some_and(|offset| (start..start + length).contains(&offset))
                    {
                        continue;
                    }
                    let mut previous = None;
                    for before in position..=position + length {
                        let destination = if before == 0 {
                            0
                        } else {
                            trace.target_offsets[before - 1]
                        };
                        if previous == Some(destination) {
                            continue;
                        }
                        previous = Some(destination);
                        next.copy_from_slice(&source);
                        move_span(&mut next, start, length, destination);
                        let table = distance_table(&next, target);
                        let improvement = trace
                            .distance
                            .saturating_sub(table[next.len()][target.len()].distance);
                        best =
                            best.max((improvement, length, Reverse(start), Reverse(destination)));
                        candidates += 1;
                    }
                    if candidates >= SHIFT_CANDIDATES {
                        break 'spans;
                    }
                }
            }
        }
        let (improvement, length, Reverse(start), Reverse(destination)) = best;
        if improvement == 0 || candidates >= SHIFT_CANDIDATES {
            return trace.distance + shifts;
        }
        move_span(&mut source, start, length, destination);
        shifts += 1;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TerOptions {
    pub lowercase: bool,
    pub no_punctuation: bool,
}

impl Default for TerOptions {
    fn default() -> Self {
        Self {
            lowercase: true,
            no_punctuation: false,
        }
    }
}

fn tokenize(text: &str, options: TerOptions) -> Vec<String> {
    let mut text = if options.lowercase {
        text.to_lowercase()
    } else {
        text.to_owned()
    };
    if options.no_punctuation {
        text.retain(|ch| !matches!(ch, '.' | ',' | '?' | ':' | ';' | '!' | '"' | '(' | ')'));
    }
    text.split(|ch: char| ch.is_whitespace() || ('\u{001c}'..='\u{001f}').contains(&ch))
        .filter(|token| !token.is_empty())
        .map(str::to_owned)
        .collect()
}

fn rate(edits: usize, length: f64) -> f64 {
    if length > 0.0 {
        edits as f64 / length
    } else {
        f64::from(edits > 0)
    }
}

/// Corpus TER and individual sentence rates using whitespace tokenization.
pub fn translation_edit_rate(
    truth: &[Vec<&str>],
    prediction: &[&str],
    options: TerOptions,
) -> Result<(f64, Vec<f64>)> {
    if truth.len() != prediction.len() || truth.iter().any(Vec::is_empty) {
        return Err(MetricError::new(
            "TER requires one or more references per prediction",
        ));
    }
    let (mut edits, mut length) = (0, 0.0);
    let mut sentences = Vec::with_capacity(prediction.len());
    for (refs, prediction) in truth.iter().zip(prediction) {
        let hypothesis = tokenize(prediction, options);
        let hypothesis: Vec<_> = hypothesis.iter().map(String::as_str).collect();
        let mut best = usize::MAX;
        let mut reference_words = 0;
        for reference in refs {
            let reference = tokenize(reference, options);
            reference_words += reference.len();
            best = best.min(shifted_distance(
                reference.iter().map(String::as_str).collect(),
                &hypothesis,
            ));
        }
        let mean_length = reference_words as f64 / refs.len() as f64;
        edits += best;
        length += mean_length;
        sentences.push(rate(best, mean_length));
    }
    Ok((rate(edits, length), sentences))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ter_moves_matching_blocks_and_uses_mean_reference_length() {
        let score = translation_edit_rate(
            &[
                vec!["a b c d"],
                vec!["there is a cat on the mat", "a cat is on the mat"],
            ],
            &["c d a b", "the cat is on the mat"],
            TerOptions::default(),
        )
        .unwrap();
        assert!((score.0 - 2.0 / 10.5).abs() < 1e-12);
        assert_eq!(score.1, [0.25, 2.0 / 13.0]);
    }

    #[test]
    fn ter_has_independent_case_and_punctuation_options() {
        let truth = [vec!["FOX!"]];
        assert_eq!(
            translation_edit_rate(&truth, &["fox"], TerOptions::default())
                .unwrap()
                .0,
            1.0
        );
        assert_eq!(
            translation_edit_rate(
                &truth,
                &["fox"],
                TerOptions {
                    no_punctuation: true,
                    ..TerOptions::default()
                }
            )
            .unwrap()
            .0,
            0.0
        );
    }
}
