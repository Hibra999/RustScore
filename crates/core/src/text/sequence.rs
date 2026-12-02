//! Chunk extraction and named entity scoring for sequence tags.

use crate::{MetricError, Result};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    Iob1,
    Iob2,
    Ioe1,
    Ioe2,
    Iobes,
    Bilou,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    pub suffix: bool,
    pub strict: bool,
    pub scheme: Option<Scheme>,
    pub zero_division: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntityScore {
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub support: usize,
}

#[derive(Debug, PartialEq)]
pub struct Report<'a> {
    pub by_entity: Vec<(&'a str, EntityScore)>,
    pub overall: EntityScore,
    pub accuracy: f64,
}

#[derive(Clone, Copy)]
struct Tag<'a> {
    code: char,
    entity: &'a str,
}

const OUTSIDE: Tag<'static> = Tag {
    code: 'O',
    entity: "_",
};

fn parse_tag(text: &str, suffix: bool, strict: bool) -> Result<Tag<'_>> {
    let mut chars = text.char_indices();
    let tag = if suffix {
        chars.next_back()
    } else {
        chars.next()
    };
    let Some((index, code)) = tag else {
        return Err(MetricError::new("entity tags cannot be empty"));
    };
    let body = if suffix {
        &text[..index]
    } else {
        &text[code.len_utf8()..]
    };
    let entity = if strict {
        body.trim_matches('-')
    } else if suffix {
        body.rsplit_once('-').map_or(body, |(entity, _)| entity)
    } else {
        body.split_once('-').map_or(body, |(_, entity)| entity)
    };
    Ok(Tag {
        code,
        entity: if entity.is_empty() { "_" } else { entity },
    })
}

impl Scheme {
    fn allows(self, code: char) -> bool {
        match self {
            Self::Iob1 | Self::Iob2 => matches!(code, 'I' | 'O' | 'B'),
            Self::Ioe1 | Self::Ioe2 => matches!(code, 'I' | 'O' | 'E'),
            Self::Iobes => matches!(code, 'I' | 'O' | 'B' | 'E' | 'S'),
            Self::Bilou => matches!(code, 'I' | 'O' | 'B' | 'L' | 'U'),
        }
    }

    fn starts(self, prev: Tag<'_>, current: Tag<'_>) -> bool {
        let same = prev.entity == current.entity;
        let pair = (prev.code, current.code);
        match self {
            Self::Iob1 => {
                matches!(pair, ('O' | 'B', 'I'))
                    || (!same && pair == ('I', 'I'))
                    || (same && matches!(pair, ('I' | 'B', 'B')))
            }
            Self::Iob2 => current.code == 'B',
            Self::Ioe1 => {
                matches!(pair, ('O' | 'E', 'I'))
                    || (!same && pair == ('I', 'I'))
                    || (same && pair == ('E', 'E'))
            }
            Self::Ioe2 => {
                matches!(current.code, 'I' | 'E')
                    && (matches!(prev.code, 'O' | 'E') || (!same && prev.code == 'I'))
            }
            Self::Iobes => matches!(current.code, 'B' | 'S'),
            Self::Bilou => matches!(current.code, 'B' | 'U'),
        }
    }

    fn continues(self, prev: Tag<'_>, current: Tag<'_>) -> bool {
        prev.entity == current.entity
            && match self {
                Self::Iob1 | Self::Iob2 => matches!((prev.code, current.code), ('B' | 'I', 'I')),
                Self::Ioe1 | Self::Ioe2 => matches!((prev.code, current.code), ('I', 'I' | 'E')),
                Self::Iobes => matches!((prev.code, current.code), ('B' | 'I', 'I' | 'E')),
                Self::Bilou => matches!((prev.code, current.code), ('B' | 'I', 'I' | 'L')),
            }
    }

    fn ends(self, prev: Tag<'_>, current: Tag<'_>) -> bool {
        let same = prev.entity == current.entity;
        let pair = (prev.code, current.code);
        match self {
            Self::Iob1 => {
                matches!(pair, ('I' | 'B', 'O') | ('I', 'B'))
                    || (!same && matches!(pair, ('I' | 'B', 'I')))
                    || (same && pair == ('B', 'B'))
            }
            Self::Iob2 => {
                matches!(pair, ('I' | 'B', 'O' | 'B'))
                    || (!same && matches!(pair, ('I' | 'B', 'I')))
            }
            Self::Ioe1 => {
                pair == ('I', 'O')
                    || (!same && matches!(pair, ('I', 'I' | 'E')))
                    || (same && matches!(pair, ('E', 'I' | 'E')))
            }
            Self::Ioe2 => prev.code == 'E',
            Self::Iobes => matches!(prev.code, 'E' | 'S'),
            Self::Bilou => matches!(prev.code, 'L' | 'U'),
        }
    }
}

fn detect_scheme(sequences: &[Vec<&str>], suffix: bool) -> Result<Scheme> {
    let prefixes: BTreeSet<_> = sequences
        .iter()
        .flatten()
        .map(|tag| parse_tag(tag, suffix, true).map(|tag| tag.code))
        .collect::<Result<_>>()?;
    let template = [
        (Scheme::Iob2, &["B", "BI", "BO", "BIO"][..]),
        (Scheme::Ioe2, &["E", "EI", "EO", "EIO"][..]),
        (
            Scheme::Iobes,
            &[
                "BEIOS", "BEIS", "BEIO", "BEOS", "BEI", "BES", "BEO", "BE", "S",
            ][..],
        ),
        (
            Scheme::Bilou,
            &[
                "BILOU", "BILU", "BILO", "BLOU", "BIL", "BLU", "BLO", "BL", "U",
            ][..],
        ),
    ];
    let signature: String = prefixes.into_iter().collect();
    template
        .into_iter()
        .find_map(|(scheme, supported)| supported.contains(&signature.as_str()).then_some(scheme))
        .ok_or_else(|| {
            MetricError::new("strict entity scheme could not be inferred from the reference tags")
        })
}

type Span<'a> = (&'a str, usize, usize, usize);

fn spans<'a>(
    corpus: &[Vec<&'a str>],
    suffix: bool,
    scheme: Option<Scheme>,
) -> Result<BTreeSet<Span<'a>>> {
    let mut spans = BTreeSet::new();
    for (sentence, row) in corpus.iter().enumerate() {
        if let Some(scheme) = scheme {
            let mut tags = row
                .iter()
                .map(|tag| parse_tag(tag, suffix, true))
                .collect::<Result<Vec<_>>>()?;
            if tags.iter().any(|tag| !scheme.allows(tag.code)) {
                return Err(MetricError::new(
                    "found an entity prefix outside the strict scheme",
                ));
            }
            tags.push(OUTSIDE);
            let mut start = 0;
            let mut previous = OUTSIDE;
            while start < row.len() {
                let tag = tags[start];
                if scheme.starts(previous, tag) {
                    let mut end = start + 1;
                    while scheme.continues(tags[end - 1], tags[end]) {
                        end += 1;
                    }
                    if scheme.ends(tags[end - 1], tags[end]) {
                        spans.insert((tag.entity, sentence, start, end));
                    }
                    start = end;
                } else {
                    start += 1;
                }
                previous = tags[start - 1];
            }
        } else {
            let mut previous = if sentence == 0 {
                Tag {
                    code: 'O',
                    entity: "",
                }
            } else {
                OUTSIDE
            };
            let mut start = 0;
            for (position, tag) in row.iter().copied().chain(["O"]).enumerate() {
                let tag = parse_tag(tag, suffix, false)?;
                let changed = previous.entity != tag.entity;
                let ends = matches!(previous.code, 'E' | 'S')
                    || matches!((previous.code, tag.code), ('B' | 'I', 'B' | 'S' | 'O'))
                    || (!matches!(previous.code, 'O' | '.') && changed);
                if ends {
                    spans.insert((previous.entity, sentence, start, position));
                }
                let starts = matches!(tag.code, 'B' | 'S')
                    || matches!((previous.code, tag.code), ('E' | 'S' | 'O', 'E' | 'I'))
                    || (!matches!(tag.code, 'O' | '.') && changed);
                if starts {
                    start = position;
                }
                previous = tag;
            }
        }
    }
    Ok(spans)
}

fn score([actual, predicted, correct]: [usize; 3], zero_division: f64) -> EntityScore {
    let ratio = |denominator| {
        if denominator == 0 {
            zero_division
        } else {
            correct as f64 / denominator as f64
        }
    };
    let precision = ratio(predicted);
    let recall = ratio(actual);
    let f1 = if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };
    EntityScore {
        precision,
        recall,
        f1,
        support: actual,
    }
}

/// Entity precision, recall and F1 by span, plus micro aggregation and token accuracy.
pub fn seqeval<'a>(
    truth: &[Vec<&'a str>],
    prediction: &[Vec<&'a str>],
    options: Options,
) -> Result<Report<'a>> {
    if truth.len() != prediction.len()
        || truth
            .iter()
            .zip(prediction)
            .any(|(a, b)| a.len() != b.len())
    {
        return Err(MetricError::new(
            "tag corpora must have the same sentence and token counts",
        ));
    }
    let tokens = truth.iter().map(Vec::len).sum::<usize>();
    if tokens == 0 || !matches!(options.zero_division, 0.0 | 1.0) {
        return Err(MetricError::new(
            "sequence scoring needs at least one token and a zero_division value of zero or one",
        ));
    }
    let scheme = if options.strict {
        Some(match options.scheme {
            Some(scheme) => scheme,
            None => detect_scheme(truth, options.suffix)?,
        })
    } else {
        None
    };
    let gold = spans(truth, options.suffix, scheme)?;
    let found = spans(prediction, options.suffix, scheme)?;
    let mut counts = BTreeMap::<&str, [usize; 3]>::new();
    for span in &gold {
        counts.entry(span.0).or_default()[0] += 1;
    }
    for span in &found {
        counts.entry(span.0).or_default()[1] += 1;
    }
    for span in gold.intersection(&found) {
        counts.entry(span.0).or_default()[2] += 1;
    }
    let total = counts
        .values()
        .fold([0; 3], |[a, p, c], &[aa, pp, cc]| [a + aa, p + pp, c + cc]);
    let correct = truth
        .iter()
        .flatten()
        .zip(prediction.iter().flatten())
        .filter(|(a, b)| a == b)
        .count();
    Ok(Report {
        by_entity: counts
            .into_iter()
            .map(|(label, counts)| (label, score(counts, options.zero_division)))
            .collect(),
        overall: score(total, options.zero_division),
        accuracy: correct as f64 / tokens as f64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loose_reinterprets_orphan_inside_tags_and_strict_drops_them() {
        let truth = [vec!["B-PER", "I-PER", "O"]];
        let pred = [vec!["I-PER", "I-PER", "O"]];
        let loose = seqeval(&truth, &pred, Options::default()).unwrap();
        assert_eq!(loose.overall.f1, 1.0);
        assert_eq!(loose.accuracy, 2.0 / 3.0);
        let strict = seqeval(
            &truth,
            &pred,
            Options {
                strict: true,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(strict.overall.f1, 0.0);
    }
}
