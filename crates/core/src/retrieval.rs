//! Query-wise information retrieval metrics on ranked numeric scores.

use crate::{probability, MetricError, Result};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub enum RetrievalMetric {
    Precision { adaptive_k: bool },
    Recall,
    FallOut,
    HitRate,
    ReciprocalRank,
    RPrecision,
    AveragePrecision,
    NormalizedDcg,
    Auroc { max_fpr: Option<f64> },
}

#[derive(Clone, Copy, Debug, Default)]
pub enum EmptyTargetAction {
    #[default]
    Neg,
    Pos,
    Skip,
    Error,
}

#[derive(Clone, Copy, Debug, Default)]
pub enum Aggregation {
    #[default]
    Mean,
    Median,
    Min,
    Max,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct QueryOptions<'a> {
    pub indexes: Option<&'a [i64]>,
    pub ignore_index: Option<i64>,
    pub empty_target_action: EmptyTargetAction,
    pub aggregation: Aggregation,
}

#[derive(Debug, PartialEq)]
pub struct PrecisionRecallCurve {
    pub precision: Vec<f64>,
    pub recall: Vec<f64>,
    pub top_k: Vec<usize>,
}

#[derive(Clone, Copy)]
struct Document {
    score: f64,
    relevance: i64,
}

struct Query {
    documents: Vec<Document>,
    relevant: usize,
}

fn queries(
    target: &[i64],
    scores: &[f64],
    options: QueryOptions<'_>,
    graded: bool,
) -> Result<Vec<Query>> {
    if target.is_empty()
        || target.len() != scores.len()
        || options
            .indexes
            .is_some_and(|indexes| indexes.len() != target.len())
    {
        return Err(MetricError::new(
            "relevance, scores, and query indexes must have the same nonzero size",
        ));
    }
    let mut groups = BTreeMap::<i64, Vec<Document>>::new();
    for (position, (&relevance, &score)) in target.iter().zip(scores).enumerate() {
        if Some(relevance) == options.ignore_index {
            continue;
        }
        if !score.is_finite() {
            return Err(MetricError::new("retrieval scores must be finite"));
        }
        if relevance < 0 || (!graded && relevance > 1) {
            return Err(MetricError::new(if graded {
                "graded relevance must be nonnegative"
            } else {
                "binary relevance must be zero or one"
            }));
        }
        let query = options.indexes.map_or(0, |indexes| indexes[position]);
        groups
            .entry(query)
            .or_default()
            .push(Document { score, relevance });
    }
    if groups.is_empty() {
        return Err(MetricError::new(
            "no documents remain after applying ignore_index",
        ));
    }
    Ok(groups
        .into_values()
        .map(|mut documents| {
            documents.sort_by(|a, b| b.score.partial_cmp(&a.score).expect("scores are finite"));
            let relevant = documents
                .iter()
                .filter(|document| document.relevance > 0)
                .count();
            Query {
                documents,
                relevant,
            }
        })
        .collect())
}

fn empty_target(action: EmptyTargetAction) -> Result<Option<f64>> {
    match action {
        EmptyTargetAction::Neg => Ok(Some(0.0)),
        EmptyTargetAction::Pos => Ok(Some(1.0)),
        EmptyTargetAction::Skip => Ok(None),
        EmptyTargetAction::Error => Err(MetricError::new(
            "a retrieval query has no required targets",
        )),
    }
}

fn aggregate(values: &mut [f64], aggregation: Aggregation) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    match aggregation {
        Aggregation::Mean => values.iter().sum::<f64>() / values.len() as f64,
        Aggregation::Median => {
            let middle = (values.len() - 1) / 2;
            *values.select_nth_unstable_by(middle, f64::total_cmp).1
        }
        Aggregation::Min => values.iter().copied().fold(f64::INFINITY, f64::min),
        Aggregation::Max => values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    }
}

fn normalized_dcg(documents: &[Document], cutoff: usize) -> f64 {
    let discount = |position: usize| (position as f64 + 2.0).log2().recip();
    let mut predicted = 0.0;
    let mut start = 0;
    while start < cutoff {
        let score = documents[start].score;
        let mut end = start + 1;
        while end < documents.len() && documents[end].score == score {
            end += 1;
        }
        let average_gain = documents[start..end]
            .iter()
            .map(|doc| doc.relevance as f64 / (end - start) as f64)
            .sum::<f64>();
        predicted += average_gain * (start..end.min(cutoff)).map(discount).sum::<f64>();
        start = end;
    }
    let mut ideal: Vec<_> = documents.iter().map(|item| item.relevance).collect();
    ideal.sort_unstable_by(|left, right| right.cmp(left));
    let maximum = ideal[..cutoff]
        .iter()
        .enumerate()
        .map(|(position, &gain)| gain as f64 * discount(position))
        .sum::<f64>();
    (predicted / maximum).clamp(0.0, 1.0)
}

fn score_auc(documents: &[Document], max_fpr: Option<f64>) -> Result<f64> {
    if !documents.iter().any(|item| item.relevance == 0)
        || !documents.iter().any(|item| item.relevance == 1)
    {
        return Ok(0.0);
    }
    let labels: Vec<_> = documents.iter().map(|item| item.relevance == 1).collect();
    let scores: Vec<_> = documents.iter().map(|item| item.score).collect();
    let cutoff = max_fpr.unwrap_or(1.0);
    if cutoff == 1.0 {
        return probability::roc_auc_score(&labels, &scores, None);
    }
    let curve = probability::roc_curve(&labels, &scores, None)?;
    let mut area = 0.0;
    for (x, y) in curve
        .false_positive_rate
        .windows(2)
        .zip(curve.true_positive_rate.windows(2))
    {
        if x[1] <= cutoff {
            area += (x[1] - x[0]) * (y[1] + y[0]) / 2.0;
        } else {
            let width = cutoff - x[0];
            let endpoint = y[0] + (y[1] - y[0]) * width / (x[1] - x[0]);
            area += width * (endpoint + y[0]) / 2.0;
            break;
        }
    }
    let random_area = cutoff.powi(2) / 2.0;
    Ok((0.5 * (1.0 + (area - random_area) / (cutoff - random_area))).clamp(0.0, 1.0))
}

/// Rank each query by score and aggregate the resulting scalar scores.
/// Score ties retain their input order for position-based metrics. NDCG averages ties.
pub fn score(
    metric: RetrievalMetric,
    target: &[i64],
    scores: &[f64],
    top_k: Option<usize>,
    options: QueryOptions<'_>,
) -> Result<f64> {
    if top_k == Some(0) {
        return Err(MetricError::new("top_k must be positive"));
    }
    if let RetrievalMetric::Auroc {
        max_fpr: Some(value),
    } = metric
    {
        if !(0.0 < value && value <= 1.0) {
            return Err(MetricError::new("max_fpr must be in (0, 1]"));
        }
    }
    let groups = queries(
        target,
        scores,
        options,
        matches!(metric, RetrievalMetric::NormalizedDcg),
    )?;
    let mut results = Vec::with_capacity(groups.len());
    for Query {
        documents,
        relevant,
    } in groups
    {
        let size = documents.len();
        let required = if matches!(metric, RetrievalMetric::FallOut) {
            size - relevant
        } else {
            relevant
        };
        if required == 0 {
            results.extend(empty_target(options.empty_target_action)?);
            continue;
        }
        let requested = top_k.unwrap_or(size);
        let cutoff = requested.min(size);
        let top = &documents[..cutoff];
        let positive = |item: &Document| item.relevance > 0 && item.score > 0.0;
        let result = match metric {
            RetrievalMetric::Precision { adaptive_k } => {
                let count = if adaptive_k { cutoff } else { requested };
                top.iter().filter(|item| positive(item)).count() as f64 / count as f64
            }
            RetrievalMetric::Recall => {
                top.iter().filter(|item| positive(item)).count() as f64 / relevant as f64
            }
            RetrievalMetric::FallOut => {
                top.iter().filter(|item| item.relevance == 0).count() as f64 / required as f64
            }
            RetrievalMetric::HitRate => f64::from(top.iter().any(|item| item.relevance > 0)),
            RetrievalMetric::RPrecision => {
                documents[..relevant]
                    .iter()
                    .filter(|item| item.relevance > 0)
                    .count() as f64
                    / relevant as f64
            }
            RetrievalMetric::ReciprocalRank => top
                .iter()
                .position(positive)
                .map_or(0.0, |index| 1.0 / (index + 1) as f64),
            RetrievalMetric::AveragePrecision => {
                let mut hits = 0;
                let mut precision_sum = 0.0;
                for (rank, document) in top.iter().enumerate() {
                    if positive(document) {
                        hits += 1;
                        precision_sum += hits as f64 / (rank + 1) as f64;
                    }
                }
                if hits == 0 {
                    0.0
                } else {
                    precision_sum / hits as f64
                }
            }
            RetrievalMetric::NormalizedDcg => normalized_dcg(&documents, cutoff),
            RetrievalMetric::Auroc { max_fpr } => score_auc(top, max_fpr)?,
        };
        results.push(result);
    }
    Ok(aggregate(&mut results, options.aggregation))
}

fn reserved<T>(length: usize) -> Result<Vec<T>> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(length)
        .map_err(|_| MetricError::new("cannot allocate requested retrieval curve length"))?;
    Ok(output)
}

/// Aggregate query precision and recall curves over the rank cutoffs from one to `max_k`.
/// Adaptive precision uses the shorter query length as its denominator after exhaustion.
pub fn precision_recall_curve(
    target: &[i64],
    scores: &[f64],
    max_k: Option<usize>,
    adaptive_k: bool,
    options: QueryOptions<'_>,
) -> Result<PrecisionRecallCurve> {
    if max_k == Some(0) {
        return Err(MetricError::new("max_k must be positive"));
    }
    let groups = queries(target, scores, options, false)?;
    let maximum_length = groups
        .iter()
        .map(|query| query.documents.len())
        .max()
        .expect("queries are nonempty");
    let count = max_k.unwrap_or(maximum_length);
    let mut curve = PrecisionRecallCurve {
        precision: reserved(count)?,
        recall: reserved(count)?,
        top_k: reserved(count)?,
    };
    let mut groups = groups
        .iter()
        .filter_map(|group| {
            if group.relevant == 0 {
                match empty_target(options.empty_target_action) {
                    Ok(Some(score)) => Some(Ok((group, Some(score), 0))),
                    Ok(None) => None,
                    Err(error) => Some(Err(error)),
                }
            } else {
                Some(Ok((group, None, 0)))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let mut precision = Vec::with_capacity(groups.len());
    let mut recall = Vec::with_capacity(groups.len());
    for rank in 1..=count {
        precision.clear();
        recall.clear();
        for (group, fixed, hits) in &mut groups {
            if let Some(fixed) = fixed {
                precision.push(*fixed);
                recall.push(*fixed);
            } else {
                *hits += usize::from(
                    group
                        .documents
                        .get(rank - 1)
                        .is_some_and(|doc| doc.relevance == 1),
                );
                let denominator = if adaptive_k {
                    rank.min(group.documents.len())
                } else {
                    rank
                };
                precision.push(*hits as f64 / denominator as f64);
                recall.push(*hits as f64 / group.relevant as f64);
            }
        }
        curve
            .precision
            .push(aggregate(&mut precision, options.aggregation));
        curve
            .recall
            .push(aggregate(&mut recall, options.aggregation));
        curve
            .top_k
            .push(if options.indexes.is_none() && adaptive_k {
                rank.min(maximum_length)
            } else {
                rank
            });
    }
    Ok(curve)
}

/// Select the largest recall at or above a minimum precision, preferring the largest tied cutoff.
pub fn recall_at_fixed_precision(
    curve: &PrecisionRecallCurve,
    min_precision: f64,
) -> Result<(f64, usize)> {
    if !(0.0..=1.0).contains(&min_precision) {
        return Err(MetricError::new("min_precision must be in [0, 1]"));
    }
    let mut best = (0.0, curve.top_k.len());
    for ((&precision, &recall), &rank) in
        curve.precision.iter().zip(&curve.recall).zip(&curve.top_k)
    {
        if precision >= min_precision && recall > 0.0 && (recall, rank) > best {
            best = (recall, rank);
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn functional_examples_and_nonpositive_score_rules() {
        let scores = [0.2, 0.3, 0.5];
        let truth = [1, 0, 1];
        for (metric, cutoff, expected) in [
            (
                RetrievalMetric::Precision { adaptive_k: false },
                Some(2),
                0.5,
            ),
            (RetrievalMetric::Recall, Some(2), 0.5),
            (RetrievalMetric::FallOut, Some(2), 1.0),
            (RetrievalMetric::HitRate, Some(2), 1.0),
            (RetrievalMetric::RPrecision, None, 0.5),
            (RetrievalMetric::AveragePrecision, None, 5.0 / 6.0),
            (RetrievalMetric::Auroc { max_fpr: None }, None, 0.5),
        ] {
            close(
                score(metric, &truth, &scores, cutoff, QueryOptions::default()).unwrap(),
                expected,
            );
        }
        close(
            score(
                RetrievalMetric::ReciprocalRank,
                &[0, 1, 0],
                &scores,
                None,
                QueryOptions::default(),
            )
            .unwrap(),
            0.5,
        );
        let zero_scores = [-0.5, 0.0, -0.1];
        close(
            score(
                RetrievalMetric::Recall,
                &truth,
                &zero_scores,
                None,
                QueryOptions::default(),
            )
            .unwrap(),
            0.0,
        );
        close(
            score(
                RetrievalMetric::HitRate,
                &truth,
                &zero_scores,
                None,
                QueryOptions::default(),
            )
            .unwrap(),
            1.0,
        );
    }

    #[test]
    fn query_group_policy_and_padded_precision() {
        let options = QueryOptions {
            indexes: Some(&[1, 0, 0, 1, 2]),
            ignore_index: Some(-1),
            ..QueryOptions::default()
        };
        let truth = [1, 0, 1, 0, -1];
        let scores = [0.1, 0.9, 0.8, 0.6, 0.0];
        close(
            score(
                RetrievalMetric::Precision { adaptive_k: false },
                &truth,
                &scores,
                Some(4),
                options,
            )
            .unwrap(),
            0.25,
        );
        close(
            score(
                RetrievalMetric::Precision { adaptive_k: true },
                &truth,
                &scores,
                Some(4),
                options,
            )
            .unwrap(),
            0.5,
        );
        let scores = [0.1, 0.9, 0.8, 0.6, 0.0];
        let truth = [0, 0, 1, 0, -1];
        let skip = QueryOptions {
            empty_target_action: EmptyTargetAction::Skip,
            ..options
        };
        close(
            score(RetrievalMetric::HitRate, &truth, &scores, None, skip).unwrap(),
            1.0,
        );
        close(
            score(RetrievalMetric::HitRate, &truth, &scores, None, options).unwrap(),
            0.5,
        );
        assert!(score(
            RetrievalMetric::HitRate,
            &truth,
            &scores,
            None,
            QueryOptions {
                empty_target_action: EmptyTargetAction::Error,
                ..options
            }
        )
        .is_err());
    }

    #[test]
    fn curve_recall_tiebreak_and_graded_dcg() {
        let curve = precision_recall_curve(
            &[1, 0, 1],
            &[0.2, 0.3, 0.5],
            Some(2),
            false,
            QueryOptions::default(),
        )
        .unwrap();
        assert_eq!(curve.precision, vec![1.0, 0.5]);
        assert_eq!(curve.recall, vec![0.5, 0.5]);
        assert_eq!(recall_at_fixed_precision(&curve, 0.5).unwrap(), (0.5, 2));
        let curve =
            precision_recall_curve(&[1, 0], &[0.9, 0.1], Some(4), true, QueryOptions::default())
                .unwrap();
        assert_eq!(curve.top_k, vec![1, 2, 2, 2]);
        assert_eq!(curve.precision, vec![1.0, 0.5, 0.5, 0.5]);
        let options = QueryOptions::default();
        close(
            score(
                RetrievalMetric::NormalizedDcg,
                &[10, 0, 0, 1, 5],
                &[0.1, 0.2, 0.3, 4.0, 70.0],
                None,
                options,
            )
            .unwrap(),
            (5.0 + 3.0_f64.log2().recip() + 10.0 / 6.0_f64.log2())
                / (10.0 + 5.0 * 3.0_f64.log2().recip() + 0.5),
        );
        close(
            score(
                RetrievalMetric::NormalizedDcg,
                &[3, 0],
                &[0.5, 0.5],
                Some(1),
                options,
            )
            .unwrap(),
            0.5,
        );
        close(
            score(
                RetrievalMetric::Auroc {
                    max_fpr: Some(0.25),
                },
                &[1, 0, 1],
                &[0.2, 0.3, 0.5],
                None,
                options,
            )
            .unwrap(),
            5.0 / 7.0,
        );
    }
}
