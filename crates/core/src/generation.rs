//! Text generation scores based on explicit tokens, model outputs, and test outcomes.

use crate::{MetricError, Result};
use std::collections::HashSet;

/// The unbiased pass@k estimator averaged over tasks with at least k attempts.
pub fn pass_at_k(passed: &[usize], attempts: &[usize], k: usize) -> Result<f64> {
    if k == 0 || passed.is_empty() || passed.len() != attempts.len() {
        return Err(MetricError::new(
            "pass@k requires matching nonempty counts and positive k",
        ));
    }
    let result = passed
        .iter()
        .zip(attempts)
        .map(|(&c, &n)| {
            if c > n || n < k {
                return Err(MetricError::new(
                    "each task must have k attempts and at most one pass per attempt",
                ));
            }
            if n - c < k {
                return Ok(1.0);
            }
            let (removed, draws) = (k.max(c) as f64, k.min(c));
            let log_failure = (0..draws)
                .map(|i| (-removed / (n - i) as f64).ln_1p())
                .sum::<f64>();
            Ok(-log_failure.exp_m1())
        })
        .sum::<Result<f64>>()?;
    Ok(result / passed.len() as f64)
}

#[derive(Clone, Copy)]
pub enum PerplexityPooling {
    Token,
    Sequence,
    None,
}

/// Returns a scalar wrapped in a vector for aggregate modes and one score per sequence for None.
pub fn perplexity(
    targets: &[i64],
    scores: &[f64],
    tokens_per_sequence: usize,
    classes: usize,
    ignore_index: Option<i64>,
    pooling: PerplexityPooling,
) -> Result<Vec<f64>> {
    if classes == 0
        || tokens_per_sequence == 0
        || targets.is_empty()
        || !targets.len().is_multiple_of(tokens_per_sequence)
        || targets.len().checked_mul(classes) != Some(scores.len())
        || scores.iter().any(|score| !score.is_finite())
    {
        return Err(MetricError::new(
            "logits must contain one finite vocabulary row per target token",
        ));
    }
    let mut losses = Vec::new();
    for (targets, logits) in targets
        .chunks_exact(tokens_per_sequence)
        .zip(scores.chunks_exact(tokens_per_sequence * classes))
    {
        let mut total = 0.0;
        let mut count = 0usize;
        for (&id, scores) in targets.iter().zip(logits.chunks_exact(classes)) {
            if Some(id) == ignore_index {
                continue;
            }
            let selected = usize::try_from(id)
                .ok()
                .and_then(|i| scores.get(i))
                .ok_or_else(|| MetricError::new("target token is outside the vocabulary axis"))?;
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let shifted_sum = scores.iter().map(|&x| (x - maximum).exp()).sum::<f64>();
            total += (maximum - selected) + shifted_sum.ln();
            count += 1;
        }
        losses.push((total, count));
    }
    if matches!(pooling, PerplexityPooling::Token) {
        let count = losses.iter().map(|&(_, count)| count).sum::<usize>();
        if count == 0 {
            return Err(MetricError::new(
                "perplexity requires at least one unmasked token",
            ));
        }
        let loss = losses
            .iter()
            .map(|(sum, _)| sum / count as f64)
            .sum::<f64>();
        return Ok(vec![loss.exp()]);
    }
    if losses.iter().any(|&(_, count)| count == 0) {
        return Err(MetricError::new(
            "per-sequence perplexity requires an unmasked token in every sequence",
        ));
    }
    let scores = losses
        .iter()
        .map(|&(sum, count)| (sum / count as f64).exp());
    Ok(match pooling {
        PerplexityPooling::Sequence => vec![scores.map(|value| value / losses.len() as f64).sum()],
        _ => scores.collect(),
    })
}

/// Corpus-level fraction of distinct whitespace-tokenized n-grams.
pub fn distinct_n(generated_texts: &[&str], n: usize) -> Result<f64> {
    if n == 0 || generated_texts.is_empty() {
        return Err(MetricError::new(
            "distinct-n requires text and a positive n",
        ));
    }
    let tokenized = generated_texts
        .iter()
        .map(|text| text.split_whitespace().collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let mut unique = HashSet::new();
    let mut total = 0usize;
    for text in &tokenized {
        for gram in text.windows(n) {
            unique.insert(gram);
            total += 1;
        }
    }
    Ok(if total == 0 {
        0.0
    } else {
        unique.len() as f64 / total as f64
    })
}

/// Mean similarity of aligned projected CLIP features, floored at zero on the 0–100 scale.
pub fn clip_score(source: &[Vec<f64>], target: &[Vec<f64>]) -> Result<f64> {
    if source.is_empty() || source.len() != target.len() {
        return Err(MetricError::new(
            "CLIPScore needs equally sized, nonempty feature sets",
        ));
    }
    let dim = source[0].len();
    let source = unit_embeddings(source, dim)?;
    let target = unit_embeddings(target, dim)?;
    let mean = source
        .iter()
        .zip(target)
        .map(|(a, b)| cosine(a, &b))
        .sum::<f64>()
        / source.len() as f64;
    Ok((100.0 * mean).max(0.0))
}

/// Positive prompt probability for each ordered positive/negative anchor pair.
pub fn clip_image_quality(
    features: &[Vec<f64>],
    prompt_pairs: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    if features.is_empty() || prompt_pairs.is_empty() || !prompt_pairs.len().is_multiple_of(2) {
        return Err(MetricError::new(
            "CLIP IQA needs image features and at least one pair of text prompts",
        ));
    }
    let dim = features[0].len();
    let features = unit_embeddings(features, dim)?;
    let prompts = unit_embeddings(prompt_pairs, dim)?;
    Ok(features
        .iter()
        .map(|image| {
            prompts
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| {
                    let logit_gap = 100.0 * (cosine(image, &pair[1]) - cosine(image, &pair[0]));
                    1.0 / (1.0 + logit_gap.exp())
                })
                .collect()
        })
        .collect())
}

/// Average of the largest squared mouth-vertex displacement in each shared frame.
pub fn lip_vertex_error(
    reference: &[f64],
    prediction: &[f64],
    vertices: usize,
    mouth_map: &[usize],
) -> Result<f64> {
    let stride = vertices
        .checked_mul(3)
        .filter(|size| *size > 0)
        .ok_or_else(|| MetricError::new("mouth meshes must have a nonempty vertex dimension"))?;
    if !reference.len().is_multiple_of(stride)
        || !prediction.len().is_multiple_of(stride)
        || reference.is_empty()
        || prediction.is_empty()
        || mouth_map.is_empty()
        || mouth_map.iter().any(|&v| v >= vertices)
        || reference
            .iter()
            .chain(prediction)
            .any(|value| !value.is_finite())
    {
        return Err(MetricError::new(
            "provide finite frames with the same vertices and a valid mouth map",
        ));
    }
    let count = reference.len().min(prediction.len()) / stride;
    let result = reference
        .chunks_exact(stride)
        .zip(prediction.chunks_exact(stride))
        .map(|(a, b)| {
            mouth_map
                .iter()
                .map(|&vertex| {
                    let start = 3 * vertex;
                    a[start..start + 3]
                        .iter()
                        .zip(&b[start..start + 3])
                        .map(|(x, y)| (x - y).powi(2))
                        .sum::<f64>()
                })
                .fold(0.0, f64::max)
                / count as f64
        })
        .sum();
    Ok(result)
}

/// Greedily match token embedding directions and return precision, recall, and F1.
pub fn bertscore(
    reference_embeddings: &[Vec<f64>],
    predicted_embeddings: &[Vec<f64>],
    reference_weights: Option<&[f64]>,
    prediction_weights: Option<&[f64]>,
) -> Result<[f64; 3]> {
    let reference_weights = normalized_weights(reference_weights, reference_embeddings.len())?;
    let prediction_weights = normalized_weights(prediction_weights, predicted_embeddings.len())?;
    if reference_embeddings.is_empty() || predicted_embeddings.is_empty() {
        return Ok([0.0; 3]);
    }
    let dim = reference_embeddings[0].len();
    let actual = unit_embeddings(reference_embeddings, dim)?;
    let predicted = unit_embeddings(predicted_embeddings, dim)?;
    let mut recall = vec![-1.0f64; actual.len()];
    let mut precision = vec![-1.0f64; predicted.len()];
    for (i, a) in actual.iter().enumerate() {
        for (j, b) in predicted.iter().enumerate() {
            let similarity = cosine(a, b);
            recall[i] = recall[i].max(similarity);
            precision[j] = precision[j].max(similarity);
        }
    }
    let weighted = |values: &[f64], weights: &[f64]| {
        values.iter().zip(weights).map(|(v, w)| v * w).sum::<f64>()
    };
    let recall = weighted(&recall, &reference_weights);
    let precision = weighted(&precision, &prediction_weights);
    let f1 = if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };
    Ok([precision, recall, f1])
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| a * b)
        .sum::<f64>()
        .clamp(-1.0, 1.0)
}

fn normalized_weights(weights: Option<&[f64]>, expected: usize) -> Result<Vec<f64>> {
    let Some(weights) = weights else {
        return Ok(vec![1.0 / expected as f64; expected]);
    };
    if weights.len() != expected
        || weights
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
    {
        return Err(MetricError::new(
            "token weights must be finite, nonnegative and match the token count",
        ));
    }
    let maximum = weights.iter().copied().fold(0.0, f64::max);
    if maximum == 0.0 && !weights.is_empty() {
        return Err(MetricError::new(
            "nonempty token weights must have positive total weight",
        ));
    }
    let total = weights.iter().map(|weight| weight / maximum).sum::<f64>();
    Ok(weights
        .iter()
        .map(|weight| (weight / maximum) / total)
        .collect())
}

fn unit_embeddings(rows: &[Vec<f64>], dim: usize) -> Result<Vec<Vec<f64>>> {
    rows.iter()
        .map(|row| {
            if dim == 0 || row.len() != dim || row.iter().any(|x| !x.is_finite()) {
                return Err(MetricError::new(
                    "embedding rows must share one nonempty finite feature dimension",
                ));
            }
            let max = row.iter().map(|x| x.abs()).fold(0.0, f64::max);
            if max == 0.0 {
                return Err(MetricError::new(
                    "each token embedding must have nonzero norm",
                ));
            }
            let norm = row.iter().map(|x| (x / max).powi(2)).sum::<f64>().sqrt();
            Ok(row.iter().map(|x| (x / max) / norm).collect())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_at_k_handles_mixed_tasks_and_saturation() {
        assert!((pass_at_k(&[1, 3, 0], &[5, 6, 8], 2).unwrap() - 0.4).abs() < 1e-14);
        assert_eq!(pass_at_k(&[1], &[5], 5).unwrap(), 1.0);
        assert!(pass_at_k(&[0], &[4], 5).is_err());
    }

    #[test]
    fn perplexity_pools_unmasked_targets_and_stable_logits() {
        let scores = [1000.0, 1000.0, -99.0, 99.0, 0.0, 0.0, 0.0, 0.0];
        let result = perplexity(
            &[0, -100, 0, 1],
            &scores,
            2,
            2,
            Some(-100),
            PerplexityPooling::Token,
        )
        .unwrap();
        assert_eq!(result, vec![2.0]);
        assert_eq!(
            perplexity(&[0, 1], &[0.0; 4], 1, 2, None, PerplexityPooling::None).unwrap(),
            vec![2.0, 2.0]
        );
    }

    #[test]
    fn bertscore_differences_and_explicit_token_weights() {
        let results = bertscore(
            &[vec![1.0, 0.0], vec![0.0, 1.0]],
            &[vec![9.0, 0.0]],
            Some(&[1.0, 3.0]),
            None,
        )
        .unwrap();
        assert_eq!(results, [1.0, 0.25, 0.4]);
        assert_eq!(distinct_n(&["a b a b", "b a"], 2).unwrap(), 0.5);
    }

    #[test]
    fn clip_score_clips_after_aggregation() {
        let truth = [vec![1.0, 0.0], vec![1.0, 0.0]];
        let predicted = [vec![1.0, 0.0], vec![-1.0, 0.0]];
        assert_eq!(clip_score(&truth, &predicted).unwrap(), 0.0);
        assert_eq!(
            clip_image_quality(&truth, &predicted).unwrap(),
            vec![vec![1.0], vec![1.0]]
        );
        assert_eq!(
            lip_vertex_error(&[0.0; 9], &[1.0; 6], 1, &[0]).unwrap(),
            3.0
        );
    }
}
