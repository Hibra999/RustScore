//! Metrics for clustering labels and feature matrices.

use crate::{MetricError, Result};
use std::collections::BTreeMap;

pub mod extra;
pub mod sklearn;
pub mod torch;

/// Combination of the true and predicted entropies for mutual information scores.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AverageMethod {
    Min,
    Geometric,
    Arithmetic,
    Max,
}

impl AverageMethod {
    fn combine(self, left: f64, right: f64) -> f64 {
        match self {
            Self::Min => left.min(right),
            Self::Geometric => (left * right).sqrt(),
            Self::Arithmetic => (left + right) / 2.0,
            Self::Max => left.max(right),
        }
    }
}

/// Select the AMI convention used when its corrected numerator or normalizer is zero.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum AmiCompatibility {
    #[default]
    Legacy,
    Sklearn,
}

/// Distance used to compare feature rows, or precomputed pairwise distances.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Distance {
    Euclidean,
    SquaredEuclidean,
    Manhattan,
    Cosine,
    Precomputed,
}

struct Contingency {
    sample_count: usize,
    truth: BTreeMap<i64, usize>,
    prediction: BTreeMap<i64, usize>,
    joint: BTreeMap<(i64, i64), usize>,
}

impl Contingency {
    fn new(truth: &[i64], prediction: &[i64]) -> Result<Self> {
        if truth.len() != prediction.len() || truth.is_empty() {
            return Err(MetricError::new(
                "label arrays must have the same nonzero length",
            ));
        }
        let mut table = Self {
            sample_count: truth.len(),
            truth: BTreeMap::new(),
            prediction: BTreeMap::new(),
            joint: BTreeMap::new(),
        };
        for (&actual, &predicted) in truth.iter().zip(prediction) {
            *table.truth.entry(actual).or_default() += 1;
            *table.prediction.entry(predicted).or_default() += 1;
            *table.joint.entry((actual, predicted)).or_default() += 1;
        }
        Ok(table)
    }

    fn identical_partitions(&self) -> bool {
        self.truth.len() == self.joint.len() && self.prediction.len() == self.joint.len()
    }

    fn information(&self) -> f64 {
        self.joint
            .iter()
            .map(|(&(actual, predicted), &count)| {
                information_term(
                    self.sample_count,
                    self.truth[&actual],
                    self.prediction[&predicted],
                    count,
                )
            })
            .sum::<f64>()
            .max(0.0)
    }

    fn entropies(&self) -> (f64, f64) {
        (
            entropy_from_counts(self.truth.values().copied(), self.sample_count),
            entropy_from_counts(self.prediction.values().copied(), self.sample_count),
        )
    }

    fn homogeneity_completeness(&self) -> (f64, f64) {
        let (truth_entropy, predicted_entropy) = self.entropies();
        let information = self.information();
        let fraction = |entropy: f64| {
            if entropy == 0.0 {
                1.0
            } else {
                (information / entropy).min(1.0)
            }
        };
        (fraction(truth_entropy), fraction(predicted_entropy))
    }

    fn pair_counts(&self) -> [[u128; 2]; 2] {
        let same_both = self.joint.values().copied().map(pairs).sum::<u128>();
        let same_truth = self.truth.values().copied().map(pairs).sum::<u128>();
        let same_prediction = self.prediction.values().copied().map(pairs).sum::<u128>();
        let only_truth = same_truth - same_both;
        let only_prediction = same_prediction - same_both;
        let different_both = pairs(self.sample_count) - same_truth - only_prediction;
        [[different_both, only_prediction], [only_truth, same_both]]
    }
}

fn pairs(count: usize) -> u128 {
    count as u128 * count.saturating_sub(1) as u128 / 2
}

fn entropy_from_counts(counts: impl Iterator<Item = usize>, total: usize) -> f64 {
    counts
        .map(|count| {
            let probability = count as f64 / total as f64;
            -probability * probability.ln()
        })
        .sum::<f64>()
}

/// Shannon entropy of labels, in nats. A zero-length labeling returns one, as in scikit-learn.
pub fn entropy(labels: &[i64]) -> f64 {
    if labels.is_empty() {
        return 1.0;
    }
    let mut counts = BTreeMap::<i64, usize>::new();
    for &label in labels {
        *counts.entry(label).or_default() += 1;
    }
    entropy_from_counts(counts.into_values(), labels.len())
}

/// Counts by sorted true labels (rows) and sorted predicted labels (columns).
pub fn contingency_matrix(truth: &[i64], prediction: &[i64]) -> Result<Vec<Vec<usize>>> {
    let table = Contingency::new(truth, prediction)?;
    let rows: BTreeMap<_, _> = table.truth.keys().copied().zip(0_usize..).collect();
    let cols: BTreeMap<_, _> = table.prediction.keys().copied().zip(0_usize..).collect();
    let allocation_error = |_| MetricError::new("contingency matrix cannot fit in memory");
    let mut counts = Vec::new();
    counts
        .try_reserve_exact(rows.len())
        .map_err(allocation_error)?;
    for _ in 0..rows.len() {
        let mut row = Vec::new();
        row.try_reserve_exact(cols.len())
            .map_err(allocation_error)?;
        row.resize(cols.len(), 0);
        counts.push(row);
    }
    for ((actual, predicted), count) in table.joint {
        counts[rows[&actual]][cols[&predicted]] = count;
    }
    Ok(counts)
}

/// Dense contingency matrix with a nonnegative constant added to every cell.
pub fn contingency_matrix_with_epsilon(
    truth: &[i64],
    prediction: &[i64],
    eps: f64,
) -> Result<Vec<Vec<f64>>> {
    if !eps.is_finite() || eps < 0.0 {
        return Err(MetricError::new("eps must be finite and nonnegative"));
    }
    Ok(contingency_matrix(truth, prediction)?
        .into_iter()
        .map(|row| row.into_iter().map(|count| count as f64 + eps).collect())
        .collect())
}

/// Confusion matrix of ordered sample pairs, with different and same cluster decisions.
pub fn pair_confusion_matrix(truth: &[i64], prediction: &[i64]) -> Result<[[u128; 2]; 2]> {
    Ok(Contingency::new(truth, prediction)?
        .pair_counts()
        .map(|row| row.map(|count| count * 2)))
}

/// Fraction of sample pairs whose same-cluster decisions agree.
pub fn rand_score(truth: &[i64], prediction: &[i64]) -> Result<f64> {
    let table = Contingency::new(truth, prediction)?;
    let total = pairs(table.sample_count);
    if total == 0 {
        return Ok(1.0);
    }
    let [[different_both, _], [_, same_both]] = table.pair_counts();
    Ok((different_both + same_both) as f64 / total as f64)
}

/// Rand index adjusted for chance agreement between partitions.
pub fn adjusted_rand_index(truth: &[i64], prediction: &[i64]) -> Result<f64> {
    let table = Contingency::new(truth, prediction)?;
    if table.identical_partitions() {
        return Ok(1.0);
    }
    let [[different_both, only_prediction], [only_truth, same_both]] =
        table.pair_counts().map(|row| row.map(|count| count as f64));
    let same_truth = same_both + only_truth;
    let same_prediction = same_both + only_prediction;
    Ok(
        2.0 * (same_both * different_both - only_truth * only_prediction)
            / (same_truth * (different_both + only_truth)
                + same_prediction * (different_both + only_prediction)),
    )
}

/// Geometric mean of pairwise precision and recall.
pub fn fowlkes_mallows_score(truth: &[i64], prediction: &[i64]) -> Result<f64> {
    let [[_, only_prediction], [only_truth, same_both]] = Contingency::new(truth, prediction)?
        .pair_counts()
        .map(|row| row.map(|count| count as f64));
    if same_both == 0.0 {
        return Ok(0.0);
    }
    let same_truth = same_both + only_truth;
    let same_prediction = same_both + only_prediction;
    Ok((same_both / same_truth * (same_both / same_prediction)).sqrt())
}

fn information_term(samples: usize, left: usize, right: usize, overlap: usize) -> f64 {
    if overlap == 0 {
        return 0.0;
    }
    overlap as f64 / samples as f64
        * ((samples as f64 * overlap as f64) / (left as f64 * right as f64)).ln()
}

/// Mutual information between label partitions, measured in nats.
pub fn mutual_information(truth: &[i64], prediction: &[i64]) -> Result<f64> {
    Ok(Contingency::new(truth, prediction)?.information())
}

/// Mutual information of a nonempty rectangular contingency matrix of integral counts.
pub fn mutual_information_from_contingency(counts: &[Vec<usize>]) -> Result<f64> {
    let (row_totals, column_totals, total) = dense_marginals(counts)?;
    if total == 0 {
        return Ok(0.0);
    }
    let mut information = 0.0;
    for (row, row_total) in counts.iter().zip(row_totals) {
        for (&count, &column_total) in row.iter().zip(&column_totals) {
            information += information_term(total, row_total, column_total, count);
        }
    }
    Ok(information.max(0.0))
}

fn dense_marginals(counts: &[Vec<usize>]) -> Result<(Vec<usize>, Vec<usize>, usize)> {
    let width = counts.first().map_or(0, Vec::len);
    if width == 0 || counts.iter().any(|row| row.len() != width) {
        return Err(MetricError::new(
            "contingency must be a nonempty rectangular matrix",
        ));
    }
    let checked_add = |left: usize, right: usize| {
        left.checked_add(right).ok_or_else(|| {
            MetricError::new("total contingency count exceeds the supported integer range")
        })
    };
    let mut column_totals = vec![0; width];
    let mut row_totals = Vec::with_capacity(counts.len());
    let mut total = 0;
    for row in counts {
        let mut row_total = 0;
        for (&count, column_total) in row.iter().zip(&mut column_totals) {
            row_total = checked_add(row_total, count)?;
            *column_total = checked_add(*column_total, count)?;
        }
        total = checked_add(total, row_total)?;
        row_totals.push(row_total);
    }
    Ok((row_totals, column_totals, total))
}

/// Mutual information divided by a generalized mean of the label entropies.
pub fn normalized_mutual_info_score(
    truth: &[i64],
    prediction: &[i64],
    average: AverageMethod,
) -> Result<f64> {
    let table = Contingency::new(truth, prediction)?;
    if table.identical_partitions() {
        return Ok(1.0);
    }
    let mutual_information = table.information();
    if mutual_information == 0.0 {
        return Ok(0.0);
    }
    let (truth_entropy, prediction_entropy) = table.entropies();
    Ok((mutual_information / average.combine(truth_entropy, prediction_entropy)).min(1.0))
}

fn expected_cell_information(samples: usize, left: usize, right: usize) -> f64 {
    let lower = left.saturating_sub(samples - right);
    let upper = left.min(right);
    let mode = (((left as u128 + 1) * (right as u128 + 1)) / (samples as u128 + 2)) as usize;
    let mut total = information_term(samples, left, right, mode);
    let mut mass = 1.0;
    let mut weight = 1.0;

    // Start at the hypergeometric mode. Relative masses avoid computing huge binomials.
    for overlap in mode..upper {
        let outside_both = samples - left - (right - overlap);
        weight *= ((left - overlap) as f64 * (right - overlap) as f64)
            / ((overlap + 1) as f64 * (outside_both + 1) as f64);
        if weight == 0.0 {
            break;
        }
        mass += weight;
        total += weight * information_term(samples, left, right, overlap + 1);
    }

    weight = 1.0;
    for overlap in ((lower + 1)..=mode).rev() {
        let outside_both = samples - left - (right - overlap);
        weight *= (overlap as f64 * outside_both as f64)
            / ((left - overlap + 1) as f64 * (right - overlap + 1) as f64);
        if weight == 0.0 {
            break;
        }
        mass += weight;
        total += weight * information_term(samples, left, right, overlap - 1);
    }

    total / mass
}

fn expected_information(
    sample_count: usize,
    truth_sizes: impl Iterator<Item = usize>,
    prediction_sizes: impl Iterator<Item = usize>,
) -> f64 {
    fn frequencies(counts: impl Iterator<Item = usize>) -> BTreeMap<usize, usize> {
        let mut sizes = BTreeMap::<usize, usize>::new();
        for count in counts.filter(|&count| count > 0) {
            *sizes.entry(count).or_default() += 1;
        }
        sizes
    }
    let truth_sizes = frequencies(truth_sizes);
    let prediction_sizes = frequencies(prediction_sizes);
    let mut expected = 0.0;
    for (truth_size, truth_count) in truth_sizes {
        for (&prediction_size, &prediction_count) in &prediction_sizes {
            expected += truth_count as f64
                * prediction_count as f64
                * expected_cell_information(sample_count, truth_size, prediction_size);
        }
    }
    expected
}

/// Mutual information adjusted for chance under fixed cluster sizes.
pub fn adjusted_mutual_info_score(
    truth: &[i64],
    prediction: &[i64],
    average: AverageMethod,
) -> Result<f64> {
    adjusted_mutual_info_score_with_compatibility(
        truth,
        prediction,
        average,
        AmiCompatibility::Legacy,
    )
}

/// AMI with an explicit convention for correcting zero residual and normalization.
/// The sklearn mode gives one for the minimum-entropy limit when one nontrivial
/// partition consists entirely of singletons.
pub fn adjusted_mutual_info_score_with_compatibility(
    truth: &[i64],
    prediction: &[i64],
    average: AverageMethod,
    compatibility: AmiCompatibility,
) -> Result<f64> {
    if truth.is_empty() && prediction.is_empty() && compatibility == AmiCompatibility::Sklearn {
        return Ok(1.0);
    }
    let table = Contingency::new(truth, prediction)?;
    if table.identical_partitions() {
        return Ok(1.0);
    }
    let cluster_counts = [table.truth.len(), table.prediction.len()];
    if cluster_counts.contains(&1) {
        return Ok(0.0);
    }
    if cluster_counts.contains(&table.sample_count) {
        return Ok(f64::from(
            average == AverageMethod::Min && compatibility == AmiCompatibility::Sklearn,
        ));
    }
    let expected = expected_information(
        table.sample_count,
        table.truth.values().copied(),
        table.prediction.values().copied(),
    );
    let (truth_entropy, prediction_entropy) = table.entropies();
    let normalizer = average.combine(truth_entropy, prediction_entropy) - expected;
    let residual = table.information() - expected;
    if compatibility == AmiCompatibility::Sklearn {
        let epsilon_floor = |value: f64| {
            if value < 0.0 {
                value.min(-f64::EPSILON)
            } else {
                value.max(f64::EPSILON)
            }
        };
        Ok(epsilon_floor(residual) / epsilon_floor(normalizer))
    } else {
        Ok((residual / normalizer.max(f64::EPSILON)).min(1.0))
    }
}

/// Fraction of true-label entropy explained by the predicted clusters.
pub fn homogeneity_score(truth: &[i64], prediction: &[i64]) -> Result<f64> {
    Ok(Contingency::new(truth, prediction)?
        .homogeneity_completeness()
        .0)
}

/// Fraction of predicted-cluster entropy explained by the true labels.
pub fn completeness_score(truth: &[i64], prediction: &[i64]) -> Result<f64> {
    Ok(Contingency::new(truth, prediction)?
        .homogeneity_completeness()
        .1)
}

/// Weighted harmonic mean of homogeneity and completeness.
pub fn v_measure_score(truth: &[i64], prediction: &[i64], beta: f64) -> Result<f64> {
    if !beta.is_finite() || beta <= 0.0 {
        return Err(MetricError::new("beta must be positive and finite"));
    }
    let (homogeneity, completeness) =
        Contingency::new(truth, prediction)?.homogeneity_completeness();
    Ok(v_measure(homogeneity, completeness, beta))
}

/// Compute homogeneity, completeness and V-measure from the same contingency table.
pub fn homogeneity_completeness_v_measure(
    truth: &[i64],
    prediction: &[i64],
    beta: f64,
) -> Result<[f64; 3]> {
    if !beta.is_finite() || beta < 0.0 {
        return Err(MetricError::new("beta must be finite and nonnegative"));
    }
    if truth.is_empty() && prediction.is_empty() {
        return Ok([1.0; 3]);
    }
    let (homogeneity, completeness) =
        Contingency::new(truth, prediction)?.homogeneity_completeness();
    if beta == 0.0 && homogeneity > 0.0 && completeness == 0.0 {
        return Err(MetricError::new(
            "V-measure denominator is zero for beta=0 and this partition",
        ));
    }
    Ok([
        homogeneity,
        completeness,
        v_measure(homogeneity, completeness, beta),
    ])
}

fn v_measure(homogeneity: f64, completeness: f64, beta: f64) -> f64 {
    if homogeneity == 0.0 || completeness == 0.0 {
        return 0.0;
    }
    let completeness_weight = beta / (1.0 + beta);
    let homogeneity_weight = 1.0 / (1.0 + beta);
    (homogeneity * completeness
        / (completeness_weight * homogeneity + homogeneity_weight * completeness))
        .min(1.0)
}

struct FeatureClusters {
    members: Vec<Vec<usize>>,
    assignments: Vec<usize>,
    width: usize,
}

impl FeatureClusters {
    fn new(features: &[Vec<f64>], labels: &[i64]) -> Result<Self> {
        Self::group(features, labels, false)
    }

    fn group(features: &[Vec<f64>], labels: &[i64], allow_all_singletons: bool) -> Result<Self> {
        let width = features.first().map_or(0, Vec::len);
        if width == 0 || features.len() != labels.len() {
            return Err(MetricError::new(
                "feature matrix must have one nonempty row per label",
            ));
        }
        if features
            .iter()
            .any(|row| row.len() != width || row.iter().any(|value| !value.is_finite()))
        {
            return Err(MetricError::new(
                "feature matrix must be rectangular with finite values",
            ));
        }
        let mut cluster_ids = BTreeMap::new();
        let mut members = Vec::new();
        let assignments = labels
            .iter()
            .enumerate()
            .map(|(row, &label)| {
                let id = *cluster_ids.entry(label).or_insert_with(|| {
                    members.push(Vec::new());
                    members.len() - 1
                });
                members[id].push(row);
                id
            })
            .collect();
        if members.len() < 2 || (!allow_all_singletons && members.len() == features.len()) {
            return Err(MetricError::new(if allow_all_singletons {
                "Dunn index requires at least two clusters"
            } else {
                "cluster count must be between 2 and sample count minus 1"
            }));
        }
        Ok(Self {
            members,
            assignments,
            width,
        })
    }

    fn centroid(
        &self,
        features: &[Vec<f64>],
        rows: impl ExactSizeIterator<Item = usize>,
    ) -> Vec<f64> {
        let count = rows.len() as f64;
        let mut center = vec![0.0; self.width];
        for row in rows {
            for (coordinate, &value) in center.iter_mut().zip(&features[row]) {
                *coordinate += value / count;
            }
        }
        center
    }
}

fn euclidean(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .fold(0.0, |norm, (&a, &b)| norm.hypot(a - b))
}

fn cosine_distance(left: &[f64], right: &[f64]) -> f64 {
    let scale = |row: &[f64]| row.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let left_scale = scale(left);
    let right_scale = scale(right);
    if left_scale == 0.0 || right_scale == 0.0 {
        return 1.0;
    }
    let (mut dot, mut left_squared_norm, mut right_squared_norm) = (0.0, 0.0, 0.0);
    for (&a, &b) in left.iter().zip(right) {
        let a = a / left_scale;
        let b = b / right_scale;
        dot += a * b;
        left_squared_norm += a * a;
        right_squared_norm += b * b;
    }
    1.0 - (dot / (left_squared_norm * right_squared_norm).sqrt()).clamp(-1.0, 1.0)
}

fn feature_distance(left: &[f64], right: &[f64], distance: Distance) -> Result<f64> {
    let value = match distance {
        Distance::Euclidean => euclidean(left, right),
        Distance::SquaredEuclidean => euclidean(left, right).powi(2),
        Distance::Manhattan => left.iter().zip(right).map(|(&a, &b)| (a - b).abs()).sum(),
        Distance::Cosine => cosine_distance(left, right),
        Distance::Precomputed => {
            return Err(MetricError::new("centroid distances require feature rows"))
        }
    };
    finite_score(value)
}

fn finite_score(value: f64) -> Result<f64> {
    if !value.is_finite() {
        return Err(MetricError::new(
            "clustering calculation exceeds the finite floating-point range",
        ));
    }
    Ok(value)
}

fn validate_distances(distances: &[Vec<f64>], width: usize) -> Result<()> {
    if width != distances.len() {
        return Err(MetricError::new(
            "precomputed distance matrix must be square",
        ));
    }
    for (i, row) in distances.iter().enumerate() {
        if row[i] != 0.0
            || row[..i]
                .iter()
                .enumerate()
                .any(|(j, &d)| d < 0.0 || d != distances[j][i])
        {
            return Err(MetricError::new(
                "precomputed distances must be nonnegative and symmetric with a zero diagonal",
            ));
        }
    }
    Ok(())
}

/// Mean silhouette coefficient. Singleton clusters contribute zero.
pub fn silhouette_score(features: &[Vec<f64>], labels: &[i64], distance: Distance) -> Result<f64> {
    let scores = silhouette_samples(features, labels, distance)?;
    Ok(scores.iter().sum::<f64>() / scores.len() as f64)
}

/// Silhouette coefficient for each sample in input order. Singleton clusters score zero.
pub fn silhouette_samples(
    features: &[Vec<f64>],
    labels: &[i64],
    distance: Distance,
) -> Result<Vec<f64>> {
    let clusters = FeatureClusters::new(features, labels)?;
    if distance == Distance::Precomputed {
        validate_distances(features, clusters.width)?;
    }
    let mut scores = Vec::with_capacity(features.len());
    let mut means = vec![0.0; clusters.members.len()];
    for (i, row) in features.iter().enumerate() {
        let own_cluster = clusters.assignments[i];
        if clusters.members[own_cluster].len() == 1 {
            scores.push(0.0);
            continue;
        }
        means.fill(0.0);
        for (j, other_row) in features.iter().enumerate() {
            if i == j {
                continue;
            }
            let cluster = clusters.assignments[j];
            let count = clusters.members[cluster].len() - usize::from(cluster == own_cluster);
            let value = if distance == Distance::Precomputed {
                row[j]
            } else {
                feature_distance(row, other_row, distance)?
            };
            means[cluster] += value / count as f64;
        }
        let within = finite_score(means[own_cluster])?;
        let mut nearest = f64::INFINITY;
        for (cluster, &mean) in means.iter().enumerate() {
            if cluster != own_cluster {
                nearest = nearest.min(finite_score(mean)?);
            }
        }
        let scale = within.max(nearest);
        scores.push(if scale > 0.0 {
            (nearest - within) / scale
        } else {
            0.0
        });
    }
    Ok(scores)
}

/// Ratio of between-cluster and within-cluster dispersion, with degrees-of-freedom correction.
pub fn calinski_harabasz_index(features: &[Vec<f64>], labels: &[i64]) -> Result<f64> {
    let clusters = FeatureClusters::new(features, labels)?;
    let center = clusters.centroid(features, 0..features.len());
    let (mut between, mut within) = (0.0, 0.0);
    for members in &clusters.members {
        let centroid = clusters.centroid(features, members.iter().copied());
        between += members.len() as f64
            * feature_distance(&centroid, &center, Distance::SquaredEuclidean)?;
        for &row in members {
            within += feature_distance(&features[row], &centroid, Distance::SquaredEuclidean)?;
        }
    }
    let within = finite_score(within)?;
    let between = finite_score(between)?;
    if within == 0.0 {
        return Ok(1.0);
    }
    let count = clusters.members.len();
    finite_score((between / (count - 1) as f64) / (within / (features.len() - count) as f64))
}

/// Mean worst ratio of cluster scatter to centroid distance.
pub fn davies_bouldin_index(
    features: &[Vec<f64>],
    labels: &[i64],
    distance: Distance,
) -> Result<f64> {
    if distance == Distance::Precomputed {
        return Err(MetricError::new("centroid distances require feature rows"));
    }
    let clusters = FeatureClusters::new(features, labels)?;
    let mut centers = Vec::with_capacity(clusters.members.len());
    let mut scatters = Vec::with_capacity(clusters.members.len());
    for members in &clusters.members {
        let centroid = clusters.centroid(features, members.iter().copied());
        let mut scatter = 0.0;
        if members.len() > 1 {
            for &row in members {
                scatter +=
                    feature_distance(&features[row], &centroid, distance)? / members.len() as f64;
            }
        }
        scatters.push(finite_score(scatter)?);
        centers.push(centroid);
    }
    let mut worst = vec![0.0_f64; centers.len()];
    for i in 0..centers.len() {
        for j in 0..i {
            let separation = feature_distance(&centers[i], &centers[j], distance)?;
            let scatter = finite_score(scatters[i] + scatters[j])?;
            if separation == 0.0 {
                if scatter > 0.0 {
                    return Err(MetricError::new("Davies-Bouldin index is undefined for coinciding centroids with nonzero scatter"));
                }
                continue;
            }
            let ratio = finite_score(scatter / separation)?;
            worst[i] = worst[i].max(ratio);
            worst[j] = worst[j].max(ratio);
        }
    }
    finite_score(worst.iter().map(|value| value / centers.len() as f64).sum())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn independent_balanced_partitions() {
        let actual = [0, 0, 1, 1];
        let predicted = [0, 1, 0, 1];
        assert_eq!(
            pair_confusion_matrix(&actual, &predicted).unwrap(),
            [[4, 4], [4, 0]]
        );
        assert_eq!(
            pair_confusion_matrix(&actual, &[0, 0, 0, 1]).unwrap(),
            [[4, 4], [2, 2]]
        );
        close(rand_score(&actual, &predicted).unwrap(), 1.0 / 3.0);
        close(adjusted_rand_index(&actual, &predicted).unwrap(), -0.5);
        close(mutual_information(&actual, &predicted).unwrap(), 0.0);
        close(
            normalized_mutual_info_score(&actual, &predicted, AverageMethod::Geometric).unwrap(),
            0.0,
        );
        close(
            adjusted_mutual_info_score(&actual, &predicted, AverageMethod::Arithmetic).unwrap(),
            -0.5,
        );
        close(homogeneity_score(&actual, &predicted).unwrap(), 0.0);
        close(completeness_score(&actual, &predicted).unwrap(), 0.0);
        close(v_measure_score(&actual, &predicted, 1.0).unwrap(), 0.0);
        close(fowlkes_mallows_score(&actual, &predicted).unwrap(), 0.0);
    }

    #[test]
    fn label_permutations_do_not_change_cluster_agreement() {
        let actual = [0, 0, 1, 1];
        let predicted = [99, 99, -32, -32];
        assert_eq!(
            contingency_matrix(&actual, &predicted).unwrap(),
            vec![vec![0, 2], vec![2, 0]]
        );
        close(rand_score(&actual, &predicted).unwrap(), 1.0);
        close(adjusted_rand_index(&actual, &predicted).unwrap(), 1.0);
        close(
            mutual_information(&actual, &predicted).unwrap(),
            2.0_f64.ln(),
        );
        close(
            normalized_mutual_info_score(&actual, &predicted, AverageMethod::Max).unwrap(),
            1.0,
        );
        close(
            adjusted_mutual_info_score(&actual, &predicted, AverageMethod::Min).unwrap(),
            1.0,
        );
        close(v_measure_score(&actual, &predicted, 2.0).unwrap(), 1.0);
        close(fowlkes_mallows_score(&actual, &predicted).unwrap(), 1.0);
    }

    #[test]
    fn nested_partitions_and_degenerate_adjustments() {
        let actual = [0, 0, 0, 1, 1, 1];
        let predicted = [0, 0, 1, 2, 2, 2];
        let finer_entropy = -(1.0_f64 / 3.0) * (1.0_f64 / 3.0).ln()
            - (1.0_f64 / 6.0) * (1.0_f64 / 6.0).ln()
            + 2.0_f64.ln() / 2.0;
        let completeness = 2.0_f64.ln() / finer_entropy;
        close(homogeneity_score(&actual, &predicted).unwrap(), 1.0);
        close(
            completeness_score(&actual, &predicted).unwrap(),
            completeness,
        );
        close(
            v_measure_score(&actual, &predicted, 2.0).unwrap(),
            3.0 * completeness / (2.0 + completeness),
        );
        close(
            normalized_mutual_info_score(&actual, &predicted, AverageMethod::Min).unwrap(),
            1.0,
        );
        close(
            normalized_mutual_info_score(&actual, &predicted, AverageMethod::Max).unwrap(),
            completeness,
        );
        close(
            adjusted_mutual_info_score(&actual, &predicted, AverageMethod::Min).unwrap(),
            1.0,
        );
        close(
            adjusted_mutual_info_score(&[0, 1, 2, 3, 4, 5], &predicted, AverageMethod::Min)
                .unwrap(),
            0.0,
        );
        close(
            normalized_mutual_info_score(&[0, 0], &[1, 1], AverageMethod::Geometric).unwrap(),
            1.0,
        );
        close(
            normalized_mutual_info_score(&[0, 0], &[0, 1], AverageMethod::Min).unwrap(),
            0.0,
        );
        assert!(v_measure_score(&actual, &predicted, f64::NAN).is_err());
        assert!(mutual_information(&[], &[]).is_err());
        assert!(rand_score(&actual, &[1]).is_err());
    }

    #[test]
    fn feature_metrics_and_precomputed_distances() {
        let features = vec![vec![0.0], vec![2.0], vec![8.0], vec![10.0]];
        let labels = [0, 0, 1, 1];
        let distances = features
            .iter()
            .map(|a| features.iter().map(|b| euclidean(a, b)).collect())
            .collect::<Vec<_>>();
        for metric in [Distance::Euclidean, Distance::Manhattan] {
            close(
                silhouette_score(&features, &labels, metric).unwrap(),
                47.0 / 63.0,
            );
            close(
                davies_bouldin_index(&features, &labels, metric).unwrap(),
                0.25,
            );
        }
        close(
            silhouette_score(&distances, &labels, Distance::Precomputed).unwrap(),
            47.0 / 63.0,
        );
        let scores = silhouette_samples(&distances, &labels, Distance::Precomputed).unwrap();
        assert_eq!(scores.len(), labels.len());
        for (score, expected) in
            scores
                .into_iter()
                .zip([7.0 / 9.0, 5.0 / 7.0, 5.0 / 7.0, 7.0 / 9.0])
        {
            close(score, expected);
        }
        close(calinski_harabasz_index(&features, &labels).unwrap(), 32.0);
        close(
            silhouette_score(&features, &[0, 0, 1, 2], Distance::Euclidean).unwrap(),
            17.0 / 48.0,
        );
        assert!(silhouette_score(&features, &labels, Distance::Precomputed).is_err());
        assert!(silhouette_score(&features, &[0, 0, 0, 0], Distance::Euclidean).is_err());
        assert!(calinski_harabasz_index(&features, &[0, 1, 2, 3]).is_err());
        assert!(davies_bouldin_index(&features, &labels, Distance::Precomputed).is_err());
        let coinciding_centroids = vec![vec![-1.0], vec![1.0], vec![-2.0], vec![2.0]];
        assert!(davies_bouldin_index(&coinciding_centroids, &labels, Distance::Euclidean).is_err());
        let cosine = vec![
            vec![1.0, 0.0],
            vec![2.0, 0.0],
            vec![0.0, 1.0],
            vec![0.0, 2.0],
        ];
        close(
            silhouette_score(&cosine, &labels, Distance::Cosine).unwrap(),
            1.0,
        );
        close(
            davies_bouldin_index(&cosine, &labels, Distance::Cosine).unwrap(),
            0.0,
        );
    }
}
