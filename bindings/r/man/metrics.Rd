\name{rustscore_metrics}
\alias{mean_absolute_error}
\alias{mean_squared_error}
\alias{root_mean_squared_error}
\alias{mean_bias_deviation}
\alias{r_squared}
\alias{adjusted_r_squared}
\alias{mean_absolute_percentage_error}
\alias{symmetric_mean_absolute_percentage_error}
\alias{huber_loss}
\alias{relative_squared_error}
\alias{mean_squared_log_error}
\alias{root_mean_squared_log_error}
\alias{log_cosh_loss}
\alias{explained_variance}
\alias{median_absolute_error}
\alias{max_error}
\alias{mean_tweedie_deviance}
\alias{mean_pinball_loss}
\alias{accuracy_score}
\alias{precision_score}
\alias{recall_score}
\alias{balanced_accuracy}
\alias{matthews_correlation_coefficient}
\alias{cohens_kappa}
\alias{f1_score}
\alias{confusion_matrix}
\alias{fbeta_score}
\alias{jaccard_score}
\alias{hamming_loss}
\alias{log_loss}
\alias{top_k_accuracy}
\alias{adjusted_rand_index}
\alias{adjusted_rand_score}
\alias{normalized_mutual_info_score}
\alias{homogeneity_score}
\alias{completeness_score}
\alias{mutual_information}
\alias{mutual_info_score}
\alias{v_measure_score}
\alias{rand_score}
\alias{adjusted_mutual_info_score}
\alias{fowlkes_mallows_score}
\alias{contingency_matrix}
\alias{silhouette_score}
\alias{calinski_harabasz_index}
\alias{calinski_harabasz_score}
\alias{davies_bouldin_index}
\alias{davies_bouldin_score}
\alias{dice_score}
\alias{iou_score}
\alias{sensitivity}
\alias{specificity}
\alias{segmentation_precision}
\alias{hausdorff_distance}
\alias{average_symmetric_surface_distance}
\alias{assd}
\alias{psnr}
\alias{ssim}
\alias{euclidean_distances}
\alias{nan_euclidean_distances}
\alias{haversine_distances}
\alias{manhattan_distances}
\alias{cosine_similarity}
\alias{cosine_distances}
\alias{linear_kernel}
\alias{polynomial_kernel}
\alias{poly_kernel}
\alias{sigmoid_kernel}
\alias{rbf_kernel}
\alias{laplacian_kernel}
\alias{additive_chi2_kernel}
\alias{chi2_kernel}
\alias{paired_euclidean_distances}
\alias{paired_manhattan_distances}
\alias{paired_cosine_distances}
\alias{silhouette_samples}
\alias{pair_confusion_matrix}
\alias{brier_score_loss}
\alias{roc_auc_score}
\alias{average_precision_score}
\alias{roc_curve}
\alias{precision_recall_curve}
\alias{expected_calibration_error}
\alias{coverage_error}
\alias{label_ranking_average_precision_score}
\alias{label_ranking_loss}
\alias{demographic_parity}
\alias{equal_opportunity}
\alias{equalized_odds}
\alias{mase}
\alias{mean_absolute_scaled_error}
\alias{weighted_interval_score}
\alias{brier_survival}
\alias{brier_survival_vec}
\alias{brier_survival_integrated}
\alias{brier_survival_integrated_vec}
\alias{roc_auc_survival}
\alias{roc_auc_survival_vec}
\alias{roc_curve_survival}
\alias{concordance_survival}
\alias{concordance_survival_vec}
\alias{royston_survival}
\alias{royston_survival_vec}
\title{Model evaluation metrics}
\description{Evaluate regression, classification, clustering, segmentation, and paired images using Rust.}
\usage{
mean_absolute_error(y_true, y_pred, sample_weights=NULL, method="mean",
  multioutput="uniform_average")
mean_squared_error(y_true, y_pred, squared=TRUE, sample_weights=NULL, method="mean",
  multioutput="uniform_average")
root_mean_squared_error(y_true, y_pred, sample_weights=NULL, method="mean",
  multioutput="uniform_average")
mean_bias_deviation(y_true, y_pred, sample_weights=NULL, method="mean",
  multioutput="uniform_average", relative=FALSE)
r_squared(y_true, y_pred, sample_weights=NULL, adjusted=FALSE, n_features=NULL,
  method="standard", epsilon=1e-10, multioutput="uniform_average")
adjusted_r_squared(y_true, y_pred, n_features, sample_weights=NULL,
  method="standard", epsilon=1e-10, multioutput="uniform_average")
mean_absolute_percentage_error(y_true, y_pred, sample_weights=NULL, method="mean",
  multioutput="uniform_average", epsilon=1e-10)
symmetric_mean_absolute_percentage_error(y_true, y_pred, sample_weights=NULL,
  method="mean", multioutput="uniform_average", epsilon=1e-10)
huber_loss(y_true, y_pred, delta=1, sample_weights=NULL, method="mean",
  multioutput="uniform_average")
relative_squared_error(y_true, y_pred, sample_weights=NULL, baseline="mean",
  epsilon=1e-10)
mean_squared_log_error(y_true, y_pred, squared=TRUE, sample_weights=NULL,
  method="mean", multioutput="uniform_average", epsilon=1e-15)
root_mean_squared_log_error(y_true, y_pred, sample_weights=NULL, method="mean",
  multioutput="uniform_average", epsilon=1e-15)
log_cosh_loss(y_true, y_pred, sample_weights=NULL, method="mean",
  multioutput="uniform_average", approximate=FALSE)
explained_variance(y_true, y_pred, sample_weights=NULL,
  multioutput="uniform_average", method="standard", epsilon=1e-10)
median_absolute_error(y_true, y_pred, sample_weights=NULL, scale=NULL)
max_error(y_true, y_pred, sample_weights=NULL, return_index=FALSE)
mean_tweedie_deviance(y_true, y_pred, p=0, sample_weights=NULL, method="mean",
  multioutput="uniform_average", epsilon=1e-10, safe_log=TRUE)
mean_pinball_loss(y_true, y_pred, tau=0.5, sample_weights=NULL, method="mean",
  multioutput="uniform_average")
accuracy_score(y_true, y_pred, normalize=TRUE, sample_weights=NULL)
precision_score(y_true, y_pred, average=NULL, pos_label=NULL, zero_division=0,
  sample_weights=NULL)
recall_score(y_true, y_pred, average=NULL, pos_label=NULL, zero_division=0,
  sample_weights=NULL)
balanced_accuracy(y_true, y_pred, adjusted=FALSE, sample_weights=NULL)
matthews_correlation_coefficient(y_true, y_pred, average="macro",
  sample_weights=NULL)
cohens_kappa(y_true, y_pred, weights="unweighted", sample_weights=NULL)
f1_score(y_true, y_pred, average=NULL, pos_label=NULL, zero_division=0,
  sample_weights=NULL)
confusion_matrix(y_true, y_pred)
fbeta_score(y_true, y_pred, beta, average=NULL, pos_label=NULL, zero_division=0,
  sample_weights=NULL)
jaccard_score(y_true, y_pred, average=NULL, pos_label=NULL, zero_division=0,
  sample_weights=NULL)
hamming_loss(y_true, y_pred)
log_loss(y_true, y_pred, labels=NULL)
top_k_accuracy(y_true, y_pred, labels=NULL, k=2)
adjusted_rand_index(y_true, y_pred)
adjusted_rand_score(y_true, y_pred)
normalized_mutual_info_score(y_true, y_pred, average_method="geometric")
homogeneity_score(y_true, y_pred)
completeness_score(y_true, y_pred)
mutual_information(y_true, y_pred)
mutual_info_score(y_true, y_pred)
v_measure_score(y_true, y_pred, beta=1)
rand_score(y_true, y_pred)
adjusted_mutual_info_score(y_true, y_pred, average_method="arithmetic")
fowlkes_mallows_score(y_true, y_pred)
contingency_matrix(y_true, y_pred)
silhouette_score(x, labels, metric="euclidean")
calinski_harabasz_index(x, labels)
calinski_harabasz_score(x, labels)
davies_bouldin_index(x, labels, metric="euclidean")
davies_bouldin_score(x, labels, metric="euclidean")
dice_score(y_true, y_pred, label=1, is_probabilistic=FALSE, threshold=0.5,
  smooth=1e-06, is_binary=FALSE, is_multiclass=FALSE, n_classes=NULL,
  ignore_background=FALSE, average="macro")
iou_score(y_true, y_pred, label=1, is_probabilistic=FALSE, threshold=0.5,
  smooth=1e-06, is_binary=FALSE, is_multiclass=FALSE, n_classes=NULL,
  ignore_background=FALSE, average="macro")
sensitivity(y_true, y_pred, label=1, is_probabilistic=FALSE, threshold=0.5,
  smooth=1e-06)
specificity(y_true, y_pred, label=1, is_probabilistic=FALSE, threshold=0.5,
  smooth=1e-06)
segmentation_precision(y_true, y_pred, label=1, is_probabilistic=FALSE,
  threshold=0.5, smooth=1e-06)
hausdorff_distance(y_true, y_pred, label=1, is_probabilistic=FALSE, threshold=0.5,
  spacing=NULL, percentile=NULL)
average_symmetric_surface_distance(y_true, y_pred, label=1, is_probabilistic=FALSE,
  threshold=0.5, spacing=NULL)
assd(y_true, y_pred, label=1, is_probabilistic=FALSE, threshold=0.5, spacing=NULL)
psnr(y_true, y_pred, data_range=1)
ssim(y_true, y_pred, data_range=255, window_size=11, channel_axis=NULL,
  multichannel=FALSE, dynamic_range=NULL)
euclidean_distances(x, y=NULL, squared=FALSE)
nan_euclidean_distances(x, y=NULL, squared=FALSE, missing_values=NULL)
haversine_distances(x, y=NULL)
manhattan_distances(x, y=NULL)
cosine_similarity(x, y=NULL, dense_output=TRUE)
cosine_distances(x, y=NULL)
linear_kernel(x, y=NULL, dense_output=TRUE)
polynomial_kernel(x, y=NULL, degree=3, gamma=NULL, coef0=1)
poly_kernel(x, y=NULL, degree=3, gamma=NULL, coef0=1)
sigmoid_kernel(x, y=NULL, gamma=NULL, coef0=1)
rbf_kernel(x, y=NULL, gamma=NULL)
laplacian_kernel(x, y=NULL, gamma=NULL)
additive_chi2_kernel(x, y=NULL)
chi2_kernel(x, y=NULL, gamma=1)
paired_euclidean_distances(x, y)
paired_manhattan_distances(x, y)
paired_cosine_distances(x, y)
silhouette_samples(x, labels, metric="euclidean")
pair_confusion_matrix(y_true, y_pred)
brier_score_loss(y_true, y_pred, pos_label=NULL, sample_weights=NULL, labels=NULL,
  scale_by_half="auto")
roc_auc_score(y_true, y_pred, pos_label=NULL, sample_weights=NULL, labels=NULL,
  average="macro")
average_precision_score(y_true, y_pred, pos_label=NULL, sample_weights=NULL,
  labels=NULL, average="macro")
roc_curve(y_true, y_pred, pos_label=NULL, sample_weights=NULL)
precision_recall_curve(y_true, y_pred, pos_label=NULL, sample_weights=NULL)
expected_calibration_error(y_true, y_pred, labels=NULL, n_bins=10,
  sample_weights=NULL)
coverage_error(y_true, y_pred, sample_weights=NULL)
label_ranking_average_precision_score(y_true, y_pred, sample_weights=NULL)
label_ranking_loss(y_true, y_pred, sample_weights=NULL)
demographic_parity(y_true, y_pred, groups, pos_label=NULL, sample_weights=NULL)
equal_opportunity(y_true, y_pred, groups, pos_label=NULL, sample_weights=NULL)
equalized_odds(y_true, y_pred, groups, pos_label=NULL, sample_weights=NULL)
mase(y_true, y_pred, training, periodicity=1, sample_weights=NULL,
  multioutput="uniform_average")
mean_absolute_scaled_error(y_true, y_pred, training, periodicity=1,
  sample_weights=NULL, multioutput="uniform_average")
weighted_interval_score(y_true, y_pred, quantile_levels=NULL,
  estimate_quantile_levels=NULL, quantile_estimate_nas="impute", na_rm=FALSE,
  case_weights=NULL)
brier_survival(y_true, y_pred, times, sample_weights=NULL, censoring_weights=NULL,
  censoring_truth=NULL)
brier_survival_vec(y_true, y_pred, times, sample_weights=NULL,
  censoring_weights=NULL, censoring_truth=NULL)
brier_survival_integrated(y_true, y_pred, times, sample_weights=NULL,
  censoring_weights=NULL, censoring_truth=NULL)
brier_survival_integrated_vec(y_true, y_pred, times, sample_weights=NULL,
  censoring_weights=NULL, censoring_truth=NULL)
roc_auc_survival(y_true, y_pred, times, sample_weights=NULL, censoring_weights=NULL,
  censoring_truth=NULL)
roc_auc_survival_vec(y_true, y_pred, times, sample_weights=NULL,
  censoring_weights=NULL, censoring_truth=NULL)
roc_curve_survival(y_true, y_pred, times, sample_weights=NULL,
  censoring_weights=NULL, censoring_truth=NULL)
concordance_survival(y_true, y_pred, sample_weights=NULL)
concordance_survival_vec(y_true, y_pred, sample_weights=NULL)
royston_survival(y_true, y_pred, sample_weights=NULL)
royston_survival_vec(y_true, y_pred, sample_weights=NULL)
}
\arguments{
  \item{y_true}{Observed values or reference partition, mask, or image.}
  \item{y_pred}{Predictions, probabilities, partition, mask, or image.}
  \item{x}{Numeric matrix with samples in rows.}
  \item{y}{Second numeric matrix. A default of NULL reuses the first matrix.}
  \item{labels}{Cluster labels or the column order for class scores.}
  \item{adjusted}{Metric-specific option described in the online reference.}
  \item{approximate}{Metric-specific option described in the online reference.}
  \item{average}{Metric-specific option described in the online reference.}
  \item{average_method}{Metric-specific option described in the online reference.}
  \item{baseline}{Metric-specific option described in the online reference.}
  \item{beta}{Metric-specific option described in the online reference.}
  \item{case_weights}{Metric-specific option described in the online reference.}
  \item{censoring_truth}{Metric-specific option described in the online reference.}
  \item{censoring_weights}{Metric-specific option described in the online reference.}
  \item{channel_axis}{Metric-specific option described in the online reference.}
  \item{coef0}{Metric-specific option described in the online reference.}
  \item{data_range}{Metric-specific option described in the online reference.}
  \item{degree}{Metric-specific option described in the online reference.}
  \item{delta}{Metric-specific option described in the online reference.}
  \item{dense_output}{Metric-specific option described in the online reference.}
  \item{dynamic_range}{Metric-specific option described in the online reference.}
  \item{epsilon}{Metric-specific option described in the online reference.}
  \item{estimate_quantile_levels}{Metric-specific option described in the online reference.}
  \item{gamma}{Metric-specific option described in the online reference.}
  \item{groups}{Metric-specific option described in the online reference.}
  \item{ignore_background}{Metric-specific option described in the online reference.}
  \item{is_binary}{Metric-specific option described in the online reference.}
  \item{is_multiclass}{Metric-specific option described in the online reference.}
  \item{is_probabilistic}{Metric-specific option described in the online reference.}
  \item{k}{Metric-specific option described in the online reference.}
  \item{label}{Metric-specific option described in the online reference.}
  \item{method}{Metric-specific option described in the online reference.}
  \item{metric}{Metric-specific option described in the online reference.}
  \item{missing_values}{Metric-specific option described in the online reference.}
  \item{multichannel}{Metric-specific option described in the online reference.}
  \item{multioutput}{Metric-specific option described in the online reference.}
  \item{n_bins}{Metric-specific option described in the online reference.}
  \item{n_classes}{Metric-specific option described in the online reference.}
  \item{n_features}{Metric-specific option described in the online reference.}
  \item{na_rm}{Metric-specific option described in the online reference.}
  \item{normalize}{Metric-specific option described in the online reference.}
  \item{p}{Metric-specific option described in the online reference.}
  \item{percentile}{Metric-specific option described in the online reference.}
  \item{periodicity}{Metric-specific option described in the online reference.}
  \item{pos_label}{Metric-specific option described in the online reference.}
  \item{quantile_estimate_nas}{Metric-specific option described in the online reference.}
  \item{quantile_levels}{Metric-specific option described in the online reference.}
  \item{relative}{Metric-specific option described in the online reference.}
  \item{return_index}{Metric-specific option described in the online reference.}
  \item{safe_log}{Metric-specific option described in the online reference.}
  \item{sample_weights}{Metric-specific option described in the online reference.}
  \item{scale}{Metric-specific option described in the online reference.}
  \item{scale_by_half}{Metric-specific option described in the online reference.}
  \item{smooth}{Metric-specific option described in the online reference.}
  \item{spacing}{Metric-specific option described in the online reference.}
  \item{squared}{Metric-specific option described in the online reference.}
  \item{tau}{Metric-specific option described in the online reference.}
  \item{threshold}{Metric-specific option described in the online reference.}
  \item{times}{Metric-specific option described in the online reference.}
  \item{training}{Metric-specific option described in the online reference.}
  \item{weights}{Metric-specific option described in the online reference.}
  \item{window_size}{Metric-specific option described in the online reference.}
  \item{zero_division}{Metric-specific option described in the online reference.}
}
\value{A numeric score, vector, or matrix, depending on the metric and its options.}
\details{See the \href{https://hibra999.github.io/RustScore/reference/}{online reference} for formulas and conventions.}
\examples{
y_true <- c(1, 2, 3)
y_pred <- c(1, 2, 4)
mean_absolute_error(y_true = y_true, y_pred = y_pred)
}
