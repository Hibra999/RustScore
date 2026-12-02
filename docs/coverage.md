# Coverage

This catalog tracks the five frozen references for RustScore 1.0.0.

## AllMetrics 0.1.0

[Pinned source archive](https://files.pythonhosted.org/packages/07/a3/a12cc4c31869654b03c1df2b1c6212a82d1d1cf7420ca6a6cc1ac202c338/allmetrics-0.1.0.tar.gz)

Baseline definitions include the published source, README, and paper.

| Family | Metric | Since |
| --- | --- | --- |
| Regression | `mean_absolute_error` | 0.0.0 |
| Regression | `mean_squared_error` | 0.0.0 |
| Regression | `root_mean_squared_error` | 0.0.0 |
| Regression | `mean_bias_deviation` | 0.0.0 |
| Regression | `r_squared` | 0.0.0 |
| Regression | `adjusted_r_squared` | 0.0.0 |
| Regression | `mean_absolute_percentage_error` | 0.0.0 |
| Regression | `symmetric_mean_absolute_percentage_error` | 0.0.0 |
| Regression | `huber_loss` | 0.0.0 |
| Regression | `relative_squared_error` | 0.0.0 |
| Regression | `mean_squared_log_error` | 0.0.0 |
| Regression | `root_mean_squared_log_error` | 0.0.0 |
| Regression | `log_cosh_loss` | 0.0.0 |
| Regression | `explained_variance` | 0.0.0 |
| Regression | `median_absolute_error` | 0.0.0 |
| Regression | `max_error` | 0.0.0 |
| Regression | `mean_tweedie_deviance` | 0.0.0 |
| Regression | `mean_pinball_loss` | 0.0.0 |
| Classification | `accuracy_score` | 0.0.0 |
| Classification | `precision_score` | 0.0.0 |
| Classification | `recall_score` | 0.0.0 |
| Classification | `balanced_accuracy` | 0.0.0 |
| Classification | `matthews_correlation_coefficient` | 0.0.0 |
| Classification | `cohens_kappa` | 0.0.0 |
| Classification | `f1_score` | 0.0.0 |
| Classification | `confusion_matrix` | 0.0.0 |
| Classification | `fbeta_score` | 0.0.0 |
| Classification | `jaccard_score` | 0.0.0 |
| Classification | `hamming_loss` | 0.0.0 |
| Classification | `log_loss` | 0.0.0 |
| Classification | `top_k_accuracy` | 0.0.0 |
| Clustering | `adjusted_rand_index` | 0.0.0 |
| Clustering | `normalized_mutual_info_score` | 0.0.0 |
| Clustering | `homogeneity_score` | 0.0.0 |
| Clustering | `completeness_score` | 0.0.0 |
| Clustering | `mutual_information` | 0.0.0 |
| Clustering | `v_measure_score` | 0.0.0 |
| Clustering | `rand_score` | 0.0.0 |
| Clustering | `adjusted_mutual_info_score` | 0.0.0 |
| Clustering | `fowlkes_mallows_score` | 0.0.0 |
| Clustering | `contingency_matrix` | 0.0.0 |
| Clustering | `silhouette_score` | 0.0.0 |
| Clustering | `calinski_harabasz_index` | 0.0.0 |
| Clustering | `davies_bouldin_index` | 0.0.0 |
| Segmentation | `dice_score` | 0.0.0 |
| Segmentation | `iou_score` | 0.0.0 |
| Segmentation | `sensitivity` | 0.0.0 |
| Segmentation | `specificity` | 0.0.0 |
| Segmentation | `segmentation_precision` | 0.0.0 |
| Segmentation | `hausdorff_distance` | 0.0.0 |
| Segmentation | `average_symmetric_surface_distance` | 0.0.0 |
| Image comparison | `psnr` | 0.0.0 |
| Image comparison | `ssim` | 0.0.0 |

## Upstream progress

Partial entries remain open for the 1.0.0 coverage gate.

| Source | Catalog entries | Implemented | Partial | Pending |
| --- | ---: | ---: | ---: | ---: |
| sklearn | 86 | 46 | 12 | 28 |
| yardstick | 63 | 32 | 0 | 31 |
| torchmetrics | 233 | 61 | 89 | 83 |
| evaluate | 127 | 46 | 23 | 58 |

## sklearn 1.9.1

[sklearn source archive](https://codeload.github.com/scikit-learn/scikit-learn/tar.gz/refs/tags/1.9.1)

Public classification, ranking, regression, clustering and named pairwise computations. Excludes plotting, scorer adapters and pairwise dispatch or search helpers.

| Upstream entry | Family | Target | Coverage |
| --- | --- | --- | --- |
| `accuracy_score` | classification | 0.1.0 | Pending verification |
| `additive_chi2_kernel` | pairwise | 0.1.0 | Implemented for dense arrays |
| `adjusted_mutual_info_score` | clustering | 0.0.0 | Partial · `adjusted_mutual_info_score` |
| `adjusted_rand_score` | clustering | 0.0.0 | Implemented |
| `auc` | ranking | 0.6.0 | Implemented |
| `average_precision_score` | ranking | 0.1.0 | Implemented |
| `balanced_accuracy_score` | classification | 0.1.0 | Pending verification |
| `brier_score_loss` | classification | 0.1.0 | Implemented |
| `calinski_harabasz_score` | clustering | 0.0.0 | Implemented |
| `chi2_kernel` | pairwise | 0.1.0 | Implemented for dense arrays |
| `class_likelihood_ratios` | classification | 0.5.0 | Partial · `class_likelihood_ratios` |
| `classification_report` | classification | 0.6.0 | Partial · `classification_report` |
| `cohen_kappa_score` | classification | 0.1.0 | Pending verification |
| `completeness_score` | clustering | 0.0.0 | Implemented |
| `confusion_matrix` | classification | 0.1.0 | Pending verification |
| `confusion_matrix_at_thresholds` | ranking | 0.6.0 | Partial · `confusion_matrix_at_thresholds` |
| `consensus_score` | clustering | 0.6.0 | Implemented |
| `contingency_matrix` | clustering | 0.0.0 | Partial · `contingency_matrix` |
| `cosine_distances` | pairwise | 0.1.0 | Implemented for dense arrays |
| `cosine_similarity` | pairwise | 0.1.0 | Implemented for dense arrays |
| `coverage_error` | ranking | 0.1.0 | Implemented |
| `d2_absolute_error_score` | regression | 0.5.0 | Implemented |
| `d2_brier_score` | classification | 0.6.0 | Implemented |
| `d2_log_loss_score` | classification | 0.6.0 | Implemented |
| `d2_pinball_score` | regression | 0.5.0 | Implemented |
| `d2_tweedie_score` | regression | 0.5.0 | Implemented |
| `davies_bouldin_score` | clustering | 0.1.0 | Pending verification |
| `dcg_score` | ranking | 0.6.0 | Partial · `dcg_score` |
| `det_curve` | ranking | 0.6.0 | Partial · `det_curve` |
| `entropy` | clustering | 0.5.0 | Implemented |
| `euclidean_distances` | pairwise | 0.1.0 | Implemented for dense arrays |
| `expected_mutual_information` | clustering | 0.6.0 | Implemented |
| `explained_variance_score` | regression | 0.1.0 | Pending verification |
| `f1_score` | classification | 0.1.0 | Pending verification |
| `fbeta_score` | classification | 0.1.0 | Pending verification |
| `fowlkes_mallows_score` | clustering | 0.0.0 | Implemented |
| `hamming_loss` | classification | 0.1.0 | Pending verification |
| `haversine_distances` | pairwise | 0.1.0 | Implemented for dense arrays |
| `hinge_loss` | classification | 0.6.0 | Implemented |
| `homogeneity_completeness_v_measure` | clustering | 0.5.0 | Implemented |
| `homogeneity_score` | clustering | 0.0.0 | Implemented |
| `jaccard_score` | classification | 0.1.0 | Pending verification |
| `label_ranking_average_precision_score` | ranking | 0.1.0 | Implemented |
| `label_ranking_loss` | ranking | 0.1.0 | Implemented |
| `laplacian_kernel` | pairwise | 0.1.0 | Implemented for dense arrays |
| `linear_kernel` | pairwise | 0.1.0 | Implemented for dense arrays |
| `log_loss` | classification | 0.1.0 | Pending verification |
| `manhattan_distances` | pairwise | 0.1.0 | Implemented for dense arrays |
| `matthews_corrcoef` | classification | 0.1.0 | Pending verification |
| `max_error` | regression | 0.1.0 | Pending verification |
| `mean_absolute_error` | regression | 0.1.0 | Pending verification |
| `mean_absolute_percentage_error` | regression | 0.1.0 | Pending verification |
| `mean_gamma_deviance` | regression | 0.5.0 | Implemented |
| `mean_pinball_loss` | regression | 0.1.0 | Pending verification |
| `mean_poisson_deviance` | regression | 0.5.0 | Implemented |
| `mean_squared_error` | regression | 0.1.0 | Pending verification |
| `mean_squared_log_error` | regression | 0.1.0 | Pending verification |
| `mean_tweedie_deviance` | regression | 0.1.0 | Pending verification |
| `median_absolute_error` | regression | 0.1.0 | Pending verification |
| `multilabel_confusion_matrix` | classification | 0.6.0 | Partial · `multilabel_confusion_matrix` |
| `mutual_info_score` | clustering | 0.0.0 | Partial · `mutual_information` |
| `nan_euclidean_distances` | pairwise | 0.1.0 | Implemented for dense arrays |
| `ndcg_score` | ranking | 0.6.0 | Partial · `ndcg_score` |
| `normalized_mutual_info_score` | clustering | 0.1.0 | Pending verification |
| `pair_confusion_matrix` | clustering | 0.1.0 | Implemented |
| `paired_cosine_distances` | pairwise | 0.1.0 | Implemented for dense arrays |
| `paired_euclidean_distances` | pairwise | 0.1.0 | Implemented for dense arrays |
| `paired_manhattan_distances` | pairwise | 0.1.0 | Implemented for dense arrays |
| `polynomial_kernel` | pairwise | 0.1.0 | Implemented for dense arrays |
| `precision_recall_curve` | ranking | 0.1.0 | Implemented |
| `precision_recall_fscore_support` | classification | 0.6.0 | Partial · `precision_recall_fscore_support` |
| `precision_score` | classification | 0.1.0 | Pending verification |
| `r2_score` | regression | 0.1.0 | Pending verification |
| `rand_score` | clustering | 0.0.0 | Implemented |
| `rbf_kernel` | pairwise | 0.1.0 | Implemented for dense arrays |
| `recall_score` | classification | 0.1.0 | Pending verification |
| `roc_auc_score` | ranking | 0.1.0 | Implemented |
| `roc_curve` | ranking | 0.1.0 | Implemented |
| `root_mean_squared_error` | regression | 0.1.0 | Pending verification |
| `root_mean_squared_log_error` | regression | 0.1.0 | Pending verification |
| `sigmoid_kernel` | pairwise | 0.1.0 | Implemented for dense arrays |
| `silhouette_samples` | clustering | 0.1.0 | Implemented |
| `silhouette_score` | clustering | 0.1.0 | Pending verification |
| `top_k_accuracy_score` | ranking | 0.1.0 | Pending verification |
| `v_measure_score` | clustering | 0.0.0 | Implemented |
| `zero_one_loss` | classification | 0.6.0 | Partial · `zero_one_loss` |

## yardstick 1.5.0

[yardstick source archive](https://cran.r-project.org/src/contrib/yardstick_1.5.0.tar.gz)

Exported numeric, probability, classification, fairness, interval, confusion and survival metrics. Vector and named synonym entry points are recorded as aliases.

| Upstream entry | Family | Target | Coverage |
| --- | --- | --- | --- |
| `accuracy` | classification | 0.1.0 | Pending verification |
| `average_precision` | classification | 0.1.0 | Pending verification |
| `bal_accuracy` | classification | 0.1.0 | Pending verification |
| `brier_class` | classification | 0.1.0 | Pending verification |
| `brier_survival` | survival | 0.2.0 | Implemented |
| `brier_survival_integrated` | survival | 0.2.0 | Implemented |
| `ccc` | regression | 0.5.0 | Implemented |
| `classification_cost` | classification | 0.1.0 | Pending verification |
| `concordance_survival` | survival | 0.2.0 | Implemented |
| `conf_mat` | classification | 0.1.0 | Pending verification |
| `demographic_parity` | fairness | 0.2.0 | Implemented |
| `detection_prevalence` | classification | 0.5.0 | Implemented |
| `detection_rate` | classification | 0.5.0 | Implemented |
| `equal_opportunity` | fairness | 0.2.0 | Implemented |
| `equalized_odds` | fairness | 0.2.0 | Implemented |
| `f_meas` | classification | 0.1.0 | Pending verification |
| `fall_out` | classification | 0.5.0 | Implemented |
| `gain_capture` | classification | 0.1.0 | Pending verification |
| `gain_curve` | classification | 0.1.0 | Pending verification |
| `gini_coef` | regression | 0.5.0 | Implemented |
| `huber_loss` | regression | 0.1.0 | Pending verification |
| `huber_loss_pseudo` | regression | 0.5.0 | Implemented |
| `iic` | regression | 0.5.0 | Implemented |
| `j_index` | classification | 0.5.0 | Implemented |
| `kap` | classification | 0.1.0 | Pending verification |
| `lift_curve` | classification | 0.1.0 | Pending verification |
| `mae` | regression | 0.1.0 | Pending verification |
| `mape` | regression | 0.1.0 | Pending verification |
| `markedness` | classification | 0.5.0 | Implemented |
| `mase` | regression | 0.1.0 | Pending verification |
| `mcc` | classification | 0.1.0 | Pending verification |
| `miss_rate` | classification | 0.5.0 | Implemented |
| `mn_log_loss` | classification | 0.1.0 | Pending verification |
| `mpe` | regression | 0.5.0 | Implemented |
| `msd` | regression | 0.1.0 | Pending verification |
| `mse` | regression | 0.1.0 | Pending verification |
| `npv` | classification | 0.5.0 | Implemented |
| `poisson_log_loss` | regression | 0.5.0 | Implemented |
| `ppv` | classification | 0.5.0 | Implemented |
| `pr_auc` | classification | 0.1.0 | Pending verification |
| `pr_curve` | classification | 0.1.0 | Pending verification |
| `precision` | classification | 0.1.0 | Pending verification |
| `ranked_prob_score` | classification | 0.1.0 | Pending verification |
| `recall` | classification | 0.1.0 | Pending verification |
| `rmse` | regression | 0.1.0 | Pending verification |
| `rmse_relative` | regression | 0.5.0 | Implemented |
| `roc_auc` | classification | 0.1.0 | Pending verification |
| `roc_auc_survival` | survival | 0.2.0 | Implemented |
| `roc_aunp` | classification | 0.1.0 | Pending verification |
| `roc_aunu` | classification | 0.1.0 | Pending verification |
| `roc_curve` | classification | 0.1.0 | Pending verification |
| `roc_curve_survival` | survival | 0.2.0 | Implemented |
| `roc_dist` | classification | 0.1.0 | Pending verification |
| `royston_survival` | survival | 0.2.0 | Implemented |
| `rpd` | regression | 0.5.0 | Implemented |
| `rpiq` | regression | 0.5.0 | Implemented |
| `rsq` | regression | 0.5.0 | Implemented |
| `rsq_trad` | regression | 0.1.0 | Pending verification |
| `sedi` | classification | 0.5.0 | Implemented |
| `sens` | classification | 0.5.0 | Implemented |
| `smape` | regression | 0.5.0 | Implemented |
| `spec` | classification | 0.5.0 | Implemented |
| `weighted_interval_score` | forecasting | 0.2.0 | Implemented |

## torchmetrics 1.9.0

[torchmetrics source archive](https://codeload.github.com/Lightning-AI/torchmetrics/tar.gz/refs/tags/v1.9.0)

Public family exports and documented metric entry points, including optional dependency exports. Functional and class entry points for a named metric share an inventory entry. Excludes wrappers, aggregation utilities and feature extraction helpers.

| Upstream entry | Family | Target | Coverage |
| --- | --- | --- | --- |
| `FrechetInceptionDistance` | image | 0.3.0 | Partial · `frechet_inception_distance` |
| `InceptionScore` | image | 0.3.0 | Partial · `inception_score` |
| `KernelInceptionDistance` | image | 0.3.0 | Partial · `kernel_inception_distance` |
| `MemorizationInformedFrechetInceptionDistance` | image | 0.3.0 | Partial · `memorization_informed_frechet_inception_distance` |
| `RetrievalRecallAtFixedPrecision` | retrieval | 0.5.0 | Partial · `retrieval_recall_at_fixed_precision` |
| `accuracy` | classification | 0.1.0 | Pending verification |
| `adjusted_mutual_info_score` | clustering | 0.1.0 | Pending verification |
| `adjusted_rand_score` | clustering | 0.1.0 | Pending verification |
| `arniqa` | image | 0.8.0 | Partial · `arniqa_from_features` |
| `auroc` | classification | 0.1.0 | Pending verification |
| `average_precision` | classification | 0.1.0 | Pending verification |
| `bert_score` | text | 0.4.0 | Partial · `bertscore_from_embeddings` |
| `binary_accuracy` | classification | 0.7.0 | Partial · `binary_accuracy` |
| `binary_auroc` | classification | 0.8.0 | Partial · `binary_auroc` |
| `binary_average_precision` | classification | 0.8.0 | Partial · `binary_average_precision` |
| `binary_calibration_error` | classification | 0.8.0 | Implemented |
| `binary_cohen_kappa` | classification | 0.1.0 | Pending verification |
| `binary_confusion_matrix` | classification | 0.1.0 | Pending verification |
| `binary_eer` | classification | 0.1.0 | Pending verification |
| `binary_f1_score` | classification | 0.7.0 | Partial · `binary_f1_score` |
| `binary_fairness` | classification | 0.1.0 | Pending verification |
| `binary_fbeta_score` | classification | 0.7.0 | Partial · `binary_fbeta_score` |
| `binary_groups_stat_rates` | classification | 0.1.0 | Pending verification |
| `binary_hamming_distance` | classification | 0.7.0 | Partial · `binary_hamming_distance` |
| `binary_hinge_loss` | classification | 0.6.0 | Partial · `hinge_loss` |
| `binary_jaccard_index` | classification | 0.7.0 | Implemented |
| `binary_logauc` | classification | 0.1.0 | Pending verification |
| `binary_matthews_corrcoef` | classification | 0.1.0 | Pending verification |
| `binary_negative_predictive_value` | classification | 0.1.0 | Pending verification |
| `binary_precision` | classification | 0.7.0 | Partial · `binary_precision` |
| `binary_precision_at_fixed_recall` | classification | 0.1.0 | Pending verification |
| `binary_precision_recall_curve` | classification | 0.8.0 | Partial · `binary_precision_recall_curve` |
| `binary_recall` | classification | 0.7.0 | Partial · `binary_recall` |
| `binary_recall_at_fixed_precision` | classification | 0.1.0 | Pending verification |
| `binary_roc` | classification | 0.8.0 | Partial · `binary_roc` |
| `binary_sensitivity_at_specificity` | classification | 0.1.0 | Pending verification |
| `binary_specificity` | classification | 0.7.0 | Partial · `binary_specificity` |
| `binary_specificity_at_sensitivity` | classification | 0.1.0 | Pending verification |
| `binary_stat_scores` | classification | 0.1.0 | Pending verification |
| `bleu_score` | text | 0.4.0 | Implemented |
| `calibration_error` | classification | 0.1.0 | Pending verification |
| `calinski_harabasz_score` | clustering | 0.1.0 | Pending verification |
| `char_error_rate` | text | 0.4.0 | Implemented |
| `chrf_score` | text | 0.4.0 | Implemented |
| `clip_image_quality_assessment` | multimodal | 0.4.0 | Partial · `clip_iqa_from_embeddings` |
| `clip_score` | multimodal | 0.4.0 | Partial · `clip_score_from_embeddings` |
| `cluster_accuracy` | clustering | 0.6.0 | Implemented |
| `cohen_kappa` | classification | 0.1.0 | Pending verification |
| `complete_intersection_over_union` | detection | 0.3.0 | Partial · `complete_intersection_over_union` |
| `completeness_score` | clustering | 0.1.0 | Pending verification |
| `complex_scale_invariant_signal_noise_ratio` | audio | 0.4.0 | Implemented |
| `concordance_corrcoef` | regression | 0.5.0 | Partial · `concordance_corrcoef` |
| `confusion_matrix` | classification | 0.1.0 | Pending verification |
| `continuous_ranked_probability_score` | regression | 0.6.0 | Implemented |
| `cosine_similarity` | regression | 0.7.0 | Implemented |
| `cramers_v` | nominal | 0.5.0 | Partial · `cramers_v` |
| `cramers_v_matrix` | nominal | 0.5.0 | Partial · `cramers_v_matrix` |
| `critical_success_index` | regression | 0.6.0 | Implemented |
| `davies_bouldin_score` | clustering | 0.1.0 | Pending verification |
| `deep_image_structure_and_texture_similarity` | image | 0.8.0 | Partial · `dists_from_features` |
| `deep_noise_suppression_mean_opinion_score` | audio | 0.4.0 | Pending verification |
| `demographic_parity` | classification | 0.1.0 | Pending verification |
| `dice_score` | segmentation | 0.3.0 | Pending verification |
| `distance_intersection_over_union` | detection | 0.3.0 | Partial · `distance_intersection_over_union` |
| `dunn_index` | clustering | 0.6.0 | Implemented |
| `edit_distance` | text | 0.4.0 | Implemented |
| `eer` | classification | 0.1.0 | Pending verification |
| `equal_opportunity` | classification | 0.1.0 | Pending verification |
| `error_relative_global_dimensionless_synthesis` | image | 0.3.0 | Implemented |
| `exact_match` | classification | 0.1.0 | Pending verification |
| `explained_variance` | regression | 0.7.0 | Implemented |
| `extended_edit_distance` | text | 0.4.0 | Pending verification |
| `f1_score` | classification | 0.1.0 | Pending verification |
| `fbeta_score` | classification | 0.1.0 | Pending verification |
| `fleiss_kappa` | nominal | 0.5.0 | Partial · `fleiss_kappa` |
| `fowlkes_mallows_index` | clustering | 0.1.0 | Pending verification |
| `generalized_dice_score` | segmentation | 0.3.0 | Partial · `generalized_dice_score` |
| `generalized_intersection_over_union` | detection | 0.3.0 | Partial · `generalized_intersection_over_union` |
| `hamming_distance` | classification | 0.1.0 | Pending verification |
| `hausdorff_distance` | segmentation | 0.3.0 | Pending verification |
| `hinge_loss` | classification | 0.6.0 | Partial · `hinge_loss` |
| `homogeneity_score` | clustering | 0.1.0 | Pending verification |
| `infolm` | text | 0.4.0 | Pending verification |
| `intersection_over_union` | detection | 0.3.0 | Partial · `intersection_over_union` |
| `jaccard_index` | classification | 0.1.0 | Pending verification |
| `jensen_shannon_divergence` | regression | 0.6.0 | Implemented |
| `kendall_rank_corrcoef` | regression | 0.5.0 | Partial · `kendall_rank_corrcoef` |
| `kl_divergence` | regression | 0.6.0 | Implemented |
| `learned_perceptual_image_patch_similarity` | image | 0.8.0 | Partial · `lpips_from_features` |
| `lip_vertex_error` | multimodal | 0.4.0 | Implemented |
| `log_cosh_error` | regression | 0.7.0 | Implemented |
| `logauc` | classification | 0.1.0 | Pending verification |
| `match_error_rate` | text | 0.4.0 | Implemented |
| `matthews_corrcoef` | classification | 0.1.0 | Pending verification |
| `mean_absolute_error` | regression | 0.7.0 | Implemented |
| `mean_absolute_percentage_error` | regression | 0.7.0 | Implemented |
| `mean_average_precision` | detection | 0.3.0 | Partial · `mean_average_precision` |
| `mean_iou` | segmentation | 0.3.0 | Partial · `mean_iou` |
| `mean_squared_error` | regression | 0.7.0 | Implemented |
| `mean_squared_log_error` | regression | 0.7.0 | Implemented |
| `minkowski_distance` | regression | 0.6.0 | Implemented |
| `modified_panoptic_quality` | detection | 0.3.0 | Implemented |
| `multiclass_accuracy` | classification | 0.7.0 | Partial · `multiclass_accuracy` |
| `multiclass_auroc` | classification | 0.8.0 | Partial · `multiclass_auroc` |
| `multiclass_average_precision` | classification | 0.8.0 | Partial · `multiclass_average_precision` |
| `multiclass_calibration_error` | classification | 0.8.0 | Implemented |
| `multiclass_cohen_kappa` | classification | 0.1.0 | Pending verification |
| `multiclass_confusion_matrix` | classification | 0.1.0 | Pending verification |
| `multiclass_eer` | classification | 0.1.0 | Pending verification |
| `multiclass_exact_match` | classification | 0.7.0 | Implemented |
| `multiclass_f1_score` | classification | 0.7.0 | Partial · `multiclass_f1_score` |
| `multiclass_fbeta_score` | classification | 0.7.0 | Partial · `multiclass_fbeta_score` |
| `multiclass_hamming_distance` | classification | 0.7.0 | Partial · `multiclass_hamming_distance` |
| `multiclass_hinge_loss` | classification | 0.6.0 | Partial · `hinge_loss` |
| `multiclass_jaccard_index` | classification | 0.7.0 | Implemented |
| `multiclass_logauc` | classification | 0.1.0 | Pending verification |
| `multiclass_matthews_corrcoef` | classification | 0.1.0 | Pending verification |
| `multiclass_negative_predictive_value` | classification | 0.1.0 | Pending verification |
| `multiclass_precision` | classification | 0.7.0 | Partial · `multiclass_precision` |
| `multiclass_precision_at_fixed_recall` | classification | 0.1.0 | Pending verification |
| `multiclass_precision_recall_curve` | classification | 0.8.0 | Partial · `multiclass_precision_recall_curve` |
| `multiclass_recall` | classification | 0.7.0 | Partial · `multiclass_recall` |
| `multiclass_recall_at_fixed_precision` | classification | 0.1.0 | Pending verification |
| `multiclass_roc` | classification | 0.8.0 | Partial · `multiclass_roc` |
| `multiclass_sensitivity_at_specificity` | classification | 0.1.0 | Pending verification |
| `multiclass_specificity` | classification | 0.7.0 | Partial · `multiclass_specificity` |
| `multiclass_specificity_at_sensitivity` | classification | 0.1.0 | Pending verification |
| `multiclass_stat_scores` | classification | 0.1.0 | Pending verification |
| `multilabel_accuracy` | classification | 0.7.0 | Partial · `multilabel_accuracy` |
| `multilabel_auroc` | classification | 0.8.0 | Partial · `multilabel_auroc` |
| `multilabel_average_precision` | classification | 0.8.0 | Partial · `multilabel_average_precision` |
| `multilabel_confusion_matrix` | classification | 0.6.0 | Partial · `multilabel_confusion_matrix` |
| `multilabel_coverage_error` | classification | 0.1.0 | Pending verification |
| `multilabel_eer` | classification | 0.1.0 | Pending verification |
| `multilabel_exact_match` | classification | 0.7.0 | Implemented |
| `multilabel_f1_score` | classification | 0.7.0 | Partial · `multilabel_f1_score` |
| `multilabel_fbeta_score` | classification | 0.7.0 | Partial · `multilabel_fbeta_score` |
| `multilabel_hamming_distance` | classification | 0.7.0 | Partial · `multilabel_hamming_distance` |
| `multilabel_jaccard_index` | classification | 0.7.0 | Implemented |
| `multilabel_logauc` | classification | 0.1.0 | Pending verification |
| `multilabel_matthews_corrcoef` | classification | 0.1.0 | Pending verification |
| `multilabel_negative_predictive_value` | classification | 0.1.0 | Pending verification |
| `multilabel_precision` | classification | 0.7.0 | Partial · `multilabel_precision` |
| `multilabel_precision_at_fixed_recall` | classification | 0.1.0 | Pending verification |
| `multilabel_precision_recall_curve` | classification | 0.8.0 | Partial · `multilabel_precision_recall_curve` |
| `multilabel_ranking_average_precision` | classification | 0.1.0 | Pending verification |
| `multilabel_ranking_loss` | classification | 0.1.0 | Pending verification |
| `multilabel_recall` | classification | 0.7.0 | Partial · `multilabel_recall` |
| `multilabel_recall_at_fixed_precision` | classification | 0.1.0 | Pending verification |
| `multilabel_roc` | classification | 0.8.0 | Partial · `multilabel_roc` |
| `multilabel_sensitivity_at_specificity` | classification | 0.1.0 | Pending verification |
| `multilabel_specificity` | classification | 0.7.0 | Partial · `multilabel_specificity` |
| `multilabel_specificity_at_sensitivity` | classification | 0.1.0 | Pending verification |
| `multilabel_stat_scores` | classification | 0.1.0 | Pending verification |
| `multiscale_structural_similarity_index_measure` | image | 0.3.0 | Partial · `multiscale_structural_similarity_index_measure` |
| `mutual_info_score` | clustering | 0.1.0 | Pending verification |
| `negative_predictive_value` | classification | 0.1.0 | Pending verification |
| `non_intrusive_speech_quality_assessment` | audio | 0.4.0 | Pending verification |
| `normalized_mutual_info_score` | clustering | 0.1.0 | Pending verification |
| `normalized_root_mean_squared_error` | regression | 0.6.0 | Implemented |
| `pairwise_cosine_similarity` | pairwise | 0.7.0 | Implemented for dense arrays |
| `pairwise_euclidean_distance` | pairwise | 0.7.0 | Implemented for dense arrays |
| `pairwise_linear_similarity` | pairwise | 0.7.0 | Implemented for dense arrays |
| `pairwise_manhattan_distance` | pairwise | 0.7.0 | Implemented for dense arrays |
| `pairwise_minkowski_distance` | pairwise | 0.7.0 | Implemented for dense arrays |
| `panoptic_quality` | detection | 0.3.0 | Implemented |
| `peak_signal_noise_ratio` | image | 0.3.0 | Pending verification |
| `peak_signal_noise_ratio_with_blocked_effect` | image | 0.3.0 | Implemented |
| `pearson_corrcoef` | regression | 0.5.0 | Implemented |
| `pearsons_contingency_coefficient` | nominal | 0.5.0 | Partial · `pearsons_contingency_coefficient` |
| `pearsons_contingency_coefficient_matrix` | nominal | 0.5.0 | Partial · `pearsons_contingency_coefficient_matrix` |
| `perceptual_evaluation_speech_quality` | audio | 0.4.0 | Pending verification |
| `perceptual_path_length` | image | 0.8.0 | Partial · `perceptual_path_length_from_distances` |
| `perplexity` | text | 0.4.0 | Partial · `perplexity` |
| `precision` | classification | 0.1.0 | Pending verification |
| `precision_at_fixed_recall` | classification | 0.1.0 | Pending verification |
| `precision_recall_curve` | classification | 0.1.0 | Pending verification |
| `procrustes_disparity` | shape | 0.3.0 | Partial · `procrustes_disparity` |
| `quality_with_no_reference` | image | 0.3.0 | Implemented |
| `r2_score` | regression | 0.7.0 | Implemented |
| `rand_score` | clustering | 0.1.0 | Pending verification |
| `recall` | classification | 0.1.0 | Pending verification |
| `recall_at_fixed_precision` | classification | 0.1.0 | Pending verification |
| `relative_average_spectral_error` | image | 0.3.0 | Implemented |
| `relative_squared_error` | regression | 0.6.0 | Implemented |
| `retrieval_auroc` | retrieval | 0.5.0 | Partial · `retrieval_auroc` |
| `retrieval_average_precision` | retrieval | 0.5.0 | Partial · `retrieval_average_precision` |
| `retrieval_fall_out` | retrieval | 0.5.0 | Partial · `retrieval_fall_out` |
| `retrieval_hit_rate` | retrieval | 0.5.0 | Partial · `retrieval_hit_rate` |
| `retrieval_normalized_dcg` | retrieval | 0.5.0 | Partial · `retrieval_normalized_dcg` |
| `retrieval_precision` | retrieval | 0.5.0 | Partial · `retrieval_precision` |
| `retrieval_precision_recall_curve` | retrieval | 0.5.0 | Partial · `retrieval_precision_recall_curve` |
| `retrieval_r_precision` | retrieval | 0.5.0 | Partial · `retrieval_r_precision` |
| `retrieval_recall` | retrieval | 0.5.0 | Partial · `retrieval_recall` |
| `retrieval_reciprocal_rank` | retrieval | 0.5.0 | Partial · `retrieval_reciprocal_rank` |
| `roc` | classification | 0.1.0 | Pending verification |
| `root_mean_squared_error_using_sliding_window` | image | 0.3.0 | Implemented |
| `rouge_score` | text | 0.4.0 | Partial · `rouge_score` |
| `sacre_bleu_score` | text | 0.8.0 | Partial · `sacre_bleu_score` |
| `scale_invariant_signal_distortion_ratio` | audio | 0.4.0 | Implemented |
| `scale_invariant_signal_noise_ratio` | audio | 0.4.0 | Implemented |
| `sensitivity_at_specificity` | classification | 0.1.0 | Pending verification |
| `short_time_objective_intelligibility` | audio | 0.4.0 | Partial · `short_time_objective_intelligibility` |
| `signal_distortion_ratio` | audio | 0.4.0 | Partial · `signal_distortion_ratio` |
| `signal_noise_ratio` | audio | 0.4.0 | Implemented |
| `source_aggregated_signal_distortion_ratio` | audio | 0.4.0 | Implemented |
| `spatial_correlation_coefficient` | image | 0.3.0 | Implemented |
| `spatial_distortion_index` | image | 0.3.0 | Implemented |
| `spearman_corrcoef` | regression | 0.5.0 | Partial · `spearman_corrcoef` |
| `specificity` | classification | 0.5.0 | Partial · `spec` |
| `specificity_at_sensitivity` | classification | 0.1.0 | Pending verification |
| `spectral_angle_mapper` | image | 0.3.0 | Implemented |
| `spectral_distortion_index` | image | 0.3.0 | Implemented |
| `speech_reverberation_modulation_energy_ratio` | audio | 0.4.0 | Pending verification |
| `squad` | text | 0.4.0 | Partial · `squad` |
| `stat_scores` | classification | 0.1.0 | Pending verification |
| `structural_similarity_index_measure` | image | 0.3.0 | Pending verification |
| `symmetric_mean_absolute_percentage_error` | regression | 0.5.0 | Implemented |
| `theils_u` | nominal | 0.5.0 | Partial · `theils_u` |
| `theils_u_matrix` | nominal | 0.5.0 | Partial · `theils_u_matrix` |
| `total_variation` | image | 0.3.0 | Implemented |
| `translation_edit_rate` | text | 0.4.0 | Partial · `translation_edit_rate` |
| `tschuprows_t` | nominal | 0.5.0 | Partial · `tschuprows_t` |
| `tschuprows_t_matrix` | nominal | 0.5.0 | Partial · `tschuprows_t_matrix` |
| `tweedie_deviance_score` | regression | 0.7.0 | Implemented |
| `universal_image_quality_index` | image | 0.3.0 | Implemented |
| `v_measure_score` | clustering | 0.1.0 | Pending verification |
| `video_multi_method_assessment_fusion` | video | 0.3.0 | Partial · `vmaf_mean` |
| `visual_information_fidelity` | image | 0.3.0 | Implemented |
| `weighted_mean_absolute_percentage_error` | regression | 0.6.0 | Implemented |
| `word_error_rate` | text | 0.4.0 | Implemented |
| `word_information_lost` | text | 0.4.0 | Implemented |
| `word_information_preserved` | text | 0.4.0 | Implemented |

## evaluate 0.4.6

[evaluate source archive](https://codeload.github.com/huggingface/evaluate/tar.gz/refs/tags/v0.4.6)

Metrics and comparisons bundled in the tagged repository, plus configurations explicitly named in their implementation. Excludes measurements and independently published Hub modules.

| Upstream entry | Family | Target | Coverage |
| --- | --- | --- | --- |
| `comparisons/exact_match` | comparison | 0.7.0 | Implemented |
| `comparisons/mcnemar` | comparison | 0.7.0 | Implemented |
| `comparisons/wilcoxon` | comparison | 0.7.0 | Partial · `wilcoxon_signed_rank` |
| `metrics/accuracy` | classification | 0.1.0 | Pending verification |
| `metrics/accuracy/multilabel` | classification | 0.1.0 | Pending verification |
| `metrics/bertscore` | text | 0.4.0 | Partial · `bertscore_from_embeddings` |
| `metrics/bleu` | text | 0.4.0 | Partial · `bleu_score` |
| `metrics/bleurt` | text | 0.4.0 | Pending verification |
| `metrics/bleurt/BLEURT-20` | text | 0.4.0 | Pending verification |
| `metrics/bleurt/BLEURT-20-D12` | text | 0.4.0 | Pending verification |
| `metrics/bleurt/BLEURT-20-D3` | text | 0.4.0 | Pending verification |
| `metrics/bleurt/BLEURT-20-D6` | text | 0.4.0 | Pending verification |
| `metrics/bleurt/bleurt-base-128` | text | 0.4.0 | Pending verification |
| `metrics/bleurt/bleurt-base-512` | text | 0.4.0 | Pending verification |
| `metrics/bleurt/bleurt-large-128` | text | 0.4.0 | Pending verification |
| `metrics/bleurt/bleurt-large-512` | text | 0.4.0 | Pending verification |
| `metrics/bleurt/bleurt-tiny-128` | text | 0.4.0 | Pending verification |
| `metrics/bleurt/bleurt-tiny-512` | text | 0.4.0 | Pending verification |
| `metrics/brier_score` | classification | 0.1.0 | Pending verification |
| `metrics/brier_score/multilist` | classification | 0.1.0 | Pending verification |
| `metrics/cer` | text | 0.4.0 | Partial · `char_error_rate` |
| `metrics/character` | text | 0.4.0 | Pending verification |
| `metrics/charcut_mt` | text | 0.4.0 | Pending verification |
| `metrics/chrf` | text | 0.4.0 | Partial · `chrf_score` |
| `metrics/code_eval` | code | 0.4.0 | Partial · `pass_at_k` |
| `metrics/comet` | text | 0.4.0 | Pending verification |
| `metrics/competition_math` | text | 0.4.0 | Pending verification |
| `metrics/confusion_matrix` | classification | 0.1.0 | Pending verification |
| `metrics/confusion_matrix/multilabel` | classification | 0.1.0 | Pending verification |
| `metrics/coval` | text | 0.4.0 | Pending verification |
| `metrics/cuad` | text | 0.4.0 | Pending verification |
| `metrics/exact_match` | text | 0.4.0 | Partial · `exact_match` |
| `metrics/f1` | classification | 0.1.0 | Pending verification |
| `metrics/f1/multilabel` | classification | 0.1.0 | Pending verification |
| `metrics/frugalscore` | text | 0.4.0 | Pending verification |
| `metrics/glue` | benchmark | 0.5.0 | Implemented |
| `metrics/glue/cola` | benchmark | 0.5.0 | Implemented |
| `metrics/glue/hans` | benchmark | 0.5.0 | Implemented |
| `metrics/glue/mnli` | benchmark | 0.5.0 | Implemented |
| `metrics/glue/mnli_matched` | benchmark | 0.5.0 | Implemented |
| `metrics/glue/mnli_mismatched` | benchmark | 0.5.0 | Implemented |
| `metrics/glue/mrpc` | benchmark | 0.5.0 | Implemented |
| `metrics/glue/qnli` | benchmark | 0.5.0 | Implemented |
| `metrics/glue/qqp` | benchmark | 0.5.0 | Implemented |
| `metrics/glue/rte` | benchmark | 0.5.0 | Implemented |
| `metrics/glue/sst2` | benchmark | 0.5.0 | Implemented |
| `metrics/glue/stsb` | benchmark | 0.5.0 | Implemented |
| `metrics/glue/wnli` | benchmark | 0.5.0 | Implemented |
| `metrics/google_bleu` | text | 0.8.0 | Partial · `google_bleu` |
| `metrics/indic_glue` | benchmark | 0.5.0 | Partial · `indic_glue_score` |
| `metrics/indic_glue/actsa-sc` | benchmark | 0.5.0 | Implemented |
| `metrics/indic_glue/bbca` | benchmark | 0.5.0 | Implemented |
| `metrics/indic_glue/copa` | benchmark | 0.5.0 | Implemented |
| `metrics/indic_glue/csqa` | benchmark | 0.5.0 | Implemented |
| `metrics/indic_glue/cvit-mkb-clsr` | benchmark | 0.4.0 | Pending verification |
| `metrics/indic_glue/iitp-mr` | benchmark | 0.5.0 | Implemented |
| `metrics/indic_glue/iitp-pr` | benchmark | 0.5.0 | Implemented |
| `metrics/indic_glue/inltkh` | benchmark | 0.5.0 | Implemented |
| `metrics/indic_glue/md` | benchmark | 0.5.0 | Implemented |
| `metrics/indic_glue/sna` | benchmark | 0.5.0 | Implemented |
| `metrics/indic_glue/wiki-ner` | benchmark | 0.5.0 | Implemented |
| `metrics/indic_glue/wnli` | benchmark | 0.5.0 | Implemented |
| `metrics/indic_glue/wstp` | benchmark | 0.5.0 | Implemented |
| `metrics/mae` | regression | 0.1.0 | Pending verification |
| `metrics/mae/multilist` | regression | 0.1.0 | Pending verification |
| `metrics/mahalanobis` | pairwise | 0.1.0 | Pending verification |
| `metrics/mape` | regression | 0.1.0 | Pending verification |
| `metrics/mape/multilist` | regression | 0.1.0 | Pending verification |
| `metrics/mase` | forecasting | 0.2.0 | Implemented |
| `metrics/mase/multilist` | forecasting | 0.2.0 | Implemented |
| `metrics/matthews_correlation` | classification | 0.1.0 | Pending verification |
| `metrics/matthews_correlation/multilabel` | classification | 0.1.0 | Pending verification |
| `metrics/mauve` | text | 0.4.0 | Pending verification |
| `metrics/mean_iou` | segmentation | 0.3.0 | Partial · `mean_iou` |
| `metrics/meteor` | text | 0.4.0 | Pending verification |
| `metrics/mse` | regression | 0.1.0 | Pending verification |
| `metrics/mse/multilist` | regression | 0.1.0 | Pending verification |
| `metrics/nist_mt` | text | 0.8.0 | Implemented |
| `metrics/pearsonr` | regression | 0.5.0 | Partial · `pearson_corrcoef` |
| `metrics/perplexity` | text | 0.4.0 | Partial · `perplexity` |
| `metrics/poseval` | text | 0.4.0 | Pending verification |
| `metrics/precision` | classification | 0.1.0 | Pending verification |
| `metrics/precision/multilabel` | classification | 0.1.0 | Pending verification |
| `metrics/r_squared` | regression | 0.1.0 | Pending verification |
| `metrics/recall` | classification | 0.1.0 | Pending verification |
| `metrics/recall/multilabel` | classification | 0.1.0 | Pending verification |
| `metrics/rl_reliability` | reinforcement_learning | 0.8.0 | Partial · `rl_reliability_online` |
| `metrics/rl_reliability/offline` | reinforcement_learning | 0.8.0 | Implemented |
| `metrics/rl_reliability/online` | reinforcement_learning | 0.8.0 | Partial · `rl_reliability_online` |
| `metrics/roc_auc` | classification | 0.1.0 | Pending verification |
| `metrics/roc_auc/multiclass` | classification | 0.1.0 | Pending verification |
| `metrics/roc_auc/multilabel` | classification | 0.1.0 | Pending verification |
| `metrics/rouge` | text | 0.4.0 | Partial · `rouge_score` |
| `metrics/sacrebleu` | text | 0.4.0 | Pending verification |
| `metrics/sari` | text | 0.8.0 | Implemented |
| `metrics/seqeval` | text | 0.4.0 | Pending verification |
| `metrics/smape` | regression | 0.5.0 | Implemented |
| `metrics/smape/multilist` | regression | 0.5.0 | Implemented |
| `metrics/spearmanr` | regression | 0.5.0 | Partial · `spearman_corrcoef` |
| `metrics/squad` | text | 0.4.0 | Partial · `squad` |
| `metrics/squad_v2` | text | 0.4.0 | Partial · `squad_v2` |
| `metrics/super_glue` | benchmark | 0.5.0 | Partial · `super_glue_score` |
| `metrics/super_glue/axb` | benchmark | 0.5.0 | Implemented |
| `metrics/super_glue/axg` | benchmark | 0.5.0 | Implemented |
| `metrics/super_glue/boolq` | benchmark | 0.5.0 | Implemented |
| `metrics/super_glue/cb` | benchmark | 0.5.0 | Implemented |
| `metrics/super_glue/copa` | benchmark | 0.5.0 | Implemented |
| `metrics/super_glue/multirc` | benchmark | 0.5.0 | Implemented |
| `metrics/super_glue/record` | benchmark | 0.5.0 | Partial · `super_glue_score` |
| `metrics/super_glue/rte` | benchmark | 0.5.0 | Implemented |
| `metrics/super_glue/wic` | benchmark | 0.5.0 | Implemented |
| `metrics/super_glue/wsc` | benchmark | 0.5.0 | Implemented |
| `metrics/super_glue/wsc.fixed` | benchmark | 0.5.0 | Implemented |
| `metrics/ter` | text | 0.4.0 | Partial · `translation_edit_rate` |
| `metrics/trec_eval` | information_retrieval | 0.1.0 | Pending verification |
| `metrics/wer` | text | 0.4.0 | Partial · `word_error_rate` |
| `metrics/wiki_split` | text | 0.4.0 | Pending verification |
| `metrics/xnli` | classification | 0.1.0 | Pending verification |
| `metrics/xnli/sts-b` | classification | 0.1.0 | Pending verification |
| `metrics/xtreme_s` | benchmark | 0.5.0 | Partial · `xtreme_s_score` |
| `metrics/xtreme_s/babel` | benchmark | 0.4.0 | Pending verification |
| `metrics/xtreme_s/covost2` | benchmark | 0.4.0 | Pending verification |
| `metrics/xtreme_s/fleurs-asr` | benchmark | 0.4.0 | Pending verification |
| `metrics/xtreme_s/fleurs-lang_id` | benchmark | 0.5.0 | Implemented |
| `metrics/xtreme_s/minds14` | benchmark | 0.5.0 | Implemented |
| `metrics/xtreme_s/mls` | benchmark | 0.4.0 | Pending verification |
| `metrics/xtreme_s/voxpopuli` | benchmark | 0.4.0 | Pending verification |
