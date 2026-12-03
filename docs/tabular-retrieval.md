# Tabular scores and retrieval

RustScore 0.5.0 adds classification rates, numeric regression scores, nominal associations, retrieval scores, and task-level benchmark reports. The [reference](reference.md) lists formulas and executable examples for both bindings.

## Classification rates

Pass observed and predicted class labels in sample order. `estimator` chooses binary, micro, macro, or class-weighted macro aggregation where the metric supports it. Select `event_level` and `labels` when class order matters. The R binding can use the observed factor levels. For binary predictive values, optionally supply the event's prevalence. [Sensitivity](reference/classification.md#sens) · [Negative predictive value](reference/classification.md#npv) · [Likelihood ratios](reference/classification.md#class_likelihood_ratios)

## Regression and association

Specify a SMAPE convention when comparing libraries. The yardstick convention returns percentage points. The other variants use their respective reference scaling and handling of zero observations. Correlations accept paired vectors or matrices with one outcome per column. Nominal coefficients compare class associations and can report matrices across all columns. [SMAPE](reference/regression.md#smape) · [Kendall correlation](reference/regression.md#kendall_rank_corrcoef) · [Cramér's V](reference/nominal.md#cramers_v)

## Retrieval and task suites

For retrieval, pair each relevance label with its ranking score. Use `indexes` to assign documents to queries, and `top_k` where the metric supports a rank cutoff. Specify what to do with queries that have no relevant documents. [Retrieval precision](reference/retrieval.md#retrieval_precision) · [Retrieval nDCG](reference/retrieval.md#retrieval_normalized_dcg)

Benchmark functions return metric names and their values in two corresponding lists. Set `task` to select the evaluation rule. For MultiRC, supply question IDs to evaluate each answer within its question. [GLUE](reference/benchmark.md#glue_score) · [SuperGLUE](reference/benchmark.md#super_glue_score) · [IndicGLUE](reference/benchmark.md#indic_glue_score) · [XTREME-S](reference/benchmark.md#xtreme_s_score)

## Thresholds and reports

In RustScore 0.6.0, `confusion_matrix_at_thresholds` evaluates score cutoffs from highest to lowest and includes every score equal to a cutoff. `det_curve` orders cutoffs from lowest to highest and reports false-positive and false-negative rates. Use the same positive label and weight convention for both calculations. [Threshold confusion counts](reference/ranking.md#confusion_matrix_at_thresholds) · [DET curve](reference/ranking.md#det_curve)

DCG and nDCG take a matrix of true document relevance and a matching matrix of ranking scores. Both use one row per query. The default averages relevance across tied scores. The classification report returns row names and values, preserving class order and the values for macro and weighted averages. [nDCG](reference/ranking.md#ndcg_score) · [Classification report](reference/classification.md#classification_report)

## Classification tensors and paired comparisons

Binary functions can take labels, probabilities, or logits. Multiclass scores put the class dimension immediately after the sample dimension. Multilabel scores use the same layout with one independent label per column. Choose a global aggregation or per-sample output where supported. [Binary F1](reference/classification.md#binary_f1_score) · [Multiclass accuracy](reference/classification.md#multiclass_accuracy) · [Multilabel Jaccard](reference/classification.md#multilabel_jaccard_index)

Pass predictions in the same order for both models. Prediction agreement compares the outputs directly. McNemar also uses the reference labels. Wilcoxon ranks the differences between paired numeric results and reports a two-sided p-value. [Agreement](reference/comparison.md#prediction_agreement) · [McNemar](reference/comparison.md#mcnemar_test) · [Wilcoxon](reference/comparison.md#wilcoxon_signed_rank)

## Reliability across training runs

Reinforcement learning reliability accepts one reward series per independent run and the corresponding timestep series. The offline report compares dispersion, tail risk, and median returns. The online report also measures drawdown and time-local variability. The online implementation currently accepts `freq_thresh=0` for unfiltered trajectories. [Offline reliability](reference/reinforcement_learning.md#rl_reliability_offline) · [Online reliability](reference/reinforcement_learning.md#rl_reliability_online)
