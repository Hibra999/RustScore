# Tabular scores and retrieval

RustScore 0.5.0 adds classification rates, numeric regression scores, nominal associations, retrieval scores, and task-level benchmark reports. The [reference](reference.md) lists formulas and executable examples for both bindings.

## Classification rates

Pass observed and predicted class labels in sample order. `estimator` chooses binary, micro, macro, or class-weighted macro aggregation where the metric supports it. Select `event_level` and `labels` when class order matters. The R binding can use the observed factor levels. For binary predictive values, optionally supply the event's prevalence. [Sensitivity](reference.md#sens) · [Negative predictive value](reference.md#npv) · [Likelihood ratios](reference.md#class_likelihood_ratios)

## Regression and association

Specify a SMAPE convention when comparing libraries. The yardstick convention returns percentage points. The other variants use their respective reference scaling and handling of zero observations. Correlations accept paired vectors or matrices with one outcome per column. Nominal coefficients compare class associations and can report matrices across all columns. [SMAPE](reference.md#smape) · [Kendall correlation](reference.md#kendall_rank_corrcoef) · [Cramér's V](reference.md#cramers_v)

## Retrieval and task suites

For retrieval, pair each relevance label with its ranking score. Use `indexes` to assign documents to queries, and `top_k` where the metric supports a rank cutoff. Specify what to do with queries that have no relevant documents. [Retrieval precision](reference.md#retrieval_precision) · [Retrieval nDCG](reference.md#retrieval_normalized_dcg)

Benchmark functions return metric names and their values in two corresponding lists. Set `task` to select the evaluation rule. For MultiRC, supply question IDs to evaluate each answer within its question. [GLUE](reference.md#glue_score) · [SuperGLUE](reference.md#super_glue_score) · [IndicGLUE](reference.md#indic_glue_score) · [XTREME-S](reference.md#xtreme_s_score)
