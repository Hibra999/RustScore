# Changelog

## Unreleased

- Made PyPI the default Python installation source and added a production install check after publishing.

## 0.0.0 (consolidated baseline)

- Consolidated 484 metric definitions from the development releases into the active baseline.
- Added classification task dispatchers and binary or multiclass hinge loss.
- Added TorchMetrics clustering and correlation variants and Procrustes scale and rotation.
- Added Evaluate WER, CER, chrF, and exact label agreement.
- Moved the documentation to Zensical and split the metric reference by Python module. Existing reference links and package-root imports remain supported.
- Grouped the English documentation by task, added Python and R example tabs, and simplified calls to use required inputs positionally.

## 0.15.0

- Added COCO precision and recall reports for boxes and instance masks, including crowd annotations and object sizes.
- Added Hausdorff distance by sample and class, including rectangular masks and volumes.
- Added scikit-learn accuracy, zero-one loss, and top-k accuracy, plus Evaluate confusion matrix and ROC AUC variants.

## 0.14.0

- Added classification scores and confusion tables with yardstick case weights and factor levels.
- Added scikit-learn variants of Silhouette and Davies–Bouldin.
- Added Evaluate Pearson and Spearman correlations with p-values and volumetric SSIM and MS-SSIM.

## 0.13.0

- Added dense pairwise distances, kernels, and nearest-row indexes, plus scikit-learn normalized mutual information.
- Added eight weighted yardstick regression scores with missing-value handling.
- Added Competition MATH, WikiSplit, and SQuAD evaluation, plus FFT-based SRMR.

## 0.12.0

- Added labeled box-overlap reports for IoU, GIoU, DIoU, and CIoU across images.
- Added scikit-learn classification and regression variants and Evaluate regression scores.
- Added extended STOI, time-domain SRMR, and DNSMOS calibration from model outputs.

## 0.11.0

- Added batch Dice, generalized Dice, and mean IoU with class-index and one-hot masks.
- Added task-based probability metrics, binary fairness reports, and scikit-learn regression variants.
- Extended IndicGLUE and XTREME-S with image–text retrieval precision, ASR error rates, and CoVoST2 BLEU.

## 0.10.0

- Added TorchMetrics classification counts, kappa, confusion matrices, and negative predictive value.
- Added yardstick ROC and precision-recall curves and areas, AUNP, AUNU, and gain capture.
- Added Seqeval and token-level METEOR, and a Rust evaluator for libvmaf RBF models on extracted frame features.
- Parallelized release artifact builds and kept the checks as a requirement for publishing.

## 0.9.0

- Added binary, multiclass, and multilabel operating points, equal error rates, and log AUC.
- Added yardstick classification costs, probability losses, gain and lift curves, and ROC distance.
- Added Evaluate-compatible classification and regression entry points and extended image PSNR and SSIM options.

## 0.8.0

- Added binary, multiclass, and multilabel ROC and precision-recall curves, AUROC, average precision, and classification calibration scores.
- Added Google BLEU, SARI, SacreBLEU, and NIST translation scoring.
- Added perceptual image scoring from extracted feature maps and reinforcement learning reliability reports.

## 0.7.0

- Added TorchMetrics-style binary, multiclass, and multilabel classification scores with thresholds, top-k, and samplewise options where applicable.
- Added dense TorchMetrics variants of pairwise computations and regression metrics.
- Added prediction agreement, McNemar, and Wilcoxon paired comparisons.

## 0.6.0

- Added classification reports, precision/recall/F-score support, cost-based classification losses, and multilabel confusion matrices.
- Added trapezoidal AUC, DCG and nDCG, threshold confusion counts, and detection error tradeoff curves.
- Added clustering alignment and biclustering scores, distribution divergences, and additional regression scores.

## 0.5.0

- Added classification rates, likelihood ratios, nominal association, and additional clustering scores.
- Added regression deviance, correlation, dispersion, agreement, and directional forecasting metrics.
- Added query-based retrieval scores and task-level reports for GLUE, SuperGLUE, IndicGLUE, and XTREME-S.
- Preserved earlier clustering defaults and documented the options for scikit-learn compatibility.

## 0.4.0

- Added edit distance, word and character error rates, information scores, exact match, BLEU, chrF, ROUGE, translation edit rate, and SQuAD evaluation.
- Added SNR, scale-invariant and source-aggregated signal scores, filter-based SDR, and classical STOI.
- Added perplexity, pass@k, distinct-n, and feature-based BERTScore and CLIP metrics.
- Added documentation for text, audio, generation, and the conditions for reporting complete upstream coverage.

## 0.3.0

- Added multiclass mean IoU and generalized Dice for index masks.
- Added box overlap scores, bounding-box mAP, panoptic quality, and modified panoptic quality for object detection.
- Added spectral, spatial, and perceptual image comparisons, plus Procrustes disparity for paired point clouds.
- Added FID, KID, and MiFID for precomputed features and Inception Score for classifier outputs.
- Added PSNR and SSIM for aligned clips and mean pooling of VMAF frame scores.
- Added a vision guide and latency and numerical error measurements for box IoU and video PSNR.

## 0.2.0

- Added mean absolute scaled forecasting error and weighted interval score for quantile forecasts.
- Added group disparities for demographic parity, equal opportunity, and equalized odds.
- Added time-dependent Brier and ROC metrics, weighted survival concordance, and Royston–Sauerbrei explained variation.
- Expanded the reference to 91 definitions with named input arrays, LaTeX formulas, and expected outputs.

## 0.1.0

- Added dense pairwise distances, similarities, and kernels.
- Added Brier loss, ROC AUC, average precision, ROC and precision-recall curves, and expected calibration error.
- Added multilabel ranking scores, per-sample silhouette scores, and ordered-pair clustering counts.

## 0.0.0 (original release)

- Implemented regression, classification, clustering, 2D/3D segmentation, and paired-image metrics in Rust.
- Added Python and R functions, a shared validation layer, and matching numerical examples.
- Recorded the AllMetrics baseline and four pinned upstream inventories for future releases.
- Added reproducible native builds, GitHub Pages, and a tag-based package publication workflow.
