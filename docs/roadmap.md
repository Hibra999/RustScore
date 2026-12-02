# Releases

| Version | Coverage |
| --- | --- |
| 0.0.0 | AllMetrics baseline across regression, classification, clustering, segmentation, and image comparison. |
| 0.1.0 | Regression, classification, calibration, and ranking expansion. |
| 0.2.0 | Forecasting, survival, and fairness. |
| 0.3.0 | Vision, object detection, and video. |
| 0.4.0 | Text, audio, and generation. |
| 0.5.0 | Tabular metrics, nominal association, retrieval, and benchmark task scores. |
| 0.6.0 | Classification reports, ranking curves, clustering scores, and regression distributions. |
| 0.7.0 | TorchMetrics classification, regression, and pairwise variants, plus paired model comparisons. |
| 0.8.0 | Probability curves and calibration, translation, perceptual image metrics, and reinforcement learning reliability. |
| 0.9.0 | Operating points, classification costs, Evaluate variants, and expanded image PSNR and SSIM. |
| 0.10.0 | Classification counts, yardstick curves, sequence tagging, and VMAF inference from features. |
| 1.0.0 | Verified coverage of the five frozen references and a stable Python and R API. |

## Coverage rules

The catalog treats aliases as one definition and tracks variants that change a result. Changes in preprocessing, class aggregation, or edge-case behavior are documented with the definition. A framework helper enters the catalog when it computes an evaluation result.

Model-dependent scores can accept precomputed features when their Rust calculation reproduces the reference. Each supported definition documents its model, weights, layer, preprocessing, and numerical tolerance. A blocked definition stays open for the 1.0.0 coverage gate.

The initial implementation uses the metric definitions in the AllMetrics paper, package, and documentation. Optional diagnostic heuristics for outliers and distribution checks belong to later work. RustScore corrects reference inconsistencies where tests establish the intended definition. Classification macro metrics aggregate per-class results. Partition mutual information uses natural logarithms.
