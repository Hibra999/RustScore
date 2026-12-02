# Roadmap

The consolidated `0.0.0` baseline combines the work through `0.15.0` with new text, shape, correlation, and classification definitions. Python and R use package version `0.0.0`. The GitHub tag `v0.0.0-baseline.1` identifies the consolidated build. [Release history](changelog.md)

Release checks install and exercise the two language packages against the same Rust catalog. Changes to a metric update its named inputs, formula, and example in the reference. [Metric reference](reference.md)

Version `1.0.0` targets a stable API and verified coverage of the five frozen references. The coverage table shows the open entries. [Coverage](coverage.md)

## Coverage rules

The catalog treats aliases as one definition and tracks variants that change a result. Changes in preprocessing, class aggregation, or edge-case behavior are documented with the definition. A framework helper enters the catalog when it computes an evaluation result.

Model-dependent scores can accept precomputed features when their Rust calculation reproduces the reference. Each supported definition documents its model, weights, layer, preprocessing, and numerical tolerance. A blocked definition stays open for the 1.0.0 coverage gate.

The initial implementation uses the metric definitions in the AllMetrics paper, package, and documentation. Optional diagnostic heuristics for outliers and distribution checks belong to later work. RustScore corrects reference inconsistencies where tests establish the intended definition. Classification macro metrics aggregate per-class results. Partition mutual information uses natural logarithms.
