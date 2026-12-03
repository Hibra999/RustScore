# RustScore

<img src="assets/rustscore.png" width="144" alt="RustScore logo, a terracotta crab framing a histogram">

RustScore is an open-source library for evaluating machine-learning models. The consolidated `0.0.0` baseline contains 484 Rust metric definitions for tabular predictions, forecasting, fairness, survival analysis, vision, video, text, audio, and generation.

## Start here

- [Python quickstart](python.md): install RustScore and score predictions by module.
- [R quickstart](r.md): install the R package and evaluate predictions.
- [Metric reference](reference.md): browse all modules, signatures, and formulas.

## Why RustScore exists

Evaluation libraries can use different formulas or defaults for metrics with the same name. For example, changing the class average changes the meaning of an F1 score. RustScore grew out of the idea behind AllMetrics to bring model evaluation into one catalog and make the assumptions visible. Its bindings use the same Rust implementation, and the reference shows the inputs, options, and expected result for each metric. [AllMetrics paper](https://arxiv.org/abs/2505.15931)

## Download RustScore

The consolidated baseline includes source archives and packages for Linux, Windows, and macOS. [Download RustScore 0.0.0](https://github.com/Hibra999/RustScore/releases/tag/v0.0.0-baseline.1)

To work directly with the Rust source, clone the repository and run the core tests.

    git clone https://github.com/Hibra999/RustScore.git
    cd RustScore
    cargo test --locked -p rustscore-core

## Explore the project

- [Vision and video](vision.md) explains how to prepare masks, boxes, images, and aligned clips.
- [Text and audio](language-audio.md) covers transcripts, signals, logits, and precomputed embeddings.
- [Tabular and retrieval](tabular-retrieval.md) covers class rates, association, query ranking, and task scores.
- [Coverage](coverage.md) shows which definitions ship and which are pending.
- [Benchmarks](benchmarks.md) compares measured latency and numerical error.
- [Changelog](changelog.md) records what changed in each release.
