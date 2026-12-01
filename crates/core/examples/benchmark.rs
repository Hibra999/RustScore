//! Benchmark the public Rust core functions. Run this example with `--release`.

use rustscore_core::{classification, regression, Result};
use std::hint::black_box;
use std::io::{self, Write};
use std::time::{Duration, Instant};

const ROUNDS: usize = 15;
const MIN_BATCH: Duration = Duration::from_millis(25);
const ABS_TOL: f64 = 1e-11;
const REL_TOL: f64 = 1e-10;

fn batch(calls: usize, metric: &impl Fn() -> Result<f64>) -> Result<Duration> {
    let start = Instant::now();
    for _ in 0..calls {
        black_box(metric()?);
    }
    Ok(start.elapsed())
}

fn record(
    output: &mut impl Write,
    name: &str,
    n: usize,
    dtype: &str,
    reference: f64,
    metric: impl Fn() -> Result<f64>,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let value = metric()?;
    let abs_error = (value - reference).abs();
    let within_tolerance = abs_error <= ABS_TOL + REL_TOL * reference.abs();

    // Warm up the metric and determine how many calls reach the minimum batch duration.
    let mut calls = 1;
    while batch(calls, &metric)? < MIN_BATCH {
        calls *= 2;
    }

    let mut timings = [Duration::ZERO; ROUNDS];
    loop {
        for elapsed in &mut timings {
            *elapsed = batch(calls, &metric)?;
        }
        if timings.iter().all(|&elapsed| elapsed >= MIN_BATCH) {
            break;
        }
        // A slow calibration batch can underestimate the call count.
        calls *= 2;
    }
    timings.sort_unstable();
    let ms_per_call = |elapsed: Duration| elapsed.as_secs_f64() * 1_000.0 / calls as f64;
    let median = ms_per_call(timings[ROUNDS / 2]);
    let p95 = ms_per_call(timings[(95 * ROUNDS).div_ceil(100) - 1]);
    writeln!(
        output,
        "Rust,RustScore core,{name},{n},{dtype},{ROUNDS},{calls},{median:.9},{p95:.9},{value:.17},{reference:.17},{abs_error:e},{ABS_TOL:e},{REL_TOL:e},{within_tolerance}"
    )?;
    if !within_tolerance {
        return Err(format!("{name} at n={n} differs from the reference").into());
    }
    Ok(())
}

fn regression_reference(truth: &[f64], prediction: &[f64]) -> [f64; 3] {
    let n = truth.len() as f64;
    let mean = truth.iter().sum::<f64>() / n;
    let (mut absolute, mut squared, mut total_squared) = (0.0, 0.0, 0.0);
    for (&observed, &predicted) in truth.iter().zip(prediction) {
        let residual = observed - predicted;
        let centered = observed - mean;
        absolute += residual.abs();
        squared += residual * residual;
        total_squared += centered * centered;
    }
    [
        absolute / n,
        (squared / n).sqrt(),
        1.0 - squared / total_squared,
    ]
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut output = io::stdout().lock();
    writeln!(
        output,
        "language,implementation,metric,n,dtype,rounds,calls_per_round,median_ms,p95_ms,value,reference,abs_error,abs_tol,rel_tol,within_tolerance"
    )?;

    type Regress = fn(&[f64], &[f64]) -> Result<f64>;
    let regression_metrics: [(&str, Regress); 3] = [
        ("mean_absolute_error", regression::mean_absolute_error),
        (
            "root_mean_squared_error",
            regression::root_mean_squared_error,
        ),
        ("r_squared", regression::r_squared),
    ];

    for n in [1_000, 100_000] {
        let mut truth = Vec::with_capacity(n);
        let mut prediction = Vec::with_capacity(n);
        let mut labels = Vec::with_capacity(n);
        let mut predicted_labels = Vec::with_capacity(n);
        for i in 0..n {
            let observed = ((37 * i + 11) % 1009) as f64 / 1009.0;
            let residual = (((17 * i + 5) % 29) as i32 - 14) as f64 * 0.002;
            let label = ((13 * i + 1) % 17) < 8;
            truth.push(observed);
            prediction.push(observed + residual);
            labels.push(i64::from(label));
            predicted_labels.push(i64::from(label ^ (i % 11 == 0)));
        }

        for ((name, metric), reference) in regression_metrics
            .into_iter()
            .zip(regression_reference(&truth, &prediction))
        {
            record(&mut output, name, n, "float64", reference, || {
                metric(black_box(&truth), black_box(&prediction))
            })?;
        }
        let matching_labels = labels
            .iter()
            .zip(&predicted_labels)
            .filter(|(a, b)| a == b)
            .count();
        record(
            &mut output,
            "accuracy_score",
            n,
            "int64",
            matching_labels as f64 / n as f64,
            || classification::accuracy_score(black_box(&labels), black_box(&predicted_labels)),
        )?;
    }
    Ok(())
}
