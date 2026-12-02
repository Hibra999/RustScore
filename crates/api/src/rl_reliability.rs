use crate::{Options, Value};
use rustscore_core::rl_reliability::{self, Baseline, Curve, OnlineOptions, OnlineOutput};
use rustscore_core::{MetricError, Result};

fn vector(value: &Value) -> Result<Vec<f64>> {
    match value {
        Value::Array(_) => value.numbers(),
        _ => Ok(vec![value.number()?]),
    }
}

pub fn evaluate(
    name: &str,
    timesteps: &Value,
    rewards: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let timesteps = timesteps
        .array()?
        .iter()
        .map(vector)
        .collect::<Result<Vec<_>>>()?;
    let rewards = rewards
        .array()?
        .iter()
        .map(vector)
        .collect::<Result<Vec<_>>>()?;
    if timesteps.len() != rewards.len() {
        return Err(MetricError::new(
            "timesteps and rewards must contain the same number of runs",
        ));
    }
    let curves = timesteps
        .iter()
        .zip(&rewards)
        .map(|(timesteps, rewards)| Curve { timesteps, rewards })
        .collect::<Vec<_>>();
    let (online, default) = match name {
        "rl_reliability_offline" => (false, Baseline::MedianPerformance),
        "rl_reliability_online" => (true, Baseline::CurveRange),
        _ => {
            return Err(MetricError::new(format!(
                "unknown reinforcement-learning metric: {name}"
            )))
        }
    };
    let baseline =
        match options.get("baseline") {
            Value::Null => default,
            Value::Text(value) => match value.as_str() {
                "default" => default,
                "none" => Baseline::None,
                "median_perf" if !online => Baseline::MedianPerformance,
                "curve_range" if online => Baseline::CurveRange,
                _ => return Err(MetricError::new(
                    "baseline must be default, none, a number, or the corresponding suite baseline",
                )),
            },
            value => Baseline::Scalar(value.number()?),
        };
    let alpha = options.number("alpha", 0.05)?;
    if !online {
        return Ok(rl_reliability::offline(&curves, baseline, alpha)?.into());
    }
    if options.number("freq_thresh", 0.0)? != 0.0 {
        return Err(MetricError::new("this online suite requires freq_thresh=0"));
    }
    let points = match options.get("eval_points") {
        Value::Null => (0..20)
            .map(|index| 50_000.0 + index as f64 * 100_000.0)
            .collect(),
        value => vector(value)?,
    };
    let scores = rl_reliability::online(
        &curves,
        OnlineOptions {
            baseline,
            alpha,
            eval_points: &points,
            window_size: options.number("window_size", 100_000.0)?,
            window_size_trimmed: options.number("window_size_trimmed", 99_000.0)?,
        },
    )?;
    Ok(scores
        .into_iter()
        .map(|score| match score {
            OnlineOutput::Scores(values) => Value::from(values),
            OnlineOutput::RunsByPoint(values) => Value::from(values),
        })
        .collect::<Vec<_>>()
        .into())
}
