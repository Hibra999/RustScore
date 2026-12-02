use crate::{Options, Value};
use rustscore_core::text_overlap::{self, AnswerScore, RougeAccumulate, RougeKey};
use rustscore_core::{MetricError, Result};

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let references = match y_true {
        Value::Text(text) => vec![vec![text.as_str()]],
        _ => y_true
            .array()?
            .iter()
            .map(documents)
            .collect::<Result<_>>()?,
    };
    match name {
        "rouge_score" => rouge(&references, &documents(y_pred)?, options),
        "squad" => {
            let predictions = match y_pred {
                Value::Text(text) => vec![Some(text.as_str())],
                Value::Null => vec![None],
                _ => y_pred
                    .array()?
                    .iter()
                    .map(|value| match value {
                        Value::Null => Ok(None),
                        _ => value.text().map(Some),
                    })
                    .collect::<Result<_>>()?,
            };
            let AnswerScore { exact, f1 } = text_overlap::squad(&references, &predictions)?;
            Ok(named_scores(
                vec!["exact_match".into(), "f1".into()],
                vec![exact, f1],
            ))
        }
        "squad_v2" => squad_v2(&references, &documents(y_pred)?, options),
        _ => Err(MetricError::new(format!(
            "unknown text-overlap metric: {name}"
        ))),
    }
}

fn documents(value: &Value) -> Result<Vec<&str>> {
    match value {
        Value::Text(text) => Ok(vec![text.as_str()]),
        _ => value.array()?.iter().map(Value::text).collect(),
    }
}

fn named_scores(names: Vec<String>, values: Vec<f64>) -> Value {
    Value::Array(vec![
        Value::Array(names.into_iter().map(Value::Text).collect()),
        values.into(),
    ])
}

fn rouge(references: &[Vec<&str>], predictions: &[&str], options: &Options<'_>) -> Result<Value> {
    let keys = match options.get("rouge_keys") {
        Value::Null => vec!["rouge1", "rouge2", "rougeL", "rougeLsum"],
        value => documents(value)?,
    };
    let modes = keys
        .iter()
        .map(|&key| match key {
            "rougeL" => Ok(RougeKey::Lcs),
            "rougeLsum" => Ok(RougeKey::SummaryLcs),
            _ => key
                .strip_prefix("rouge")
                .filter(|order| order.len() == 1)
                .and_then(|order| order.parse::<usize>().ok())
                .filter(|order| (1..=9).contains(order))
                .map(RougeKey::Ngram)
                .ok_or_else(|| MetricError::new(format!("unknown ROUGE key: {key}"))),
        })
        .collect::<Result<Vec<_>>>()?;
    if options.boolean("use_stemmer", false)? {
        return Err(MetricError::new(
            "ROUGE supports the default unstemmed tokenizer",
        ));
    }
    let accumulate = match options.text("accumulate", "best")? {
        "best" => RougeAccumulate::Best,
        "avg" => RougeAccumulate::Mean,
        _ => return Err(MetricError::new("accumulate must be best or avg")),
    };
    let scores = text_overlap::rouge_score(references, predictions, &modes, accumulate)?;
    let mut names = Vec::with_capacity(3 * keys.len());
    let mut values = Vec::with_capacity(names.capacity());
    for (key, score) in keys.into_iter().zip(scores) {
        names.extend(["precision", "recall", "fmeasure"].map(|stat| format!("{key}_{stat}")));
        values.extend([score.precision, score.recall, score.fmeasure]);
    }
    Ok(named_scores(names, values))
}

fn squad_v2(
    references: &[Vec<&str>],
    predictions: &[&str],
    options: &Options<'_>,
) -> Result<Value> {
    let probabilities = match options.get("no_answer_probabilities") {
        v @ Value::Array(_) => v.numbers()?,
        v => vec![v.number()?],
    };
    let threshold = options.number("no_answer_threshold", 1.0)?;
    let scores = text_overlap::squad_v2(references, predictions, &probabilities, threshold)?;
    let mut names = vec!["exact".into(), "f1".into(), "total".into()];
    let mut values = vec![scores.overall.exact, scores.overall.f1, scores.total as f64];
    for (prefix, group) in [
        ("HasAns", scores.answerable),
        ("NoAns", scores.unanswerable),
    ] {
        if let Some((score, count)) = group {
            names.extend(["exact", "f1", "total"].map(|key| format!("{prefix}_{key}")));
            values.extend([score.exact, score.f1, count as f64]);
        }
    }
    names.extend(
        [
            "best_exact",
            "best_exact_thresh",
            "best_f1",
            "best_f1_thresh",
        ]
        .map(str::to_owned),
    );
    values.extend([
        scores.best.exact,
        scores.best_exact_threshold,
        scores.best.f1,
        scores.best_f1_threshold,
    ]);
    Ok(named_scores(names, values))
}
