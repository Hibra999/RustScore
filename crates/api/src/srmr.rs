use crate::{Options, Value};
use rustscore_core::srmr::{self, SrmrOptions};
use rustscore_core::{MetricError, Result};

fn reshape(batch: &[usize], scores: &mut impl Iterator<Item = f64>) -> Value {
    match batch.split_first() {
        Some((&length, rest)) => Value::Array((0..length).map(|_| reshape(rest, scores)).collect()),
        None => scores
            .next()
            .expect("score count matches batch shape")
            .into(),
    }
}

pub fn evaluate(wave: &Value, fs: &Value, options: &Options<'_>) -> Result<Value> {
    let fast = options.boolean("fast", false)?;
    let fs = match fs {
        Value::Array(values) if values.len() == 1 => values[0].usize()?,
        fs => fs.usize()?,
    };
    let max_cf = match options.get("max_cf") {
        Value::Null => None,
        value => Some(value.number()?),
    };
    let options = SrmrOptions {
        fs,
        n_cochlear_filters: options.usize("n_cochlear_filters", 23)?,
        low_freq: options.number("low_freq", 125.0)?,
        min_cf: options.number("min_cf", 4.0)?,
        max_cf,
        norm: options.boolean("norm", false)?,
    };
    let (shape, wave) = wave.numeric_array()?;
    let Some((&n, batch)) = shape.split_last() else {
        return Err(MetricError::new(
            "SRMR requires audio with a final time axis",
        ));
    };
    let measure = if fast {
        srmr::speech_reverberation_modulation_energy_ratio_fast
    } else {
        srmr::speech_reverberation_modulation_energy_ratio
    };
    let scores = wave
        .chunks_exact(n)
        .map(|wave| measure(wave, &options))
        .collect::<Result<Vec<_>>>()?;
    if batch.is_empty() {
        Ok(scores.into())
    } else {
        Ok(reshape(batch, &mut scores.into_iter()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_scalar_sample_rate_from_r_and_python() {
        let signal: Value = (0..48)
            .map(|i| (((37 * i + 11) % 1009) as f64 - 504.0) / 504.0 / 4.0)
            .collect::<Vec<_>>()
            .into();
        let arguments = [
            ("n_cochlear_filters".to_owned(), 4_i64.into()),
            ("low_freq".to_owned(), 15.0.into()),
            ("min_cf".to_owned(), 2.0.into()),
            ("max_cf".to_owned(), 16.0.into()),
        ];
        for rate in [125_i64.into(), vec![125_i64].into()] {
            let values = evaluate(&signal, &rate, &Options(&arguments))
                .unwrap()
                .numbers()
                .unwrap();
            assert!((values[0] - 0.5891053566465577).abs() < 1e-8);
        }
    }

    #[test]
    fn fast_selects_the_frequency_domain_bank() {
        let signal: Value = (0..120)
            .map(|i| (((37 * i + 11) % 1009) as f64 - 504.0) / 504.0 / 4.0)
            .collect::<Vec<_>>()
            .into();
        let arguments = [
            ("n_cochlear_filters".to_owned(), 4_i64.into()),
            ("low_freq".to_owned(), 50.0.into()),
            ("min_cf".to_owned(), 2.0.into()),
            ("max_cf".to_owned(), 16.0.into()),
            ("fast".to_owned(), Value::Bool(true)),
        ];
        let result = evaluate(&signal, &400_i64.into(), &Options(&arguments))
            .unwrap()
            .numbers()
            .unwrap();
        assert!((result[0] - 0.4504292090822746).abs() < 1e-8);
    }
}
