use crate::{Options, Value};
use rustscore_core::{dnsmos, MetricError, Result};

fn reshape(shape: &[usize], scores: &mut impl Iterator<Item = [f64; 4]>) -> Value {
    if let Some((&length, remaining)) = shape.split_first() {
        Value::Array((0..length).map(|_| reshape(remaining, scores)).collect())
    } else {
        scores
            .next()
            .expect("score count matches batch shape")
            .to_vec()
            .into()
    }
}

pub fn evaluate(p808: &Value, p835: &Value, options: &Options<'_>) -> Result<Value> {
    let (p808_shape, p808) = p808.numeric_array()?;
    let (p835_shape, p835) = p835.numeric_array()?;
    if p835_shape.split_last() != Some((&3, p808_shape.as_slice())) {
        return Err(MetricError::new(
            "P.835 must have the shape of P.808 followed by three scores",
        ));
    }
    let (windows, batch) = p808_shape
        .split_last()
        .map_or((1, &[][..]), |(&size, batch)| (size, batch));
    let personalized = options.boolean("personalized", false)?;
    let value = p808
        .chunks_exact(windows)
        .zip(p835.chunks_exact(windows * 3))
        .map(|(p808, p835)| dnsmos::p835_postprocess(p808, p835, personalized))
        .collect::<Result<Vec<_>>>()?;
    Ok(reshape(batch, &mut value.into_iter()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_utterance_axes() {
        let p808 = vec![vec![2.0, 3.0], vec![4.0, 4.5]].into();
        let p835 = vec![
            vec![vec![2.2, 1.1, 2.6], vec![3.8, 4.2, 3.1]],
            vec![vec![4.6, 2.3, 4.4], vec![4.0, 4.1, 4.2]],
        ]
        .into();
        let result = evaluate(&p808, &p835, &Options(&[]))
            .unwrap()
            .matrix()
            .unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].len(), 4);
        assert_eq!(result[0][0], 2.5);
        assert_eq!(result[1][0], 4.25);
    }
}
