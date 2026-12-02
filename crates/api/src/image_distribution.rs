use crate::{Options, Value};
use rustscore_core::image_distribution::{self, KidOptions};
use rustscore_core::{MetricError, Result};

pub fn evaluate(
    name: &str,
    y_true: &Value,
    y_pred: &Value,
    options: &Options<'_>,
) -> Result<Value> {
    let first = y_true.matrix()?;
    if name == "inception_score" {
        let seed = match options.get("seed") {
            Value::Null => None,
            value => Some(seed_value(value)?),
        };
        return image_distribution::inception_score(
            &first,
            options.boolean("from_logits", true)?,
            options.usize("splits", 1)?,
            seed,
        )
        .map(|result| result.to_vec().into());
    }

    let second = y_pred.matrix()?;
    match name {
        "frechet_inception_distance" | "fid" => {
            image_distribution::frechet_inception_distance(&first, &second).map(Value::from)
        }
        "memorization_informed_frechet_inception_distance" | "mifid" => {
            image_distribution::memorization_informed_frechet_inception_distance(
                &first,
                &second,
                options.number("cosine_distance_eps", 0.1)?,
            )
            .map(Value::from)
        }
        "kernel_inception_distance" | "kid" => {
            let gamma = match options.get("gamma") {
                Value::Null => None,
                value => Some(value.number()?),
            };
            let subset_size = match options.get("subset_size") {
                Value::Null => None,
                value => Some(value.usize()?),
            };
            let degree = i32::try_from(options.usize("degree", 3)?)
                .map_err(|_| MetricError::new("degree exceeds the supported integer range"))?;
            let options = KidOptions {
                degree,
                gamma,
                coef: options.number("coef", 1.0)?,
                subset_size,
                subsets: options.usize("subsets", 1)?,
                seed: match options.get("seed") {
                    Value::Null => 0,
                    value => seed_value(value)?,
                },
            };
            image_distribution::kernel_inception_distance(&first, &second, options)
                .map(|result| result.to_vec().into())
        }
        _ => Err(MetricError::new(format!(
            "unknown image-distribution metric: {name}"
        ))),
    }
}

fn seed_value(value: &Value) -> Result<u64> {
    u64::try_from(value.integer()?)
        .map_err(|_| MetricError::new("seed must be a nonnegative integer"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_unary_scores_and_binary_feature_sets() {
        let logits = vec![vec![0.0, 0.0], vec![1.0, 1.0]].into();
        assert_eq!(
            evaluate("inception_score", &logits, &Value::Null, &Options(&[])).unwrap(),
            vec![1.0, 0.0].into()
        );
        let reference = vec![vec![0.0], vec![1.0]].into();
        let generated = vec![vec![1.0], vec![2.0]].into();
        assert_eq!(
            evaluate(
                "kernel_inception_distance",
                &reference,
                &generated,
                &Options(&[])
            )
            .unwrap(),
            vec![9.5, 0.0].into()
        );

        let real = vec![vec![1.0, 0.0], vec![2.0, 0.0]].into();
        let generated = vec![vec![0.0, 1.0], vec![0.0, 2.0]].into();
        let fid = evaluate("fid", &real, &generated, &Options(&[]))
            .unwrap()
            .number()
            .unwrap();
        let mifid = evaluate("mifid", &real, &generated, &Options(&[]))
            .unwrap()
            .number()
            .unwrap();
        assert!((fid - 5.5).abs() < 1e-13);
        assert!((mifid - 5.5 / (1.0 + 1e-14)).abs() < 1e-13);
    }
}
