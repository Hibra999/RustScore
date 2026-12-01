# Compare RustScore fairness scores with independently evaluated yardstick fixtures.
oracle_only <- identical(commandArgs(trailingOnly = TRUE), "--oracle-only")
stopifnot(utils::packageVersion("yardstick") == "1.5.0")
if (!oracle_only) {
  stopifnot(utils::packageVersion("rustscore") == "0.2.0")
}

yardstick_data <- function(truth, estimate, groups, pos_label, weights) {
  tibble::tibble(
    truth = factor(as.integer(truth == pos_label), levels = c(0, 1)),
    estimate = factor(as.integer(estimate == pos_label), levels = c(0, 1)),
    group = groups,
    weight = hardhat::importance_weights(weights)
  )
}

yardstick_score <- function(metric, data, weighted) {
  evaluate <- getExportedValue("yardstick", metric)(group)
  if (weighted) {
    evaluate(data, truth = truth, estimate = estimate, event_level = "second",
             case_weights = weight)$.estimate
  } else {
    evaluate(data, truth = truth, estimate = estimate, event_level = "second")$.estimate
  }
}

assert_close <- function(actual, expected, context) {
  comparison <- all.equal(actual, expected, tolerance = 1e-12)
  if (!isTRUE(comparison)) {
    stop(paste(context, comparison), call. = FALSE)
  }
}

check_fairness <- function(truth, estimate, groups, pos_label, weights, unweighted, weighted) {
  data <- yardstick_data(truth, estimate, groups, pos_label, weights)
  metric_names <- c("demographic_parity", "equal_opportunity", "equalized_odds")
  for (use_weights in c(FALSE, TRUE)) {
    expected <- if (use_weights) weighted else unweighted
    label <- if (use_weights) "weighted" else "unweighted"
    for (i in seq_along(metric_names)) {
      metric <- metric_names[[i]]
      reference <- yardstick_score(metric, data, use_weights)
      assert_close(reference, expected[[i]], paste("yardstick", metric, label))
      if (!oracle_only) {
        evaluate <- getExportedValue("rustscore", metric)
        actual <- evaluate(truth, estimate, groups = groups, pos_label = pos_label,
                           sample_weights = if (use_weights) weights else NULL)
        assert_close(actual, reference, paste("RustScore versus yardstick", metric, label))
      }
    }
  }
}

check_fairness(
  truth = c(1L, 1L, 0L, 0L, 1L, 1L, 0L, 0L),
  estimate = c(1L, 0L, 1L, 1L, 1L, 1L, 0L, 0L),
  groups = rep(c("A", "B"), each = 4),
  pos_label = 1L,
  weights = c(1, 3, 1, 1, 1, 1, 2, 2),
  unweighted = c(0.25, 0.5, 1),
  weighted = c(1 / 6, 0.75, 1)
)

# The oracle receives one-vs-rest factors, while RustScore receives the original classes.
check_fairness(
  truth = rep(c("yes", "yes", "review", "no"), 3),
  estimate = c("yes", "review", "yes", "yes", "yes", "yes", "no", "review",
               "review", "review", "no", "yes"),
  groups = rep(c("A", "B", "C"), each = 4),
  pos_label = "yes",
  weights = c(1, 3, 1, 1, 1, 1, 2, 2, 2, 1, 1, 3),
  unweighted = c(0.5, 1, 1),
  weighted = c(1 / 6, 1, 1)
)

truth <- c(1L, 0L, 0L)
estimate <- c(1L, 0L, 1L)
groups <- c("A", "A", "B")
weights <- c(1, 1, 0)
data <- yardstick_data(truth, estimate, groups, 1L, weights)
assert_close(yardstick_score("demographic_parity", data, FALSE), 0.5, "yardstick defined parity")
for (metric in c("equal_opportunity", "equalized_odds", "demographic_parity")) {
  weighted <- identical(metric, "demographic_parity")
  stopifnot(is.na(suppressWarnings(yardstick_score(metric, data, weighted))))
  if (!oracle_only) {
    evaluate <- getExportedValue("rustscore", metric)
    failure <- tryCatch(
      evaluate(truth, estimate, groups = groups, pos_label = 1L,
               sample_weights = if (weighted) weights else NULL),
      error = identity
    )
    stopifnot(inherits(failure, "error"), grepl("undefined for a protected group", conditionMessage(failure)))
  }
}

message(if (oracle_only) "Yardstick fairness fixtures passed." else "RustScore and yardstick fairness checks passed.")

check_survival <- function(metric, truth, predictions, options, reference, expected,
                           absolute_tolerance = 1e-12) {
  assert_close(reference, expected, paste("yardstick", metric))
  if (!oracle_only) {
    evaluate <- getExportedValue("rustscore", metric)
    actual <- unlist(do.call(evaluate, c(list(truth, predictions), options)), use.names = FALSE)
    if (length(actual) != length(reference) || any(abs(actual - reference) > absolute_tolerance)) {
      stop(paste("RustScore versus yardstick", metric, "differs"), call. = FALSE)
    }
  }
}

survival_predictions <- function(times, predictions, censoring_weights) {
  lapply(seq_len(nrow(predictions)), function(i) {
    tibble::tibble(.eval_time = times, .pred_survival = predictions[i, ],
                   .weight_censored = censoring_weights[i, ])
  })
}

outcomes <- cbind(c(1, 2, 3, 4), c(1, 0, 1, 1))
observed <- survival::Surv(outcomes[, 1], outcomes[, 2])
times <- c(2, 3)
probabilities <- rbind(c(0.2, 0.1), c(0.5, 0.4), c(0.8, 0.3), c(0.9, 0.7))
ipcw <- rbind(c(1, 1), c(0, 0), c(1, 1.5), c(1, 1.5))
estimates <- survival_predictions(times, probabilities, ipcw)

# Supply the hand-calculated Graf weights to yardstick and let RustScore estimate them.
check_survival("brier_survival", outcomes, probabilities, list(times = times),
               yardstick::brier_survival_vec(observed, estimates)$.estimate, c(0.0225, 0.07))
check_survival("brier_survival_integrated", outcomes, probabilities, list(times = times),
               yardstick::brier_survival_integrated_vec(observed, estimates), 0.015416666666666667)

weighted_probabilities <- matrix(c(0.9, 0.05, 0.5, 0.5), ncol = 1)
weighted_ipcw <- matrix(c(1, 0, 2, 1), ncol = 1)
case_weights <- 1:4
weighted_estimates <- survival_predictions(3, weighted_probabilities, weighted_ipcw)
# The pinned one-horizon calculation accepts already flattened data, so it can
# provide an independent AUC reference without yardstick's optional tidyr dependency.
weighted_curve <- getFromNamespace("roc_curve_survival_impl_one", "yardstick")(
  outcomes[, 1], outcomes[, 2], do.call(rbind, weighted_estimates), case_weights
)
reference_auc <- getFromNamespace("roc_trap_auc", "yardstick")(
  weighted_curve$specificity, weighted_curve$sensitivity
)
check_survival("roc_auc_survival", outcomes, weighted_probabilities,
               list(times = 3, sample_weights = case_weights, censoring_weights = weighted_ipcw),
               reference_auc, 3 / 7)

outcomes <- cbind(c(1, 1, 2, 3), c(1, 0, 1, 0))
observed <- survival::Surv(outcomes[, 1], outcomes[, 2])
predictions <- c(2, 4, 2, 1)
reference <- yardstick::concordance_survival_vec(
  observed, predictions, case_weights = hardhat::frequency_weights(case_weights)
)
check_survival("concordance_survival", outcomes, predictions, list(sample_weights = case_weights),
               reference, 1 / 6)

outcomes <- cbind(c(1, 2, 2, 3, 4, 5, 6, 7), c(1, 1, 1, 0, 1, 0, 1, 0))
observed <- survival::Surv(outcomes[, 1], outcomes[, 2])
predictions <- c(0.4, 0.6, 0.52, 0.6, 0.9, 0.1, 0.3, 0.8)
frequencies <- c(2, 1, 3, 1, 2, 1, 1, 0)
reference <- yardstick::royston_survival_vec(
  observed, predictions, case_weights = hardhat::frequency_weights(frequencies)
)
# The Cox fit uses an independent normal-quantile approximation in Rust.
check_survival("royston_survival", outcomes, predictions, list(sample_weights = frequencies),
               reference, 0.01833277402708218, absolute_tolerance = 1e-9)

message(if (oracle_only) "Yardstick survival fixtures passed." else "RustScore and yardstick survival checks passed.")
