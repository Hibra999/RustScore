# Time the public RustScore wrappers and equivalent base R expressions.

args <- commandArgs(trailingOnly = TRUE)
if (!length(args) %in% c(0L, 1L, 3L)) {
  stop("Usage: Rscript benchmarks/bench_r.R [output.csv [rounds.csv rounds]]", call. = FALSE)
}
output_path <- if (length(args)) args[[1L]] else ".work/bench-r.csv"
write_rounds <- length(args) == 3L
rounds <- if (write_rounds) suppressWarnings(as.integer(args[[3L]])) else 15L
if (is.na(rounds) || rounds < 5L) {
  stop("At least five rounds are required", call. = FALSE)
}
warmup <- 3L
abs_tol <- 1e-11
rel_tol <- 1e-10

message(sprintf(
  "%s (%s), RustScore R package %s",
  R.version.string, R.version$platform, utils::packageVersion("rustscore")
))
message(sprintf("RustScore installation: %s", find.package("rustscore")))
message("Timer: Sys.time. Public API timings include input and result conversion.")

methods <- list(
  mean_absolute_error = list(
    RustScore = rustscore::mean_absolute_error,
    `base R` = function(truth, prediction) mean(abs(truth - prediction))
  ),
  root_mean_squared_error = list(
    RustScore = rustscore::root_mean_squared_error,
    `base R` = function(truth, prediction) sqrt(mean((truth - prediction)^2))
  ),
  r_squared = list(
    RustScore = rustscore::r_squared,
    `base R` = function(truth, prediction) {
      1 - sum((truth - prediction)^2) / sum((truth - mean(truth))^2)
    }
  ),
  accuracy_score = list(
    RustScore = rustscore::accuracy_score,
    `base R` = function(truth, prediction) mean(truth == prediction)
  )
)

inputs_for_size <- function(n) {
  i <- seq_len(n) - 1L
  truth <- ((37L * i + 11L) %% 1009L) / 1009
  prediction <- truth + (((17L * i + 5L) %% 29L) - 14L) * 0.002
  labels <- as.integer(((13L * i + 1L) %% 17L) < 8L)
  predicted_labels <- as.integer(xor(labels == 1L, i %% 11L == 0L))
  list(float64 = list(truth, prediction), int32 = list(labels, predicted_labels))
}

elapsed_seconds <- function(run, calls) {
  start <- Sys.time()
  for (call_index in seq_len(calls)) {
    run()
  }
  elapsed <- as.numeric(difftime(Sys.time(), start, units = "secs"))
  if (!is.finite(elapsed) || elapsed < 0) {
    stop("The system clock moved backwards during measurement", call. = FALSE)
  }
  elapsed
}

calibrate_calls <- function(run) {
  minimum_seconds <- 0.025
  calls <- 1L
  repeat {
    elapsed <- elapsed_seconds(run, calls)
    if (elapsed >= minimum_seconds) {
      return(calls)
    }
    calls <- max(calls + 1L, ceiling(calls * 1.25 * minimum_seconds / max(elapsed, 0.001)))
  }
}

results <- list()
round_data <- list()
for (n in c(1000L, 100000L)) {
  datasets <- inputs_for_size(n)
  for (metric in names(methods)) {
    dtype <- if (metric == "accuracy_score") "int32" else "float64"
    truth <- datasets[[dtype]][[1L]]
    prediction <- datasets[[dtype]][[2L]]
    implementations <- methods[[metric]]
    reference <- implementations[["base R"]](truth, prediction)
    invoke <- lapply(implementations, function(score) {
      force(score)
      function() score(truth, prediction)
    })
    values <- vapply(invoke, function(run) {
      for (j in seq_len(warmup)) run()
      run()
    }, numeric(1L))
    calls_by_implementation <- vapply(invoke, calibrate_calls, numeric(1L))
    timings <- lapply(invoke, function(run) numeric(rounds))
    for (round_index in seq_len(rounds)) {
      order <- names(invoke)
      if (round_index %% 2L == 0L) order <- rev(order)
      for (implementation in order) {
        calls <- calls_by_implementation[[implementation]]
        timings[[implementation]][[round_index]] <-
          1000 * elapsed_seconds(invoke[[implementation]], calls) / calls
      }
    }
    for (implementation in names(implementations)) {
      per_call_ms <- timings[[implementation]]
      calls <- calls_by_implementation[[implementation]]
      value <- values[[implementation]]
      if (write_rounds) {
        round_data[[length(round_data) + 1L]] <- data.frame(
          language = "R", implementation = implementation, metric = metric, n = n,
          dtype = dtype, round = seq_len(rounds), ms_per_call = per_call_ms
        )
      }
      abs_error <- abs(value - reference)
      results[[length(results) + 1L]] <- data.frame(
        language = "R",
        implementation = implementation,
        metric = metric,
        n = n,
        dtype = dtype,
        rounds = rounds,
        calls_per_round = calls,
        median_ms = stats::median(per_call_ms),
        p95_ms = sort(per_call_ms)[ceiling(0.95 * rounds)],
        value = value,
        reference = reference,
        abs_error = abs_error,
        abs_tol = abs_tol,
        rel_tol = rel_tol,
        within_tolerance = is.finite(abs_error) && abs_error <= abs_tol + rel_tol * abs(reference)
      )
    }
  }
}

dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)
utils::write.csv(do.call(rbind, results), output_path, row.names = FALSE)
message(sprintf("Wrote %d measurements to %s", length(results), output_path))
if (write_rounds) {
  rounds_path <- args[[2L]]
  dir.create(dirname(rounds_path), recursive = TRUE, showWarnings = FALSE)
  utils::write.csv(do.call(rbind, round_data), rounds_path, row.names = FALSE)
}
