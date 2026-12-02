as_metric_array <- function(x) {
  if (is.null(x)) {
    return(NULL)
  }
  if (is.factor(x)) {
    x <- as.character(x)
  }
  if (is.list(x)) {
    return(lapply(x, function(item) {
      if (is.list(item) || length(item) != 1L || !is.null(dim(item))) {
        as_metric_array(item)
      } else {
        item
      }
    }))
  }
  dimensions <- dim(x)
  if (is.null(dimensions)) {
    return(as.list(x))
  }
  reshape_metric_array(
    as.vector(aperm(x, rev(seq_along(dimensions)))),
    dimensions
  )
}

reshape_metric_array <- function(values, dimensions) {
  if (length(dimensions) == 1L) {
    return(as.list(values))
  }
  tail <- dimensions[-1L]
  step <- prod(tail)
  lapply(seq_len(dimensions[[1L]]), function(i) {
    reshape_metric_array(values[seq_len(step) + (i - 1L) * step], tail)
  })
}

as_metric_option <- function(x, name) {
  if (is.null(x)) {
    return(NULL)
  }
  vector_options <- c(
    "sample_weights", "case_weights", "labels", "spacing", "groups", "training",
    "quantile_levels", "estimate_quantile_levels", "times", "iou_thresholds",
    "rec_thresholds", "max_detection_thresholds", "things", "stuffs", "betas", "reference_weights",
    "prediction_weights", "mouth_map", "no_answer_probabilities", "rouge_keys",
    "indexes", "question_ids", "sample_weight", "target_names", "references", "eval_points",
    "sources", "layer_weights", "alpha_weights", "beta_weights", "coefficients"
  )
  if (name %in% vector_options || !is.null(dim(x)) ||
      (name == "multioutput" && is.numeric(x)) || length(x) != 1L) {
    return(as_metric_array(x))
  }
  if (is.factor(x)) as.character(x) else x
}

metric_result <- function(value) {
  if (!is.list(value)) {
    return(value)
  }
  if (length(value) && all(vapply(value, is.list, logical(1L)))) {
    return(do.call(rbind, lapply(value, unlist, use.names = FALSE)))
  }
  unlist(value, use.names = FALSE)
}

score_metric <- function(family, metric, y_true, y_pred, options = list(), series = FALSE,
                         nested = FALSE, factor_levels = FALSE) {
  if (factor_levels && is.null(options$labels) && is.factor(y_true)) {
    options$labels <- levels(y_true)
  }
  prepared <- Map(as_metric_option, options, names(options))
  names(prepared) <- names(options)
  value <- .Call(
    wrap__native_evaluate, family, metric, as_metric_array(y_true),
    as_metric_array(y_pred), prepared
  )
  if (inherits(value, "extendr_error")) {
    stop(value$value, call. = FALSE)
  }
  if (series) {
    return(lapply(value, function(items) as.numeric(unlist(items, use.names = FALSE))))
  }
  if (nested && is.list(value)) {
    return(value)
  }
  metric_result(value)
}
