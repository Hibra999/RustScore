from . import _native


def _array_or_scalar(value):
    if isinstance(value, (list, tuple)):
        return [_array_or_scalar(item) for item in value]
    convert = getattr(value, "tolist", None)
    return convert() if callable(convert) else value


def score(family, metric_id, y_true, y_pred, **options):
    if metric_id == "class_likelihood_ratios" and isinstance(options.get("replace_undefined_by"), dict):
        replacement = options["replace_undefined_by"]
        if replacement.keys() != {"LR+", "LR-"}:
            raise ValueError("replace_undefined_by must provide LR+ and LR-")
        options["replace_undefined_by"] = [replacement["LR+"], replacement["LR-"]]
    return _native.evaluate(
        family,
        metric_id,
        _array_or_scalar(y_true),
        _array_or_scalar(y_pred),
        {key: _array_or_scalar(value) for key, value in options.items()},
    )
