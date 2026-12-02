"""Rebuild catalog/upstream.json from the four pinned archives, named by source ID."""

import argparse
import ast
import hashlib
import json
import re
import tarfile
from pathlib import Path


CATALOG = Path(__file__).resolve().parents[1] / "catalog"


def read(archive, path):
    root = archive.getmembers()[0].name.split("/", 1)[0]
    with archive.extractfile(f"{root}/{path}") as source:
        return source.read().decode("utf-8")


def public_names(tree):
    names = set()
    for statement in ast.walk(tree):
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, ast.AugAssign):
            targets = [statement.target]
        else:
            continue
        if any(isinstance(target, ast.Name) and target.id == "__all__" for target in targets):
            names.update(ast.literal_eval(statement.value))
    return names


def entry(name, family, *, aliases=(), variant_of=None):
    result = {"id": name, "family": family}
    if aliases:
        result["aliases"] = sorted(aliases)
    if variant_of:
        result["variant_of"] = variant_of
    return result


def sklearn(archive):
    init = ast.parse(read(archive, "sklearn/metrics/__init__.py"))
    exports = public_names(init)
    families = {
        "_classification": "classification",
        "_ranking": "ranking",
        "_regression": "regression",
        "cluster": "clustering",
    }
    metrics = {}
    for statement in init.body:
        if isinstance(statement, ast.ImportFrom):
            family = families.get(statement.module.rsplit(".", 1)[-1])
            if family:
                for symbol in statement.names:
                    if symbol.name in exports and symbol.name != "metric_at_thresholds":
                        metrics[symbol.name] = entry(symbol.name, family)

    cluster = ast.parse(read(archive, "sklearn/metrics/cluster/__init__.py"))
    for name in public_names(cluster):
        metrics[name] = entry(name, "clustering")

    pairwise = ast.parse(read(archive, "sklearn/metrics/pairwise.py"))
    aliases = {}
    for statement in pairwise.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name)
            and target.id in {"PAIRWISE_DISTANCE_FUNCTIONS", "PAIRWISE_KERNEL_FUNCTIONS"}
            for target in statement.targets
        ):
            for key, value in zip(statement.value.keys, statement.value.values):
                if isinstance(value, ast.Name):
                    aliases.setdefault(value.id, set()).add(ast.literal_eval(key))

    for statement in pairwise.body:
        if isinstance(statement, ast.FunctionDef):
            name = statement.name
            if name != "paired_distances" and not name.startswith("_") and name.endswith(
                ("_distances", "_kernel", "_similarity")
            ) and name != "pairwise_distances":
                metrics[name] = entry(name, "pairwise", aliases=aliases.get(name, ()))
    return list(metrics.values())


def yardstick(archive):
    namespaces = set(re.findall(r"^export\((\w+)\)$", read(archive, "NAMESPACE"), re.MULTILINE))
    file_families = {
        "class": "classification",
        "fair": "fairness",
        "num": "regression",
        "orderedprob": "classification",
        "prob": "classification",
        "probcurve": "classification",
        "quant": "forecasting",
        "surv": "survival",
    }
    metrics = {"conf_mat": "classification"}
    for path in archive.getnames():
        match = re.fullmatch(r"[^/]+/R/(\w+)-([\w]+)\.R", path)
        if match and match[1] in file_families:
            name = "royston_survival" if match[2] == "royston" else match[2]
            if name in namespaces:
                metrics[name] = file_families[match[1]]

    return [
        entry(name, family, aliases=[alias for alias in (
            f"{name}_vec",
            *{"sens": ("sensitivity", "sensitivity_vec"), "spec": ("specificity", "specificity_vec")}.get(name, ()),
        ) if alias in namespaces])
        for name, family in metrics.items()
    ]


def torchmetrics(archive):
    metric_families = (
        "audio", "classification", "clustering", "detection", "image", "multimodal",
        "nominal", "pairwise", "regression", "retrieval", "segmentation", "shape", "text", "video",
    )
    excluded = {
        "GeneratorType", "image_gradients", "permutation_invariant_training", "pit_permutate",
        "PermutationInvariantTraining",
    }
    functional_for_class = {
        "BinaryGroupStatRates": "binary_groups_stat_rates",
        "RetrievalMAP": "retrieval_average_precision",
        "RetrievalMRR": "retrieval_reciprocal_rank",
        "WordInfoLost": "word_information_lost",
        "WordInfoPreserved": "word_information_preserved",
    }

    documented = {}
    for path in archive.getnames():
        match = re.fullmatch(r"[^/]+/docs/source/(\w+)/[^/]+\.rst", path)
        if match and match[1] in metric_families:
            with archive.extractfile(path) as docs:
                references = re.findall(
                    r"^\.\. auto(class|function):: torchmetrics\.([\w.]+)",
                    docs.read().decode("utf-8"),
                    re.MULTILINE,
                )
            for kind, name in references:
                documented.setdefault((match[1], kind), set()).add(name.rsplit(".", 1)[-1])

    for family in metric_families:
        funcs = public_names(ast.parse(read(archive, f"src/torchmetrics/functional/{family}/__init__.py")))
        classes = set() if family == "pairwise" else (
            public_names(ast.parse(read(archive, f"src/torchmetrics/{family}/__init__.py")))
        )
        funcs = (funcs | documented.get((family, "function"), set())) - excluded
        classes = (classes | documented.get((family, "class"), set())) - excluded
        function_by_class_key = {name.replace("_", ""): name for name in funcs}
        aliases = {}
        for name in classes:
            canonical = functional_for_class.get(name, function_by_class_key.get(name.lower()))
            if canonical:
                aliases.setdefault(canonical, []).append(name)
            else:
                yield entry(name, family)
        for name in funcs:
            prefix, _, rest = name.partition("_")
            parent = rest if prefix in {"binary", "multiclass", "multilabel"} and rest in funcs else None
            if name.endswith("_matrix") and name.removesuffix("_matrix") in funcs:
                parent = name.removesuffix("_matrix")
            if name in {"demographic_parity", "equal_opportunity"}:
                parent = "binary_fairness"
            yield entry(name, family, aliases=aliases.get(name, ()), variant_of=parent)


def evaluate(archive):
    families = {
        "classification": "accuracy brier_score confusion_matrix f1 matthews_correlation precision recall roc_auc xnli",
        "regression": "mae mape mse pearsonr r_squared smape spearmanr",
        "benchmark": "glue indic_glue super_glue xtreme_s",
        "forecasting": "mase",
        "segmentation": "mean_iou",
        "information_retrieval": "trec_eval",
        "pairwise": "mahalanobis",
        "code": "code_eval",
        "reinforcement_learning": "rl_reliability",
    }
    by_name = {name: family for family, names in families.items() for name in names.split()}
    for path in archive.getnames():
        match = re.fullmatch(r"[^/]+/(metrics|comparisons)/(\w+)/\2\.py", path)
        if not match:
            continue
        kind, name = match.groups()
        metric_id = f"{kind}/{name}"
        family = "comparison" if kind == "comparisons" else by_name.get(name, "text")
        yield entry(metric_id, family)
        script = ast.parse(read(archive, f"{kind}/{name}/{name}.py"))
        configurations = set()
        for statement in ast.walk(script):
            if isinstance(statement, ast.Compare) and isinstance(statement.left, ast.Attribute) and (
                statement.left.attr == "config_name"
            ):
                operand = statement.comparators[0]
                if isinstance(operand, (ast.List, ast.Tuple)):
                    configurations.update(ast.literal_eval(operand))
                elif isinstance(operand, ast.Constant) and isinstance(operand.value, str):
                    configurations.add(operand.value)
            if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "_CONFIG_NAMES" for target in statement.targets
            ):
                configurations.update(ast.literal_eval(statement.value))
            if name == "bleurt" and isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "CHECKPOINT_URLS" for target in statement.targets
            ):
                configurations.update(ast.literal_eval(statement.value))
        for configuration in configurations - {"default"}:
            yield entry(f"{metric_id}/{configuration}", family, variant_of=metric_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_directory", type=Path)
    args = parser.parse_args()
    pins = json.loads((CATALOG / "sources.json").read_text(encoding="utf-8"))
    records = {}
    for snapshot in (sklearn, yardstick, torchmetrics, evaluate):
        source = snapshot.__name__
        path = args.archive_directory / source
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != pins[source]["sha256"]:
            raise SystemExit(f"{source}: expected {pins[source]['sha256']}, got {digest}")
        with tarfile.open(path) as archive:
            rows = sorted(snapshot(archive), key=lambda item: item["id"])
        names = {row["id"] for row in rows}
        if len(names) != len(rows) or any(row.get("variant_of", row["id"]) not in names for row in rows):
            raise SystemExit(f"{source}: duplicate metric ID or unresolved variant parent")
        records[source] = rows

    sections = [
        f'  "{source}": [\n' + ",\n".join(f"    {json.dumps(row)}" for row in rows) + "\n  ]"
        for source, rows in records.items()
    ]
    with (CATALOG / "upstream.json").open("w", encoding="utf-8", newline="\n") as catalog:
        catalog.write("{\n" + ",\n".join(sections) + "\n}\n")
    print(", ".join(f"{source}: {len(rows)}" for source, rows in records.items()))


if __name__ == "__main__":
    main()
