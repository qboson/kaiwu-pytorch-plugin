"""Aggregate the final accuracies of comparable EP MNIST runs."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev


SHARED_FIELDS = (
    "split_seed", "layer_sizes", "conv", "epochs", "batch_size", "lr", "beta",
    "input_scale", "sa_iterations", "n_train", "n_val", "n_test", "device",
    "validation_only",
)
OPTIONAL_CONFIG = {
    "nudging": "one-sided", "limit_train_eval": None, "initialized_from": None,
    "stratified_split": False, "optimizer": "sgd", "output_penalty": 0.0,
    "normalize": False, "crop": False, "sa_t0": 10.0, "sa_alpha": 0.9, "sa_size_limit": 4,
}


def _accuracy(value, name, path):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{path.name}: {name} must be a finite accuracy between 0 and 1")
    return value


def summarize(paths):
    """Require at least two distinct seeds with a common run configuration."""
    values = {}
    shared = None
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        settings = {key: data[key] for key in SHARED_FIELDS}
        settings.update({key: data.get(key, default) for key, default in OPTIONAL_CONFIG.items()})
        microbatch_size = data.get("microbatch_size")
        settings["microbatch_size"] = (data["batch_size"] if microbatch_size is None
                                       else min(microbatch_size, data["batch_size"]))
        if shared is None:
            shared = settings
        else:
            differences = [key for key in settings if settings[key] != shared[key]]
            if differences:
                raise ValueError(f"{path.name}: differs in {', '.join(differences)}")

        seed = data["seed"]
        if not isinstance(seed, int) or seed < 0 or seed in values:
            raise ValueError(f"{path.name}: expected a distinct nonnegative seed")
        history = data["history"]
        if not history or history[-1]["epoch"] != data["epochs"]:
            raise ValueError(f"{path.name}: missing the final epoch")
        metrics = {"val_accuracy": _accuracy(history[-1]["val_accuracy"], "val_accuracy", path)}
        if not data["validation_only"]:
            metrics["test_accuracy"] = _accuracy(data["test_accuracy"], "test_accuracy", path)
        values[seed] = metrics

    if len(values) < 2:
        raise ValueError("At least two independent seeds are required")
    ordered = sorted(values)
    report = {}
    for metric in values[ordered[0]]:
        results = [values[seed][metric] for seed in ordered]
        report[metric] = {"mean": mean(results), "sample_stddev": stdev(results)}
    return {"seeds": ordered, "configuration": shared, "metrics": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        report = summarize(args.summaries)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
