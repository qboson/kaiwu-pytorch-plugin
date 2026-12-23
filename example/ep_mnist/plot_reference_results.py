"""Plot convolutional EP-SA MNIST reference curves from recorded summaries."""
import argparse
import csv
import json
from pathlib import Path

from matplotlib.figure import Figure


def main():
    """Write training_curves.png and training_curves.csv from reference results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parent / "reference_results" / "ep-conv-sa" / "summary.json"
    data = json.loads(source.read_text(encoding="utf-8"))

    rows = []
    # A standalone Figure can save PNGs without changing a notebook's
    # backend or registering a window in its pyplot session.
    figure = Figure(figsize=(7.6, 4.4), layout="constrained")
    axis = figure.subplots()
    markers = ("o", "s", "^")
    for run, marker in zip(data["runs"], markers):
        name = run["name"]
        history = run["history"]
        epochs = [row["epoch"] for row in history]
        test_acc = [100.0 * row["test_accuracy"] for row in history]
        for row in history:
            rows.append({
                "model": name,
                "epoch": row["epoch"],
                "train_accuracy": row["train_accuracy"],
                "test_accuracy": row["test_accuracy"],
            })
        best = 100.0 * run["best_test_accuracy"]
        axis.plot(
            epochs,
            test_acc,
            marker=marker,
            linewidth=2.0,
            markersize=5,
            label=f"{name} (best {best:.2f}%)",
        )

    axis.set(
        xlabel="Epoch",
        ylabel="MNIST test accuracy (%)",
        title="Convolutional EP on MNIST with Kaiwu SA",
        xticks=range(1, 21),
        ylim=(70.0, 92.0),
    )
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right", fontsize=9)
    figure.savefig(args.output_dir / "training_curves.png", dpi=180)

    with (args.output_dir / "training_curves.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
