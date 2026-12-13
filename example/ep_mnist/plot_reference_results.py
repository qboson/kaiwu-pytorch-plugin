"""Plot CPU EP/BP reference errors without training or parameter searches."""
import argparse
import csv
import json
from pathlib import Path

from matplotlib.figure import Figure


def main():
    """Write the two published assets from the adjacent reference summaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parent / "reference_results"
    rows = []
    # A standalone Figure can save PNGs without changing a notebook's
    # backend or registering a window in its pyplot session.
    figure = Figure(figsize=(7.2, 4.2), layout="constrained")
    axis = figure.subplots()
    for name, label in (("ep-full-cpu", "CPU EP"), ("bp-full-cpu", "CPU BP")):
        summary = json.loads((source / name / "summary.json").read_text(encoding="utf-8"))
        history = summary["history"]
        series = [
            {"model": label, "epoch": epoch["epoch"],
             "train_error": 1 - epoch["train_accuracy"],
             "val_error": 1 - epoch["val_accuracy"]}
            for epoch in history
        ]
        rows.extend(series)
        for split, style in (("train", "-"), ("val", "--")):
            axis.plot([row["epoch"] for row in series],
                      [100 * row[split + "_error"] for row in series],
                      linestyle=style, marker="o", label=f"{label} {split}")
    axis.set(xlabel="Epoch", ylabel="Classification error (%)",
             title="MNIST: CPU EP and BP (seed 0)", xticks=[1, 2, 3])
    axis.grid(alpha=0.25)
    axis.legend()
    figure.savefig(args.output_dir / "training_curves.png", dpi=180)
    with (args.output_dir / "training_curves.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
