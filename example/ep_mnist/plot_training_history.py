"""Plot training and validation accuracy from one train_mnist.py summary."""

import argparse
import csv
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


def read_history(path):
    """Read completed epochs, including those from a run still in progress."""
    summary = json.loads(path.read_text(encoding="utf-8"))
    history = summary.get("history") if isinstance(summary, dict) else None
    if not isinstance(history, list) or not history:
        raise ValueError("expected a non-empty history from train_mnist.py")

    rows = []
    previous = 0
    for index, record in enumerate(history):
        epoch = record.get("epoch") if isinstance(record, dict) else None
        if type(epoch) is not int or epoch <= previous:
            raise ValueError(f"history[{index}] needs a positive, increasing epoch")
        previous = epoch
        row = {"epoch": epoch}
        for key in ("train_accuracy", "val_accuracy"):
            value = record.get(key)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"epoch {epoch} needs {key} in [0, 1]")
            row[key] = value
        rows.append(row)
    return rows


def plot_history(rows):
    """Build the figure without opening a window or changing the active backend."""
    figure = Figure(figsize=(7.6, 4.4), layout="constrained")
    axis = figure.subplots()
    epochs = [row["epoch"] for row in rows]
    axis.plot(epochs, [row["train_accuracy"] for row in rows], "o-", label="Training")
    axis.plot(epochs, [row["val_accuracy"] for row in rows], "s--", label="Validation")
    axis.set(xlabel="Epoch", ylabel="Accuracy", title="MNIST training and validation")
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    if len(epochs) <= 20:
        axis.set_xticks(epochs)
    else:
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(alpha=0.25)
    axis.legend()
    return figure


def main():
    """Export only the per-epoch metrics, leaving the final test result out."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="summary.json or summary_conv.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        rows = read_history(args.summary)
    except (OSError, ValueError) as exc:
        parser.error(f"{args.summary}: {exc}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_history(rows).savefig(args.output_dir / "training_history.png", dpi=180)
    csv_path = args.output_dir / "training_history.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
