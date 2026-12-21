"""Check the EP walkthroughs without loading torch, MNIST or the Kaiwu SDK."""

import argparse
import ast
import shlex
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "example" / "ep_mnist"


def _declared_options():
    """Read literal argparse flags without importing the training entry point."""
    tree = ast.parse((EXAMPLE / "train_mnist.py").read_text(encoding="utf-8"))
    return {
        arg.value
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "add_argument"
        for arg in call.args
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
    }


@pytest.mark.parametrize("filename", ["README.md", "README_ZH.md"])
def test_ep_mnist_walkthrough(filename):
    """Each run needs a fresh directory and evaluation needs a prior checkpoint."""
    options = _declared_options()
    paths = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    paths.add_argument("--output-dir", required=True, type=Path)
    paths.add_argument("--evaluate", type=Path)
    commands = (EXAMPLE / filename).read_text(encoding="utf-8").replace("\\\n", " ")
    outputs = set()
    checkpoints = set()
    evaluated = False
    for line in commands.splitlines():
        if not line.strip().startswith(("python ", "python3 ")):
            continue
        words = shlex.split(line, comments=True)
        if words[1:2] != ["example/ep_mnist/train_mnist.py"]:
            continue

        flags = {word.split("=", 1)[0] for word in words[2:] if word.startswith("--")}
        assert flags <= options, f"Unknown options {flags - options} in {line}"
        args, _ = paths.parse_known_args(words[2:])
        assert args.output_dir not in outputs, f"Reused output directory in {line}"
        outputs.add(args.output_dir)
        if args.evaluate is None:
            checkpoints.add(args.output_dir / "checkpoint.pt")
        else:
            assert args.evaluate in checkpoints, f"No prior training run for {line}"
            evaluated = True

    assert checkpoints, f"No training command found in {filename}"
    assert evaluated, f"No evaluation command found in {filename}"
