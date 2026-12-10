"""The supervised digits example passes its batch size into RBM pretraining."""

from pathlib import Path
import subprocess
import sys

import pytest


def test_supervised_dbn_passes_batch_size_to_pretrainer():
    pytest.importorskip("sklearn")
    pytest.importorskip("seaborn")
    example = Path(__file__).resolve().parents[1] / "example/dbn_digits"
    subprocess.run(
        [sys.executable, "-c", """
from supervised_dbn_digits import SupervisedDBNClassification

for size in (7, 64):
    classifier = SupervisedDBNClassification(batch_size=size, verbose=False)
    pretrainer = classifier.unsupervised_dbn
    assert pretrainer.batch_size == size
    assert pretrainer._trainer.batch_size == size
"""],
        cwd=example,
        check=True,
        timeout=30,
    )
