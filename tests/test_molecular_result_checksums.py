"""Provenance must cover the artifacts checked by the result verifier."""

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


VERIFIER = (
    Path(__file__).resolve().parents[1]
    / "example/molecular_design/scripts/verify_results.py"
)


@pytest.fixture
def verifier(tmp_path):
    """Load the offline verifier with a private temporary artifact root."""
    spec = importlib.util.spec_from_file_location("molecular_verifier", VERIFIER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = tmp_path
    (tmp_path / "results").mkdir()
    return module


@pytest.mark.parametrize("missing", ["selected_steps.csv.gz", "comparison.csv"])
def test_requires_checksums_for_both_csv_artifacts(verifier, missing):
    root = verifier.ROOT
    checksums = {}
    for name in ("selected_steps.csv.gz", "comparison.csv"):
        artifact = root / "results" / name
        contents = gzip.compress(b"solver\n") if name.endswith(".gz") else b"segment,property\n"
        artifact.write_bytes(contents)
        if name != missing:
            checksums[f"results/{name}"] = hashlib.sha256(contents).hexdigest()
    (root / "results/provenance.json").write_text(
        json.dumps({"published_sha256": checksums}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Missing published checksums") as error:
        verifier.verify()
    assert f"results/{missing}" in str(error.value)
