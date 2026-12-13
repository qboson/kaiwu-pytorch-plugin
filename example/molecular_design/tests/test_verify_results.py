import importlib.util
import json
from pathlib import Path

import pytest

VERIFY_RESULTS_PATH = Path(__file__).resolve().parents[1] / "scripts" / "verify_results.py"
VERIFY_RESULTS_SPEC = importlib.util.spec_from_file_location("verify_results", VERIFY_RESULTS_PATH)
verify_results = importlib.util.module_from_spec(VERIFY_RESULTS_SPEC)
VERIFY_RESULTS_SPEC.loader.exec_module(verify_results)


@pytest.mark.parametrize(
    "missing_input",
    ("results/selected_steps.csv.gz", "results/comparison.csv"),
)
def test_verify_requires_digest_for_every_input(monkeypatch, missing_input):
    root = Path("fixture-root")
    other_input = next(
        name
        for name in ("results/selected_steps.csv.gz", "results/comparison.csv")
        if name != missing_input
    )
    provenance = {
        "published_sha256": {other_input: "placeholder-digest"}
    }
    monkeypatch.setattr(verify_results, "ROOT", root)
    original_read_text = Path.read_text

    def read_text(path, *args, **kwargs):
        if path == root / "results/provenance.json":
            return json.dumps(provenance)
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(
        verify_results,
        "sha",
        lambda path: pytest.fail("input hashes must not be checked before required digests"),
    )

    with pytest.raises(ValueError, match=f"Missing published digest: {missing_input}"):
        verify_results.verify()
