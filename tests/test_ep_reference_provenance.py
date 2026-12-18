"""Check the archived EP/BP evidence without training or fetching GitHub files."""

import hashlib
import json
from pathlib import Path


REFERENCE = Path(__file__).resolve().parents[1] / "example" / "ep_mnist" / "reference_results"


def read_reference(name):
    """Load a local artifact without normalizing bytes used for checksums."""
    return json.loads((REFERENCE / name).read_bytes())


def test_archived_results_cover_each_retained_run():
    """A missing manifest entry must fail even when all remaining hashes match."""
    manifest = read_reference("provenance.json")
    files = manifest["files"]
    retained = {path.relative_to(REFERENCE).as_posix() for path in REFERENCE.glob("*/*.json")}
    assert set(files) == retained
    assert {
        "ep-full-cpu/summary.json",
        "ep-full-cuda/summary.json",
        "bp-full-cpu/summary.json",
    } <= retained
    for name, entry in files.items():
        digest = hashlib.sha256((REFERENCE / name).read_bytes()).hexdigest()
        assert digest == entry["sha256"], name
        assert f"/blob/{manifest['archive_commit']}/" in entry["original_url"], name
        assert entry["original_url"].endswith("/" + name), name


def test_archived_sources_match_their_device_reports():
    """Match renamed source snapshots to the executed scripts on CPU and CUDA."""
    manifest = read_reference("provenance.json")
    sources = manifest["executed_sources"]
    # Both runs used a file named train_mnist.py, but executed different revisions.
    snapshots = {
        "ep-full-cpu": {
            "example/ep_mnist/train_mnist.py": "train_mnist_cpu_full.py",
            "example/ep_mnist/device_timing.py": "device_timing_cpu_full.py",
        },
        "ep-full-cuda": {
            "example/ep_mnist/train_mnist.py": "train_mnist_before_device.py",
            "runs/gpu-validation/run_device.py": "gpu_run_device.py",
        },
    }
    for run, scripts in snapshots.items():
        report = read_reference(f"{run}/device_report.json")
        hashes = {path.replace("\\", "/"): value for path, value in report["source_sha256"].items()}
        for script, snapshot in scripts.items():
            entry = sources[snapshot]
            assert hashes[script] == entry["sha256"], (run, snapshot)
            assert f"/blob/{manifest['archive_commit']}/" in entry["url"], snapshot
            assert entry["url"].endswith("/" + snapshot), snapshot
