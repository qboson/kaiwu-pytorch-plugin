"""The SQA controller consumes the exact files listed in its input manifest."""

from concurrent.futures import Future
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


def test_sqa_controller_uses_verified_paths_and_hashes(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    source = (
        Path(__file__).resolve().parents[1]
        / "example/rbm_molecular_design/scripts/run_sqa_cim_matched.py"
    )
    script = tmp_path / "scripts" / source.name
    script.parent.mkdir()
    shutil.copyfile(source, script)
    paths = {}
    inputs = {}
    for name in ("dataset", "checkpoint", "references"):
        path = tmp_path / f"verified-{name}"
        path.write_text(f"{name} fixture", encoding="utf-8")
        paths[name] = path
        inputs[name] = {
            "path": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (tmp_path / "inputs.json").write_text(json.dumps(inputs), encoding="utf-8")
    config = tmp_path / "configs/sqa.json"
    config.parent.mkdir()
    config.write_text(json.dumps({
        "conditions": ["qed_b0_R00_s42"],
        "checkpoint": "unused-checkpoint",
        "reference_manifest": "unused-references",
    }), encoding="utf-8")

    main = runpy.run_path(str(script))["main"]
    namespace = main.__globals__
    data_module = ModuleType("qc_mol_design.data")
    seen = {}

    def load_data(path):
        seen["dataset"] = Path(path)
        return object()

    def run_worker_script(_path, run_name):
        assert run_name == "__main__"
        seen["checkpoint"] = Path(sys.argv[sys.argv.index("--checkpoint") + 1])
        seen["references"] = Path(sys.argv[sys.argv.index("--reference-manifest") + 1])

    class InlinePool:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def submit(self, worker, *args):
            future = Future()
            future.set_result(worker(*args))
            return future

    data_module.load_zinc12k = load_data
    package = ModuleType("qc_mol_design")
    package.data = data_module
    monkeypatch.setitem(sys.modules, "qc_mol_design", package)
    monkeypatch.setitem(sys.modules, "qc_mol_design.data", data_module)
    monkeypatch.setitem(sys.modules, "qc_mol_design.config", SimpleNamespace(CFG=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "rdkit",
                        SimpleNamespace(RDLogger=SimpleNamespace(DisableLog=lambda _name: None)))
    monkeypatch.setattr(torch, "set_num_threads", lambda _threads: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _threads: None)
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(sys, "argv", [str(script), "--workers", "1"])
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(namespace, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(namespace["importlib"].metadata, "version", lambda _name: "test")
    monkeypatch.setattr(namespace["runpy"], "run_path", run_worker_script)

    main()

    assert seen == paths
    out = tmp_path / "results/new_sqa/full/manifest.json"
    manifest = json.loads(out.read_text(encoding="utf-8"))
    for name in paths:
        assert manifest[f"{name}_sha256"] == inputs[name]["sha256"]
