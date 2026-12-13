"""Restart completion must agree with the persisted SQA result tables."""

from concurrent.futures import Future
import csv
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture
def restart(tmp_path, monkeypatch):
    # The controller uses POSIX locking/forking in production. Exercise its real
    # restart and scheduling logic on Windows without launching solver workers.
    if sys.platform == "win32":
        monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(
            LOCK_EX=2, LOCK_NB=4, flock=lambda *_: None,
        ))
    path = (Path(__file__).resolve().parents[1]
            / "example/molecular_design/scripts/run_sqa_cim_matched.py")
    spec = importlib.util.spec_from_file_location("sqa_matched_controller", path)
    controller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controller)

    root = tmp_path / "experiment"
    root.mkdir()
    controller_path = root / path.name
    controller_path.write_bytes(path.read_bytes())
    monkeypatch.setattr(controller, "__file__", str(controller_path))
    source = root / "sqa"
    source.mkdir()
    budgets = root / "budgets"
    budgets.mkdir()
    conditions = ["qed_b0_R00_s42", "logp_b4_R24_s42"]
    config = {"conditions": conditions, "checkpoint": "checkpoint.pt",
              "reference_manifest": "references.json"}
    config_path = root / "config.json"
    config_path.write_text(json.dumps(config))
    inputs = {}
    for key, filename in (("dataset", "zinc250k.csv"),
                          ("checkpoint", "checkpoint.pt"),
                          ("references", "references.json")):
        input_path = root / filename
        input_path.write_text(key)
        inputs[key] = {"path": filename, "sha256": controller.sha(input_path)}
    (root / "inputs.json").write_text(json.dumps(inputs))
    # Extra steps distinguish pilot's prefix budget from the full-run budget.
    reads = [2 + step % 3 for step in range(105)]
    for condition in conditions:
        (budgets / (condition + ".json")).write_text(json.dumps({
            "steps": [{"candidate_reads": count} for count in reads],
        }))
    for name, value in (("ROOT", root), ("SOURCE", source),
                        ("CONFIG", config_path), ("BUDGETS", budgets),
                        ("OUT", root / "results")):
        monkeypatch.setattr(controller, name, value)
    monkeypatch.setattr(controller.importlib.metadata, "version", lambda _: "test")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    for name in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "PYTHONDONTWRITEBYTECODE"):
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setitem(sys.modules, "rdkit", SimpleNamespace(
        RDLogger=SimpleNamespace(DisableLog=lambda _: None),
    ))
    data = ModuleType("qc_mol_design.data")
    loads = []
    data.load_zinc12k = lambda **kwargs: loads.append(kwargs)
    monkeypatch.setitem(sys.modules, "qc_mol_design", ModuleType("qc_mol_design"))
    monkeypatch.setitem(sys.modules, "qc_mol_design.data", data)
    monkeypatch.setattr(controller.multiprocessing, "get_context", lambda _: None)
    queued = []

    class Executor:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def submit(self, _worker, condition, scope, n_opt):
            queued.append((condition, scope, n_opt))
            future = Future()
            future.set_result({"condition": condition, "ok": True})
            return future

    monkeypatch.setattr(controller, "ProcessPoolExecutor", Executor)

    def prepare(scope):
        steps = 12 if scope == "pilot" else 100
        base = controller.OUT / scope
        for condition in conditions:
            dest = base / "conditions" / condition
            dest.mkdir(parents=True)
            (dest / "run_meta.json").write_text(json.dumps({
                "counts": {"raw": steps, "solver_reads": sum(reads[:steps])},
                "checkpoint_sha256": inputs["checkpoint"]["sha256"],
                "protocol_version": 6,
            }))
            for filename, count in (("samples_raw.csv", steps),
                                    ("solver_reads.csv", sum(reads[:steps]))):
                with (dest / filename).open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["global_step", "smiles", "invalid_reason"])
                    # Include quoted commas/newlines: count CSV records, not lines.
                    writer.writerows((i, "CC", "audit, detail\ncontinued")
                                     for i in range(count))
        monkeypatch.setattr(sys, "argv", [str(path), "--scope", scope])
        return base

    return SimpleNamespace(controller=controller, prepare=prepare, queued=queued,
                           loads=loads, conditions=conditions)


@pytest.mark.parametrize("scope", ["pilot", "full"])
def test_restart_skips_intact_results(restart, scope):
    base = restart.prepare(scope)

    restart.controller.main()

    assert restart.queued == []
    assert restart.loads == []
    progress = json.loads((base / "progress.json").read_text())
    assert progress["status"] == "complete"
    assert progress["completed_conditions"] == 2
    assert progress["completed_steps"] == 2 * (12 if scope == "pilot" else 100)


@pytest.mark.parametrize("scope", ["pilot", "full"])
@pytest.mark.parametrize("filename", ["samples_raw.csv", "solver_reads.csv"])
@pytest.mark.parametrize("damage", [
    "missing", "empty", "header_only", "short", "extra", "partial_row", "broken_quote",
])
def test_restart_queues_incomplete_results(restart, scope, filename, damage):
    base = restart.prepare(scope)
    condition = restart.conditions[0]
    path = base / "conditions" / condition / filename
    if damage == "missing":
        path.unlink()
    elif damage == "empty":
        path.write_text("", encoding="utf-8")
    else:
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.reader(stream))
        if damage == "header_only":
            rows = rows[:1]
        elif damage == "short":
            rows = rows[:-1]
        elif damage == "extra":
            rows.append(rows[-1])
        elif damage == "partial_row":
            rows[-1] = rows[-1][:1]
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerows(rows[:-1] if damage == "broken_quote" else rows)
            if damage == "broken_quote":
                stream.write('1,CC,"unfinished')

    restart.controller.main()

    assert restart.queued == [(condition, scope, 2 if scope == "pilot" else 90)]
    assert len(restart.loads) == 1


@pytest.mark.parametrize("mismatch", ["raw", "solver_reads", "checkpoint_sha256", "protocol_version"])
def test_intact_csvs_still_require_matching_metadata(restart, mismatch):
    base = restart.prepare("pilot")
    condition = restart.conditions[0]
    path = base / "conditions" / condition / "run_meta.json"
    meta = json.loads(path.read_text())
    if mismatch in meta["counts"]:
        meta["counts"][mismatch] -= 1
    elif mismatch == "checkpoint_sha256":
        meta[mismatch] = "different checkpoint"
    else:
        meta[mismatch] -= 1
    path.write_text(json.dumps(meta))

    restart.controller.main()

    assert restart.queued == [(condition, "pilot", 2)]
