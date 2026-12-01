"""Exercise completion checks for the Linux SQA controller without solvers."""

import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "example/molecular_design/scripts/run_sqa_cim_matched.py"
)


@unittest.skipUnless(sys.platform.startswith("linux"), "SQA controller requires Linux fork")
class TestSqaControllerResume(unittest.TestCase):
    """Completion markers and actual CSV artifacts must agree."""

    def setUp(self):
        spec = importlib.util.spec_from_file_location("sqa_controller", SCRIPT)
        self.controller = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.controller)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.condition = Path(folder.name)
        self.budget = self.condition / "budget.json"
        self.budget.write_text(json.dumps({"steps": [{"candidate_reads": 2}] * 2}))
        (self.condition / "run_meta.json").write_text(json.dumps({
            "counts": {"raw": 2, "solver_reads": 4},
            "checkpoint_sha256": "expected", "protocol_version": 6,
        }))
        self.raw = self.condition / "samples_raw.csv"
        self.raw.write_text('step,note\n0,"quoted\nnewline"\n1,done\n')
        self.reads = self.condition / "solver_reads.csv"
        self.reads.write_text("step\n0\n0\n1\n1\n")

    def is_complete(self):
        return self.controller._condition_is_complete(self.condition, self.budget, 2, "expected")

    def test_complete_outputs_can_be_reused(self):
        self.assertTrue(self.is_complete())

    def test_missing_raw_output_requires_a_retry(self):
        self.raw.unlink()
        self.assertFalse(self.is_complete())

    def test_incomplete_solver_reads_require_a_retry(self):
        self.reads.write_text("step\n0\n0\n1\n")
        self.assertFalse(self.is_complete())
