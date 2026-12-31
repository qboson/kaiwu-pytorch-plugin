"""Regression checks for input validation before loading QDiffusion weights."""
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.optim

SCRIPT = Path(__file__).resolve().parents[1] / "example/qdiffusion/simple/simple_train_example.py"

class ModelSetupReached(RuntimeError):
    pass

class TestSimpleTrainInputPreflight(unittest.TestCase):
    def run_example(self, fasta_path):
        bootstrap = types.ModuleType("_example_bootstrap")
        bootstrap.ensure_repo_src_on_path = lambda: None
        dplm = types.ModuleType("dplm")
        dplm_utils = types.ModuleType("dplm.utils")
        builder = types.ModuleType("dplm.utils.dplm_builder")

        def no_weights(**kwargs):
            raise ModelSetupReached("model setup reached")

        builder.build_qdiffusion = no_weights
        with patch.dict(sys.modules, {
            "_example_bootstrap": bootstrap,
            "dplm": dplm,
            "dplm.utils": dplm_utils,
            "dplm.utils.dplm_builder": builder,
        }):
            spec = importlib.util.spec_from_file_location("simple_train_preflight", SCRIPT)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            with patch.object(module, "default_fasta_path", return_value=fasta_path):
                module.main()

    def test_missing_fasta_rejected_before_setup(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "Example FASTA file not found"):
                self.run_example(Path(tmp) / "missing.fasta")

    def test_no_usable_fasta_rejected_before_setup(self):
        with tempfile.TemporaryDirectory() as tmp:
            fasta = Path(tmp) / "short.fasta"
            fasta.write_text(">short\nACD\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No usable sequences"):
                self.run_example(fasta)

    def test_valid_fasta_reaches_model_setup(self):
        with tempfile.TemporaryDirectory() as tmp:
            fasta = Path(tmp) / "valid.fasta"
            fasta.write_text(">valid\n" + "A" * 60 + "\n", encoding="utf-8")
            with self.assertRaises(ModelSetupReached):
                self.run_example(fasta)

if __name__ == "__main__":
    unittest.main()
