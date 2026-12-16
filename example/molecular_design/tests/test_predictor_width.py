import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
MOL_ROOT = TESTS_DIR.parent


class PropertyMLPValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for flavor in ("cim_sa", "sqa"):
            path = str(MOL_ROOT / flavor)
            if path not in sys.path:
                sys.path.insert(0, path)

    def test_both_flavors_reject_invalid_widths_and_booleans(self):
        import importlib
        import torch

        for flavor in ("cim_sa", "sqa"):
            flavor_path = str(MOL_ROOT / flavor)
            sys.path = [flavor_path] + [p for p in sys.path if p not in (str(MOL_ROOT / "cim_sa"), str(MOL_ROOT / "sqa"))]
            for mod_name in list(sys.modules):
                if mod_name == "qc_mol_design" or mod_name.startswith("qc_mol_design."):
                    sys.modules.pop(mod_name, None)
            predictors = importlib.import_module("qc_mol_design.models.predictors")
            PropertyMLP = predictors.PropertyMLP

            for bad_dim in (0, -1, True, False, 1.5, "8"):
                with self.subTest(flavor=flavor, bad_dim=bad_dim):
                    with self.assertRaisesRegex(ValueError, "positive integer"):
                        PropertyMLP(in_dim=bad_dim)

            model = PropertyMLP(in_dim=4)
            out = model(torch.ones(2, 4))
            self.assertEqual(tuple(out.shape), (2,))


if __name__ == "__main__":
    unittest.main()
