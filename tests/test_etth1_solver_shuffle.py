"""Comparisons between solvers must hold the training examples fixed."""
import importlib.util
import inspect
from pathlib import Path

import pandas as pd
import torch


def test_solver_draws_do_not_change_training_order(tmp_path):
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/etth1_common.py"
    spec = importlib.util.spec_from_file_location("etth1_common", path)
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    common.TRAIN_ROWS, common.VAL_ROWS, common.TEST_ROWS = 64, 16, 16
    data = tmp_path / "windows.csv"
    pd.DataFrame({"date": pd.date_range("2017-01-01", periods=96, freq="h"),
                  "OT": range(96)}).to_csv(data, index=False)

    def epochs(seed, draws):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            kwargs = {}
            if "shuffle_seed" in inspect.signature(common.build_loaders).parameters:
                kwargs["shuffle_seed"] = seed
            train = common.build_loaders(data, 4, 2, 5, 1, 1, **kwargs)["train"]
            orders = []
            for _ in range(3):
                orders.append(torch.cat([x[:, 0, 0] for x, _ in train]).tolist())
                torch.rand(draws)
            return orders

    first = epochs(23, 0)
    assert len(set(first[0])) == 59
    assert first == epochs(23, 81)
    assert first[0] != first[1]
    assert first[0] != epochs(24, 0)[0]
    assert epochs(None, 0)[1] != epochs(None, 81)[1]
