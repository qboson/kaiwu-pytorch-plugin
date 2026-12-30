"""A CSV table contributes observations in sampler order, not column order."""
import importlib.util
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


def wrap(table):
    path = Path(__file__).resolve().parents[1] / "example/bm_generation/data_loader.py"
    spec = importlib.util.spec_from_file_location("bm_csv", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CSVDataset(table)


def test_integer_columns_are_not_sample_indices():
    frame = pd.DataFrame([[0, 1], [2, 3]], index=[20, 10])
    dataset = wrap(frame)
    row = dataset[1]
    torch.testing.assert_close(row, torch.tensor([2., 3.]))
    row.zero_()
    assert frame.iloc[1].tolist() == [2, 3]


def test_csv_loader_order_and_independent_repeated_rows():
    frame = pd.read_csv(StringIO("id,a,b\nX,1,2\nY,3,4\nZ,5,6\n"), index_col="id")
    for source in (frame, frame.to_numpy(), frame.to_numpy().tolist()):
        data = wrap(source)
        batches = list(DataLoader(data, batch_size=2, sampler=[2, 2, 0]))
        assert [len(batch) for batch in batches] == [2, 1]
        torch.testing.assert_close(torch.cat(batches), torch.tensor([[5., 6.], [5., 6.], [1., 2.]]))
        np.testing.assert_array_equal(data[-1].numpy(), [5, 6])
    a, b = wrap(frame).__getitems__([1, 1])
    a.zero_()
    torch.testing.assert_close(b, torch.tensor([3., 4.]))
