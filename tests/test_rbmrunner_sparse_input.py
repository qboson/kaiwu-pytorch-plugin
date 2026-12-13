"""Use the same RBM updates for sparse and dense features."""
from scipy import sparse
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


def load_example(relative):
    pytest.importorskip("seaborn")
    path = Path(__file__).resolve().parents[1] / "example" / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("sparse_type", [sparse.csr_matrix, sparse.coo_matrix])
def test_sparse_rows_match_dense_train_and_transform(sparse_type, monkeypatch):
    entry = load_example("rbm_digits/rbm_digits.py")
    data = np.eye(7, 6, dtype=np.float32)
    calls = []
    original = sparse.csr_matrix.toarray

    def record(matrix, *args, **kwargs):
        calls.append(matrix.shape[0])
        return original(matrix, *args, **kwargs)

    monkeypatch.setattr(sparse.csr_matrix, "toarray", record)

    class Sampler:
        def solve(self, matrix):
            return np.ones((2, len(matrix)))

    def run(matrix):
        with torch.random.fork_rng(devices=[]):
            runner = entry.RBMRunner(n_components=3, batch_size=3, n_iter=2)
            runner.device = torch.device("cpu")
            runner.sampler = Sampler()
            torch.random.default_generator.manual_seed(13)
            runner.fit(matrix)
            return runner.rbm.state_dict(), runner.transform(matrix)

    params, expected = run(data)
    actual, features = run(sparse_type(data))
    torch.testing.assert_close(actual, params)
    np.testing.assert_allclose(features, expected, atol=1e-6)
    assert calls == [3, 3, 1] * 3
