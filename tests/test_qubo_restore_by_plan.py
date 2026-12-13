"""A result may arrive after the same explorer has planned another problem."""
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("supports_vote", [False, True])
def test_reverse_completion_order_and_reused_index_buffer(monkeypatch, supports_vote):
    from kaiwu.torch_plugin.optimization import qubo

    scratch = np.empty(2, dtype=int)

    def split(matrix, **kwargs):
        scratch[:] = [int(matrix[0, 0]), 2]
        return np.zeros((3, 3)), scratch

    calls = []

    def restore(row, mapping, *options):
        calls.append(options)
        return row[mapping]

    name = "restore_splitted_solution" if supports_vote else "restore_split_solution"
    sdk = SimpleNamespace(**{name: restore})
    monkeypatch.setattr(qubo, "_get_kaiwu_split_helper", lambda: split)
    monkeypatch.setattr(qubo, "importlib", SimpleNamespace(import_module=lambda path: sdk))
    explorer = qubo.PrecisionSplitExplorer(target_precision=3, max_bits=4, max_precision=3)
    monkeypatch.setattr(explorer, "_adjust_to_precision", lambda matrix, bits: (matrix, {}))
    first = explorer.search(np.eye(2))
    second = explorer.search(np.array([[0, 1], [1, 0]]))
    row = np.array([-1, 1, -1])
    np.testing.assert_array_equal(second.restore_solution(row), [-1, -1])
    np.testing.assert_array_equal(first.restore_solution(row, vote=True), [1, -1])
    np.testing.assert_array_equal(explorer.restore_solution(row), [-1, -1])
    assert calls == ([(False,), (True,), (False,)] if supports_vote else [(), (), ()])
    with pytest.raises(ValueError, match="length"):
        first.restore_solution(row[:2])
    assert len(calls) == 3
