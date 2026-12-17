"""Contract tests for example sampler wall-time accounting."""
import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('ep_timing', Path(__file__).resolve().parents[1] / 'example/ep_mnist/device_timing.py')
timing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timing)


def test_sampler_accounting_preserves_result_and_failure(monkeypatch):
    ticks = iter([1., 3., 4., 7.])
    monkeypatch.setattr(timing.time, 'perf_counter', lambda: next(ticks))
    class Solver:
        def solve(self, matrix):
            if matrix is None:
                raise ValueError('failed')
            return matrix
    sampler = timing.SamplerTimer(Solver())
    expected = object()
    assert sampler.solve(expected) is expected
    with pytest.raises(ValueError):
        sampler.solve(None)
    assert sampler.calls == 2
    assert sampler.seconds == 5.


def test_cuda_request_never_silently_falls_back(monkeypatch):
    monkeypatch.setattr(timing.torch.cuda, 'is_available', lambda: False)
    with pytest.raises(ValueError, match='unavailable'):
        timing.select_device('cuda')
    assert str(timing.select_device('cpu')) == 'cpu'


def test_explicit_cuda_device_keeps_the_requested_index(monkeypatch):
    """An invalid ordinal must never alias a different visible GPU."""
    monkeypatch.setattr(timing.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(timing.torch.cuda, 'device_count', lambda: 2)
    assert str(timing.select_device('cuda')) == 'cuda'
    assert str(timing.select_device('cuda:1')) == 'cuda:1'
    for index in (2, 128, 255, 256, 257):
        with pytest.raises(ValueError, match='index'):
            timing.select_device(f'cuda:{index}')
