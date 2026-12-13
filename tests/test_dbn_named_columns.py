"""The DBN output schema belongs to the final RBM, not the raw input."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError


def test_named_pipeline_and_transformed_index(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "example/dbn_digits/dbn_trainer.py"
    spec = importlib.util.spec_from_file_location("dbn_columns", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sampler = SimpleNamespace(solve=lambda q: np.ones((1, len(q))))
    monkeypatch.setattr(module, "SimulatedAnnealingOptimizer", lambda **kwargs: sampler)
    model = module.DBNPretrainer(hidden_layers_structure=[4, 2], n_epochs_rbm=1,
                                batch_size=2, verbose=False, shuffle=False)
    with pytest.raises(NotFittedError):
        model.get_feature_names_out()
    frame = pd.DataFrame(np.eye(3), columns=["a", "b", "c"], index=[5, 3, 7])
    pipeline = ColumnTransformer([("encoded", model, ["b", "a", "c"])])
    pipeline.set_output(transform="pandas")
    result = pipeline.fit_transform(frame)
    assert result.columns.tolist() == ["encoded__dbn_hidden_0", "encoded__dbn_hidden_1"]
    assert result.index.equals(frame.index)
    np.testing.assert_allclose(pipeline.transform(frame), result)
    fitted = pipeline.named_transformers_["encoded"]
    assert fitted.feature_names_in_.tolist() == ["b", "a", "c"]
    with pytest.raises(ValueError):
        fitted.transform(frame)
    with pytest.raises(ValueError, match="input_features"):
        fitted.get_feature_names_out(["a", "b", "c"])
