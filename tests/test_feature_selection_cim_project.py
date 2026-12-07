"""Exercise CIM project configuration in both feature-selection scripts."""

from pathlib import Path
import runpy

import numpy as np
import pytest


EXAMPLES = Path(__file__).resolve().parents[1] / "example" / "feature_selection"
LINEAR = "linear_regression_solvers.py"
NEURAL = "neural_network_kaiwu_cim.py"


@pytest.fixture
def load_example(monkeypatch):
    """Keep actual inputs and model setup while replacing solver calls."""
    monkeypatch.syspath_prepend(str(EXAMPLES))

    def load(filename):
        main = runpy.run_path(str(EXAMPLES / filename))["main"]
        calls = []

        class RecordingSelector:
            def __init__(self, model, *, solver, solver_kwargs, **_kwargs):
                self.model = model
                calls.append((solver, solver_kwargs.get("project_no")))

            def fit_weights(self, *_args, **_kwargs):
                pass

            def __call__(self, inputs):
                return self.model(inputs)

            def selected_indices(self):
                return np.array([0])

        monkeypatch.setitem(main.__globals__, "FeatureSelectionWrapper", RecordingSelector)
        monkeypatch.setitem(main.__globals__, "_init_kaiwu_license_from_env", lambda: None)
        return main, calls

    return load


@pytest.mark.parametrize("example", [LINEAR, NEURAL])
def test_passes_configured_project_to_every_cim_solver(monkeypatch, load_example, example):
    monkeypatch.setenv("KAIWU_PROJECT_NO", " 314159 ")
    main, calls = load_example(example)
    main()
    projects = [project for solver, project in calls if solver == "kaiwu_cim"]
    assert projects == ["314159"] * (1 if example == LINEAR else 3)


def test_linear_runs_non_cim_solvers_without_a_project(monkeypatch, load_example, capsys):
    monkeypatch.delenv("KAIWU_PROJECT_NO", raising=False)
    main, calls = load_example(LINEAR)
    main()
    assert [solver for solver, _ in calls] == ["local_search", "sa"]
    assert "KAIWU_PROJECT_NO" in capsys.readouterr().out


def test_neural_cli_requires_a_project_before_solver_setup(monkeypatch, load_example):
    monkeypatch.setenv("KAIWU_PROJECT_NO", "  ")
    main, calls = load_example(NEURAL)
    with pytest.raises(SystemExit, match="KAIWU_PROJECT_NO"):
        main()
    assert not calls
