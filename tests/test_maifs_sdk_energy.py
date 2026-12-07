"""MAIFS SDK submissions must minimize the original binary QUBO objective."""
from itertools import product
import inspect

import numpy as np
import pytest
import torch

import kaiwu as kw
from kaiwu.torch_plugin.maifs import qubo
from kaiwu.torch_plugin.maifs.plugin import FeatureSelectionWrapper


MATH_CASES = [
    pytest.param(np.zeros((3, 3)), np.array([-3., 1., 2.]), id="linear"),
    pytest.param(np.array([[1., 0.], [2., -1.]]), np.array([-3., 4.]),
                 id="diagonal-and-asymmetric-interaction"),
    pytest.param(np.array([[1., .5, -.25], [1.5, -2., 0.], [.75, -1., .25]]),
                 np.array([.25, -1., 2.]), id="mixed-three-variable"),
]


def binary_states(size):
    return np.array(list(product((0, 1), repeat=size)))


def polynomial(states, coefficients, linear):
    """Independent scalar x^T A x + l^T x, including both off-diagonal entries."""
    size = len(linear)
    return np.array([
        sum(coefficients[i, j] * bits[i] * bits[j]
            for i, j in product(range(size), repeat=2))
        + sum(linear[i] * bits[i] for i in range(size))
        for bits in states
    ])


def both_gauges(states):
    spins = np.column_stack((2 * states - 1, np.ones(len(states), dtype=int)))
    return np.concatenate((spins, -spins))


def sdk_minimum(matrix):
    """Enumerate using the actual SDK energy; no annealing algorithm is emulated."""
    spins = np.array(list(product((-1, 1), repeat=len(matrix))))
    energies = kw.common.hamiltonian(matrix, spins)
    return spins[[int(np.argmin(energies))]]


@pytest.fixture(autouse=True)
def preserve_caller_rng():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


@pytest.fixture
def offline_sa(monkeypatch):
    """Keep the real SDK constructor, solve dispatcher and flip-energy method."""
    optimizer_class = kw.classical.SimulatedAnnealingOptimizer
    calls = []

    def single_process(instance, ising_matrix=None, init_solution=None, rand_seed=None):
        assert type(instance) is optimizer_class
        instance.set_matrix(ising_matrix)
        calls.append(instance)
        return sdk_minimum(instance.matrix)

    # Replace only licensed annealing execution, with legal exact energy solutions.
    monkeypatch.setattr(optimizer_class, "single_process_solve", single_process)
    return calls


@pytest.fixture
def offline_cim(monkeypatch):
    """Keep real SDK precision/split/restore; replace only cloud submission."""
    signature = inspect.signature(kw.cim.CIMOptimizer)
    state = {"plans": [], "inputs": [], "submitted": [], "restored": []}
    original_search = qubo.PrecisionSplitExplorer.search
    original_restore = qubo.PrecisionSplitExplorer.restore_solution

    def search(instance, matrix):
        state["inputs"].append(np.array(matrix, copy=True))
        plan = original_search(instance, matrix)
        state["plans"].append(plan)
        return plan

    def restore(instance, solution, vote=False):
        restored = original_restore(instance, solution, vote)
        state["restored"].append(np.array(restored, copy=True))
        return restored

    class OfflineCIM:
        def __init__(self, **kwargs):
            signature.bind(**kwargs)

        def solve(self, matrix):
            state["submitted"].append(np.array(matrix, copy=True))
            return sdk_minimum(matrix)

    monkeypatch.setattr(kw.cim, "CIMOptimizer", OfflineCIM)
    monkeypatch.setattr(qubo.PrecisionSplitExplorer, "search", search)
    monkeypatch.setattr(qubo.PrecisionSplitExplorer, "restore_solution", restore)
    monkeypatch.setattr(kw.common.CheckpointManager, "save_dir", None)
    return state


def cim_options(path, target=4, precision=4):
    return {"save_dir": path, "cleanup_records": False, "target_precision": target,
            "max_precision": precision, "max_bits": 32}


@pytest.mark.parametrize("coefficients, linear", MATH_CASES)
def test_public_symbolic_conversion_keeps_its_positive_upper_triangular_convention(
    coefficients, linear
):
    states = binary_states(len(linear))
    expected = polynomial(states, coefficients, linear)
    # solve() takes the Hessian-form quadratic coefficient: 1/2 x^T Q x + l^T x.
    matrix = qubo.QuadraticLinearSolver().solve(2 * coefficients, linear)
    assert np.count_nonzero(np.tril(matrix)) == 0
    spins = both_gauges(states)
    positive_energy = -kw.common.hamiltonian(matrix, spins)
    np.testing.assert_allclose(positive_energy - positive_energy[0],
                               np.tile(expected - expected[0], 2), rtol=0, atol=1e-12)
    upper = np.triu(coefficients + coefficients.T, 1)
    np.fill_diagonal(upper, np.diag(coefficients) + linear)
    np.testing.assert_array_equal(
        qubo.QuadraticLinearSolver.qubo_matrix_to_ising_matrix(upper), matrix)


@pytest.mark.parametrize("coefficients, linear", MATH_CASES)
def test_sa_submission_sdk_energy_matches_original_qubo_for_all_states_and_gauges(
    offline_sa, coefficients, linear
):
    states = binary_states(len(linear))
    expected = polynomial(states, coefficients, linear)
    result = qubo.solve_qubo(2 * coefficients, linear, states[0], solver="sa")
    matrix = offline_sa[-1].matrix
    actual = kw.common.hamiltonian(matrix, both_gauges(states))
    np.testing.assert_allclose(actual - actual[0], np.tile(expected - expected[0], 2),
                               rtol=0, atol=1e-12)
    assert polynomial([result], coefficients, linear)[0] == pytest.approx(expected.min())


@pytest.mark.parametrize("coefficients, linear", MATH_CASES)
def test_actual_sdk_flip_delta_matches_submitted_energy_changes(
    offline_sa, coefficients, linear
):
    states = binary_states(len(linear))
    qubo.solve_qubo(2 * coefficients, linear, states[0], solver="sa")
    optimizer = offline_sa[-1]
    np.testing.assert_array_equal(optimizer.matrix, optimizer.matrix.T)
    for spins in both_gauges(states):
        before = kw.common.hamiltonian(optimizer.matrix, spins[None])[0]
        for index in range(len(spins)):
            flipped = spins.copy()
            flipped[index] *= -1
            difference = kw.common.hamiltonian(optimizer.matrix, flipped[None])[0] - before
            assert optimizer._dlt_h_single_flip(spins, index) == pytest.approx(difference)


@pytest.mark.parametrize("coefficients, linear, target, precision, split", [
    (np.zeros((2, 2)), np.array([-2., 4.]), 4, 4, False),
    (np.array([[1., 0.], [2., -1.]]), np.array([-3., 4.]), 4, 4, False),
    (np.zeros((2, 2)), np.array([-2., 8.]), 2, 4, True),
], ids=["linear", "interactions", "real-variable-splitting"])
def test_cim_preprocessing_and_restoration_preserve_qubo_energy_ordering(
    offline_cim, tmp_path, coefficients, linear, target, precision, split
):
    states = binary_states(len(linear))
    expected = polynomial(states, coefficients, linear)
    result = qubo.solve_qubo(2 * coefficients, linear, states[0], solver="kaiwu_cim",
                             **cim_options(tmp_path, target, precision))
    matrix = offline_cim["inputs"][-1]
    actual = kw.common.hamiltonian(matrix, both_gauges(states))
    np.testing.assert_allclose(actual - actual[0], np.tile(expected - expected[0], 2),
                               rtol=0, atol=1e-12)
    plan = offline_cim["plans"][-1]
    submitted = offline_cim["submitted"][-1]
    np.testing.assert_array_equal(submitted, plan.split_matrix)
    assert submitted.dtype.kind in "iu"
    np.testing.assert_array_equal(submitted, submitted.T)
    assert (plan.split_size > len(linear) + 1) == split
    expanded = np.array([kw.preprocess.construct_split_solution(spins, plan.last_var_idx)
                         for spins in both_gauges(states)])
    split_energy = kw.common.hamiltonian(submitted, expanded)
    scale = float(plan.precision_info["multiplier"])
    assert scale > 0 and np.isfinite(scale)
    np.testing.assert_allclose(split_energy - split_energy[0],
                               scale * np.tile(expected - expected[0], 2),
                               rtol=0, atol=1e-12)
    assert offline_cim["restored"][-1].shape == (len(linear) + 1,)
    assert polynomial([result], coefficients, linear)[0] == pytest.approx(expected.min())


@pytest.mark.parametrize("backend", ["local_search", "sa", "kaiwu_cim"])
def test_real_feature_mask_update_selects_lower_loss_and_regularization(
    offline_sa, offline_cim, tmp_path, backend
):
    model = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1., 0.]]))
    kwargs = cim_options(tmp_path, 8, 8) if backend == "kaiwu_cim" else {}
    selector = FeatureSelectionWrapper(model, 2, lambda_reg=.125, solver=backend,
                                      solver_kwargs=kwargs, min_selected_features=0)
    states = binary_states(2)
    # The true scalar loss is quadratic, so its MAIFS Taylor model is exact here.
    objectives = [.5 * (a - 1) ** 2 + .125 * (a + b) for a, b in states]
    result = selector.update_mask([(torch.eye(2), torch.tensor([[1.], [0.]]))],
                                   torch.nn.MSELoss())
    np.testing.assert_array_equal(result, states[int(np.argmin(objectives))])
    np.testing.assert_array_equal(selector.get_support(), result.astype(bool))


@pytest.mark.parametrize("coefficients, linear", MATH_CASES[:2])
def test_local_search_keeps_correct_existing_results_from_every_initial_state(
    coefficients, linear
):
    states = binary_states(len(linear))
    expected = polynomial(states, coefficients, linear)
    for initial in states:
        result = qubo.solve_qubo(2 * coefficients, linear, initial, solver="local_search")
        assert polynomial([result], coefficients, linear)[0] == pytest.approx(expected.min())


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"max_bits": None}, ValueError, "max_bits"),
        ({"target_precision": 1}, ValueError, "target_precision"),
        ({"start_precision": 1}, ValueError, "start_precision"),
        ({"start_precision": 10, "max_precision": 8}, ValueError, "max_precision"),
        ({"precision_step": 1.5}, TypeError, "precision_step"),
        ({"precision_step": 0}, ValueError, "precision_step"),
    ],
)
def test_precision_search_validates_configuration(options, error, message):
    """Reject invalid precision settings before calling the SDK."""
    with pytest.raises(error, match=message):
        qubo.PrecisionSplitExplorer(**({"max_bits": 8} | options))


def test_precision_search_refines_at_the_capacity_boundary(monkeypatch):
    """Use controlled split sizes to verify search independently of SDK versions."""
    explorer = qubo.PrecisionSplitExplorer(
        target_precision=2, max_bits=4, max_precision=8, min_precision=3,
        precision_step=3, min_increment=0.5,
    )
    calls = []

    def split(matrix, *, param_bit, min_increment, penalty, round_to_increment):
        assert matrix.shape == (2, 2)
        assert (param_bit, min_increment, penalty, round_to_increment) == (2, 0.5, None, True)
        size = next(sizes)
        calls.append(size)
        return np.zeros((size, size)), np.array([0, 1])

    # 容量上限为 4。粗搜先可行后超限，细搜在边界上选出最高的可行精度。
    sizes = iter([3, 6, 4, 5])
    monkeypatch.setattr(kw.preprocess, "perform_precision_adaption_split", split)
    plan = explorer.search(np.array([[0., 1.], [1., 0.]]))
    assert plan.source_precision == 4
    assert plan.split_size == 4
    assert calls == [3, 6, 4, 5]
    assert [(item["source_precision"], item["phase"]) for item in plan.history] == [
        (3, "coarse"), (6, "coarse"), (4, "fine"), (5, "fine"),
    ]


def test_precision_search_reports_infeasible_split(monkeypatch):
    """Reject invalid inputs and report a split that exceeds capacity."""
    explorer = qubo.PrecisionSplitExplorer(target_precision=2, max_bits=2)
    with pytest.raises(ValueError, match="before restoring"):
        explorer.restore_solution(np.array([1, -1]))
    with pytest.raises(ValueError, match="square matrix"):
        explorer.search(np.ones((2, 3)))
    with pytest.raises(ValueError, match="already exceeds|cannot be larger"):
        explorer.search(np.eye(3))
    monkeypatch.setattr(
        kw.preprocess, "perform_precision_adaption_split",
        lambda matrix, **kwargs: (np.eye(3), np.array([0, 2])),
    )
    with pytest.raises(RuntimeError, match="first attempted precision produced size 3"):
        explorer.search(np.eye(2))


@pytest.mark.parametrize(
    "quadratic, linear, initial, solver, options, message",
    [
        (np.ones((2, 3)), [0, 0], [0, 0], "local_search", {}, "square matrix"),
        (np.eye(2), [0], [0, 0], "local_search", {}, "length matching"),
        (np.eye(2), [np.inf, 0], [0, 0], "local_search", {}, "finite values"),
        (np.eye(2), [0, 0], [0], "local_search", {}, "initial_state must match"),
        (np.eye(2), [0, 0], [0, 2], "local_search", {}, "binary 0/1"),
        (np.eye(2), [0, 0], [0, 0], "unknown", {}, "Unsupported solver"),
        (np.eye(2), [0, 0], [0, 0], "local_search", {"max_iter": 0}, "positive integer"),
        (np.eye(2), [0, 0], [0, 0], "sa", {"max_iter": 0}, "positive integer"),
    ],
)
def test_solve_qubo_rejects_invalid_problems(quadratic, linear, initial, solver, options, message):
    """Fail before solver execution on invalid problem data or solver options."""
    with pytest.raises(ValueError, match=message):
        qubo.solve_qubo(quadratic, linear, initial, solver=solver, **options)


@pytest.mark.parametrize(
    "spins, message",
    [
        (np.empty((0, 3)), "at least one"),
        (np.ones((1, 1, 3)), "one- or two-dimensional"),
        (np.ones(2), "auxiliary spin"),
        (np.array([1, 0, -1]), "only -1/1"),
    ],
)
def test_solve_qubo_rejects_invalid_solver_output(monkeypatch, spins, message):
    """Check solver responses before returning a binary mask."""
    monkeypatch.setattr(qubo, "_solve_ising_local_search", lambda *args, **kwargs: spins)
    with pytest.raises(RuntimeError, match=message):
        qubo.solve_qubo(np.eye(2), [0, 0], [0, 0])


def test_cim_cleanup_handles_vector_solution_and_both_record_types(monkeypatch, tmp_path):
    """Exercise decoding and checkpoint cleanup with an offline optimizer."""
    records = tmp_path / "records"
    records.mkdir()
    (records / "cache").mkdir()
    (records / "run.json").write_text("{}", encoding="utf-8")
    # 记录只写入 pytest 的临时目录，替换真机提交并自动恢复 SDK 的目录设置。
    monkeypatch.setattr(kw.common.CheckpointManager, "save_dir", None)
    options = {}

    class OfflineCIM:  # pylint: disable=too-few-public-methods
        """Return one spin vector with a flipped auxiliary spin."""

        def __init__(self, **kwargs):
            options.update(kwargs)

        def solve(self, matrix):
            """Verify the problem size, then return one candidate."""
            assert matrix.shape == (3, 3)
            return np.array([-1, 1, -1])

    monkeypatch.setattr(kw.cim, "CIMOptimizer", OfflineCIM)
    result = qubo.solve_qubo(
        np.zeros((2, 2)), [-1, 1], [0, 0], solver="kaiwu_cim",
        **(cim_options(records) | {"interval": 2, "cleanup_records": True}),
    )
    np.testing.assert_array_equal(result, [1, 0])
    assert options["interval"] == 2
    assert not list(records.iterdir())


def test_solver_failure_preserves_backend_context(monkeypatch):
    """Expose missing SA results with the failed backend in the error."""
    monkeypatch.setattr(kw.classical.SimulatedAnnealingOptimizer, "solve", lambda *args: None)
    with pytest.raises(RuntimeError, match="MAIFS solver 'sa' failed.*did not return a solution"):
        qubo.solve_qubo(np.eye(2), [0, 0], [0, 0], solver="sa")
