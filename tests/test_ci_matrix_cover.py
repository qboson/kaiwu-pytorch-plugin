"""CPU regressions for the compatibility-matrix set-cover example."""

from itertools import product

import numpy as np
import pytest

from example import ci_matrix_cover


def test_qubo_matches_coverage_cost_after_minimizing_surplus_bits():
    # Include a mandatory job and a row with three possible jobs. Covering a
    # row multiple times is allowed, and a three-job surplus needs two bits.
    coverage = np.array([[1, 0, 0], [1, 1, 1]])
    costs = np.array([4, 2, 3])
    quadratic, linear = ci_matrix_cover.coverage_qubo(coverage, costs)
    penalty = int(costs.sum()) + 1

    for mask in product((0, 1), repeat=len(costs)):
        energies = []
        for surplus in product((0, 1), repeat=len(linear) - len(costs)):
            state = np.asarray(mask + surplus)
            energies.append(0.5 * state @ quadratic @ state + linear @ state)
        uncovered = np.count_nonzero(coverage @ mask == 0)
        expected = costs @ mask + penalty * uncovered
        assert min(energies) + penalty * len(coverage) == expected


def test_uncoverable_requirement_is_reported():
    with pytest.raises(ValueError, match="at least one candidate"):
        ci_matrix_cover.coverage_qubo(np.array([[0, 0]]), np.array([1, 2]))


def test_example_with_real_local_search_has_an_independent_exact_reference(capsys):
    ci_matrix_cover.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2] == "Exact reference (16 job subsets): 8 runner-minutes"
    job_costs = {
        f"py{py}/torch{version}": cost
        for (py, version), cost in ci_matrix_cover.RUNNER_MINUTES.items()
    }
    feasible_costs = []
    for line in lines[:-2]:
        result = line.split(": ", 1)[1]
        if result.startswith("missing "):
            continue
        minutes, names = result.split(" runner-minutes, ")
        selected = names.split(", ")
        assert {name.split("/")[0] for name in selected} == {"py3.10", "py3.12"}
        assert {name.split("/")[1] for name in selected} == {"torch2.6.0", "torch2.7.0"}
        cost = sum(job_costs[name] for name in selected)
        assert int(minutes) == cost
        feasible_costs.append(cost)
    if feasible_costs:
        assert lines[-1] == f"Best feasible gap: {min(feasible_costs) - 8} runner-minutes"
    else:
        assert lines[-1] == "Local search returned no feasible selection"


def test_report_checks_original_jobs_and_costs(monkeypatch, capsys):
    # The first candidate covers every version. The second leaves two versions
    # uncovered. Surplus bits belong to the encoding and cannot cover a job.
    candidates = iter(([1, 1, 1, 1, 0, 0, 0, 0], [1, 0, 0, 0, 1, 1, 1, 1]))

    def candidate_from_solver(*_args, **_kwargs):
        return np.array(next(candidates))

    monkeypatch.setattr(ci_matrix_cover, "solve_qubo", candidate_from_solver)
    ci_matrix_cover.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (
        "All-zero start: 18 runner-minutes, py3.10/torch2.6.0, py3.10/torch2.7.0, "
        "py3.12/torch2.6.0, py3.12/torch2.7.0"
    )
    assert lines[1] == "All jobs, zero surplus: missing PyTorch 2.7.0, Python 3.12"
    assert lines[-1] == "Best feasible gap: 10 runner-minutes"
