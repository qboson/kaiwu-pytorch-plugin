"""Select a small smoke-test matrix with the KPP local QUBO solver.

The four Python/PyTorch pairs are a fixed sample of KPP's Linux compatibility
matrix (linked in the example index). Runner-minute costs are illustrative.
Coverage means visiting each specified version at least once across all jobs.
"""

from itertools import product

import numpy as np

from kaiwu.torch_plugin.optimization.qubo import solve_qubo


RUNNER_MINUTES = {
    ("3.10", "2.6.0"): 4,
    ("3.10", "2.7.0"): 7,
    ("3.12", "2.6.0"): 3,
    ("3.12", "2.7.0"): 4,
}


def coverage_qubo(coverage, costs):
    """Encode positive costs and at-least-one coverage in KPP's QUBO convention."""
    rows, jobs = coverage.shape
    counts = coverage.sum(axis=1)
    if (counts == 0).any():
        raise ValueError("Each requirement must be covered by at least one candidate job")
    # A satisfied row with k selected jobs has surplus k-1. A row with a
    # single possible job needs no surplus bits.
    widths = [(int(count) - 1).bit_length() for count in counts]
    matrix = np.zeros((rows, jobs + sum(widths)))
    matrix[:, :jobs] = coverage
    column = jobs
    for row, width in enumerate(widths):
        for bit in range(width):
            matrix[row, column] = -(2**bit)
            column += 1

    # Expand P * ||matrix @ x - 1||², dropping only its constant P * rows.
    # KPP takes 0.5 * x.T @ quadratic @ x + linear @ x.
    penalty = int(costs.sum()) + 1
    quadratic = 2 * penalty * (matrix.T @ matrix)
    linear = -2 * penalty * matrix.sum(axis=0)
    linear[:jobs] += costs
    return quadratic, linear


def main():
    """Print feasible selections and compare their costs to the small exact reference."""
    jobs = list(RUNNER_MINUTES)
    costs = np.array(list(RUNNER_MINUTES.values()))
    labels = [{f"Python {py}", f"PyTorch {version}"} for py, version in jobs]
    requirements = sorted(set().union(*labels))
    coverage = np.array([[req in label for label in labels] for req in requirements], dtype=int)
    quadratic, linear = coverage_qubo(coverage, costs)

    # Local search flips one spin at a time. Different initial surplus bits
    # and job selections can lead to different local minima.
    zero = np.zeros(len(linear), dtype=int)
    all_jobs = zero.copy()
    all_jobs[: len(jobs)] = 1
    feasible_costs = []
    for name, initial in (("All-zero start", zero), ("All jobs, zero surplus", all_jobs)):
        state = solve_qubo(quadratic, linear, initial_state=initial, solver="local_search")
        selected = state[: len(jobs)]
        missed = [req for req, hits in zip(requirements, coverage @ selected) if hits == 0]
        if missed:
            print(f"{name}: missing {', '.join(missed)}")
            continue
        cost = int(costs @ selected)
        feasible_costs.append(cost)
        pairs = [
            f"py{py}/torch{version}" for (py, version), include in zip(jobs, selected) if include
        ]
        print(f"{name}: {cost} runner-minutes, {', '.join(pairs)}")

    # Enumerate only actual job subsets, independently of the QUBO encoding.
    exact = min(
        int(costs @ mask)
        for mask in product((0, 1), repeat=len(jobs))
        if np.all(coverage @ mask >= 1)
    )
    print(f"Exact reference ({2 ** len(jobs)} job subsets): {exact} runner-minutes")
    if feasible_costs:
        print(f"Best feasible gap: {min(feasible_costs) - exact} runner-minutes")
    else:
        print("Local search returned no feasible selection")


if __name__ == "__main__":
    main()
