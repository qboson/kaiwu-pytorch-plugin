"""Exact substitution of fixed binary variables before conversion to Ising."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReducedQubo:
    """Terms for the remaining variables, in original index order.

    Add ``offset`` to the reduced objective to recover the original value.
    """

    quadratic: np.ndarray
    linear: np.ndarray
    offset: float
    free: np.ndarray
    _template: np.ndarray

    def expand(self, solutions: np.ndarray) -> np.ndarray:
        """Restore fixed bits in one solution or a batch along its last axis."""
        bits = np.asarray(solutions)
        if not bits.ndim or bits.shape[-1] != self.free.size:
            raise ValueError("Expected one bit per free variable")
        if np.iscomplexobj(bits) or not np.all((bits == 0) | (bits == 1)):
            raise ValueError("Expected binary solutions")
        full = np.broadcast_to(self._template, bits.shape[:-1] + self._template.shape).copy()
        full[..., self.free] = bits
        return full


def reduce_qubo(quadratic_matrix, linear_vector, assignments) -> ReducedQubo:
    """Substitute prescribed bits into 0.5 xᵀ Q x + cᵀ x without penalty terms.

    Args:
        quadratic_matrix: Finite square matrix Q, possibly asymmetric.
        linear_vector: Finite coefficient vector c.
        assignments: One entry per variable, -1 for free or 0/1 for fixed.

    For example, ``plan = reduce_qubo(q, c, [1, -1, 0, -1])`` leaves
    variables 1 and 3. Pass ``plan.quadratic``, ``plan.linear`` and
    ``initial[plan.free]`` to ``solve_qubo``, then call ``plan.expand(bits)``.
    If all bits are fixed, use ``plan.expand([])`` without calling a solver.
    """
    if np.iscomplexobj(quadratic_matrix) or np.iscomplexobj(linear_vector):
        raise ValueError("QUBO coefficients must be real")
    matrix = np.asarray(quadratic_matrix, dtype=float)
    linear = np.asarray(linear_vector, dtype=float)
    bits = np.asarray(assignments)
    if linear.ndim != 1 or matrix.shape != (linear.size, linear.size):
        raise ValueError("Expected a square matrix and matching vector")
    if not np.isfinite(matrix).all() or not np.isfinite(linear).all():
        raise ValueError("Expected finite QUBO coefficients")
    if bits.shape != linear.shape or np.iscomplexobj(bits) or not np.isin(bits, [-1, 0, 1]).all():
        raise ValueError("Expected one -1, 0 or 1 per variable")

    free = np.flatnonzero(bits == -1)
    # Fixed zeroes have no contribution. Fixed ones contribute both cross blocks.
    ones = np.flatnonzero(bits == 1)
    reduced = linear[free]
    with np.errstate(over="raise", invalid="raise"):
        reduced += (0.5 * matrix[np.ix_(free, ones)]).sum(axis=1)
        reduced += (0.5 * matrix[np.ix_(ones, free)]).sum(axis=0)
        offset = linear[ones].sum() + (0.5 * matrix[np.ix_(ones, ones)]).sum()
    return ReducedQubo(matrix[np.ix_(free, free)], reduced, float(offset), free, bits.astype(int))
