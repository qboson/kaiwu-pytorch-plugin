"""Solve independent blocks of an Ising optimization problem separately."""

import numpy as np


def _connected_components(couplings):
    """Yield sorted spin indices connected by nonzero off-diagonal couplings."""
    unseen = set(range(len(couplings)))
    for seed in range(len(couplings)):
        if seed not in unseen:
            continue
        unseen.remove(seed)
        pending, group = [seed], []
        while pending:
            spin = pending.pop()
            group.append(spin)
            neighbors = unseen.intersection(np.flatnonzero(couplings[spin]))
            unseen.difference_update(neighbors)
            pending.extend(neighbors)
        yield sorted(group)


class ComponentwiseIsingSolver:  # pylint: disable=too-few-public-methods
    """Compose the best returned candidates from independent Ising components.

    Args:
        sampler: A solver with a ``solve(matrix)`` method returning a spin row
            or a pool of rows in the {-1, +1} convention.
        reference_spin: Interpret the final spin as the auxiliary spin used to
            encode linear fields. Each block then gets its own auxiliary spin.

    The adapter minimizes ``-s.T @ J @ s``. With an exact backend, the
    assembled result is a global optimum. The single returned row represents
    an optimization result and is unsuitable for estimating sample statistics.
    """

    def __init__(self, sampler, *, reference_spin=False):
        self.sampler = sampler
        self.reference_spin = reference_spin

    def _solve_block(self, block):
        # The diagonal contributes the same constant for all spin assignments.
        np.fill_diagonal(block, 0.0)
        candidates = np.atleast_2d(np.asarray(self.sampler.solve(block.copy())))
        if (candidates.ndim != 2 or candidates.shape[0] == 0
                or candidates.shape[1] != len(block) or np.iscomplexobj(candidates)
                or not np.isin(candidates, [-1, 1]).all()):
            raise ValueError(
                f"sampler must return one or more +/-1 spin rows of length {len(block)}"
            )
        candidates = candidates.astype(np.float64, copy=False)
        scaled = block / np.abs(block).max()
        scores = np.einsum("bi,ij,bj->b", candidates, scaled, candidates)
        winner = candidates[int(np.argmax(scores))]
        if self.reference_spin:
            return winner[:-1] * winner[-1]
        return winner

    def solve(self, ising_matrix):
        """Return one row of spins for a finite, symmetric Ising matrix."""
        matrix = np.asarray(ising_matrix)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.size == 0:
            raise ValueError("Ising matrix must be a nonempty square matrix")
        if np.iscomplexobj(matrix):
            raise ValueError("Ising matrix must be real")
        matrix = matrix.astype(np.float64, copy=False)
        if not np.isfinite(matrix).all() or not np.array_equal(matrix, matrix.T):
            raise ValueError("Ising matrix must be finite and symmetric")
        result = np.ones(len(matrix), dtype=np.float64)
        couplings = matrix[:-1, :-1] if self.reference_spin else matrix
        for group in _connected_components(couplings):
            if len(group) == 1:
                index = group[0]
                if self.reference_spin and matrix[index, -1] < 0:
                    result[index] = -1
                continue
            indices = [*group, len(matrix) - 1] if self.reference_spin else group
            result[group] = self._solve_block(matrix[np.ix_(indices, indices)])
        return result[None, :]
