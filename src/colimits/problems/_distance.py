"""Distance handling shared by the routing domains.

A dense distance matrix is the fastest option and the one every published TSP
implementation assumes, but it costs 8n^2 bytes. At n = 20000 that is 3.2 GB,
which is precisely the regime this study needs to reach in order to say anything
about where the algorithms stop working.

So the matrix is built when it is affordable and computed on the fly when it is
not. The switch is invisible to callers: every operator and objective goes
through the same ``d(i, j)`` and ``d_vec`` interface either way, and the only
observable difference is speed.
"""

from __future__ import annotations

import numpy as np

__all__ = ["Distances", "MATRIX_LIMIT"]

MATRIX_LIMIT = 4000
"""Largest instance for which a dense matrix is materialised (~128 MB)."""


class Distances:
    """Euclidean distances over a set of 2-D points."""

    __slots__ = ("coords", "n", "matrix", "_x", "_y")

    def __init__(self, coords: np.ndarray, force_matrix: bool | None = None) -> None:
        self.coords = np.asarray(coords, dtype=np.float64)
        self.n = int(self.coords.shape[0])
        self._x = np.ascontiguousarray(self.coords[:, 0])
        self._y = np.ascontiguousarray(self.coords[:, 1])
        build = self.n <= MATRIX_LIMIT if force_matrix is None else force_matrix
        self.matrix = self._build_matrix() if build else None

    def _build_matrix(self) -> np.ndarray:
        dx = self._x[:, None] - self._x[None, :]
        dy = self._y[:, None] - self._y[None, :]
        return np.sqrt(dx * dx + dy * dy)

    def d(self, i: int, j: int) -> float:
        if self.matrix is not None:
            return float(self.matrix[i, j])
        dx = self._x[i] - self._x[j]
        dy = self._y[i] - self._y[j]
        return float(np.sqrt(dx * dx + dy * dy))

    def d_vec(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Element-wise distances between two index arrays."""
        if self.matrix is not None:
            return self.matrix[a, b]
        dx = self._x[a] - self._x[b]
        dy = self._y[a] - self._y[b]
        return np.sqrt(dx * dx + dy * dy)

    def tour_length(self, perm: np.ndarray) -> float:
        """Closed-tour length of a permutation of all points."""
        nxt = np.roll(perm, -1)
        return float(self.d_vec(perm, nxt).sum())

    def path_length_with_depot(self, route: list[int], depot: int = 0) -> float:
        """Length of ``depot -> route -> depot``."""
        if not route:
            return 0.0
        arr = np.asarray(route, dtype=np.int64)
        total = self.d(depot, int(arr[0])) + self.d(int(arr[-1]), depot)
        if arr.size > 1:
            total += float(self.d_vec(arr[:-1], arr[1:]).sum())
        return total

    def nearest_neighbours(self, k: int) -> np.ndarray:
        """``k`` nearest neighbours of every point, used for Shaw removal.

        Computed in blocks so that the peak memory stays bounded even when the
        full matrix was declined.
        """
        k = min(k, self.n - 1)
        out = np.empty((self.n, k), dtype=np.int32)
        block = max(1, min(self.n, 2_000_000 // max(1, self.n)))
        for start in range(0, self.n, block):
            stop = min(self.n, start + block)
            dx = self._x[start:stop, None] - self._x[None, :]
            dy = self._y[start:stop, None] - self._y[None, :]
            dist = dx * dx + dy * dy
            for r in range(stop - start):
                dist[r, start + r] = np.inf
            out[start:stop] = np.argpartition(dist, k, axis=1)[:, :k]
        return out
