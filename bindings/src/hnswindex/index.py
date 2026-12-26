from __future__ import annotations

from math import log
from threading import Lock
from typing import Self, TypedDict, Unpack

import numpy as np
import numpy.typing as npt

from ._bindings import VectorIndex


class HNSWParameters(TypedDict, total=False):
    """Reusable index settings. Omitted values use the managed library defaults."""

    size: int
    max_edges: int
    max_candidates: int
    remove_max_candidates: int
    min_nn: int
    distribution_rate: float
    seed: int
    allow_removals: bool


_DEFAULTS = HNSWParameters(
    size=65536,
    max_edges=16,
    max_candidates=100,
    remove_max_candidates=100,
    min_nn=5,
    distribution_rate=1 / log(16),
    seed=31337,
    allow_removals=True,
)


class Index:
    """Approximate nearest neighbors using sq_euclid, cosine or ucosine."""

    def __init__(
        self,
        dim: int | None = None,
        metric: str = "sq_euclid",
        *,
        parameters: HNSWParameters | None = None,
        **options: Unpack[HNSWParameters],
    ) -> None:
        self.dim = dim
        self.metric = metric
        self._options = _DEFAULTS.copy()
        if parameters is not None:
            self._options.update(parameters)
        self._options.update(options)
        self._config_lock = Lock()
        self._index: VectorIndex | None = None
        self._closed = False

    @property
    def _native(self) -> VectorIndex:
        if self._index is not None:
            return self._index
        # Concurrent first calls must construct the same index.
        with self._config_lock:
            if self._closed:
                raise RuntimeError("Index is closed")
            if self._index is None:
                self._index = VectorIndex(metric=self.metric, **self._options)
            return self._index

    def _configure(self, **options: Unpack[HNSWParameters]) -> None:
        with self._config_lock:
            if self._closed or self._index is not None:
                raise RuntimeError("Configure the index before its first operation")
            self._options.update(options)

    def set_collection_size(self, init_size: int) -> None:
        self._configure(size=init_size)

    def set_max_edges(self, max_conn: int) -> None:
        self._configure(max_edges=max_conn)

    def set_max_candidates(self, max_candidates: int) -> None:
        self._configure(max_candidates=max_candidates)

    def set_remove_max_candidates(self, rem_max_candidates: int) -> None:
        self._configure(remove_max_candidates=rem_max_candidates)

    def set_distribution_rate(self, dist_rate: float) -> None:
        self._configure(distribution_rate=dist_rate)

    def set_random_seed(self, random_seed: int) -> None:
        self._configure(seed=random_seed)

    def set_min_nn(self, min_nn: int) -> None:
        self._configure(min_nn=min_nn)

    def set_allow_removals(self, allow_removals: bool) -> None:
        self._configure(allow_removals=allow_removals)

    @staticmethod
    def _rows(data: npt.ArrayLike) -> npt.NDArray[np.float32]:
        return np.atleast_2d(
            np.require(data, dtype=np.float32, requirements=["C", "A"])
        )

    def add(self, vecs: npt.ArrayLike) -> npt.NDArray[np.int32]:
        """Copy each vector into the index and return IDs in row order."""
        return self._native.add(self._rows(vecs))

    def remove(self, ids: npt.ArrayLike) -> None:
        """Remove and release distinct active IDs in one batch.

        Do not overlap removal with other operations. A failed batch may have
        removed some IDs.
        """
        values = np.ravel(ids)
        if values.size and not np.issubdtype(values.dtype, np.integer):
            raise TypeError("Expected integer IDs")
        self._native.remove(values)

    def knn_query(
        self, queries: npt.ArrayLike, k: int
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]:
        """Return (ids, distances) of shape (n_queries, k), padded with -1 and NaN."""
        rows = self._rows(queries)
        ids = np.full((len(rows), k), -1, dtype=np.int32)
        distances = np.full(ids.shape, np.nan, dtype=np.float32)
        self._native.batch_knn_query(rows, ids, distances)
        return ids, distances

    def knn_ids(self, query: npt.ArrayLike, k: int) -> npt.NDArray[np.int32]:
        """Return up to k nearest IDs for one query, without padding."""
        return self._native.knn_query(np.asarray(query, dtype=np.float32).ravel(), k)

    def batch_knn_query(self, queries: npt.ArrayLike, k: int) -> npt.NDArray[np.int32]:
        """Return just the ID matrix, padded with -1 for missing neighbors."""
        rows = self._rows(queries)
        ids = np.full((len(rows), k), -1, dtype=np.int32)
        self._native.batch_knn_query(rows, ids, np.empty(0, dtype=np.float32))
        return ids

    def range_query(
        self, queries: npt.ArrayLike, radius: float
    ) -> tuple[list[npt.NDArray[np.int32]], list[npt.NDArray[np.float32]]]:
        """Return lists of ID and distance arrays, one pair per query."""
        rows = self._native.range_query(self._rows(queries), radius)
        ids = [np.fromiter(row, dtype=np.int32, count=len(row)) for row in rows]
        distances = [
            np.fromiter(row.values(), dtype=np.float32, count=len(row)) for row in rows
        ]
        return ids, distances

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        """Wait for active operations and release the index handle."""
        with self._config_lock:
            self._closed = True
            index = self._index
        if index is not None:
            index.close()

    def __enter__(self) -> Self:
        if self.closed:
            raise RuntimeError("Index is closed")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
