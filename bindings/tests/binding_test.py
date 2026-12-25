import weakref

import numpy as np

from hnswindex import HNSWParameters, Index


def test_parameter_overrides_leave_shared_settings_unchanged():
    settings = HNSWParameters(size=1, allow_removals=False)
    with Index(parameters=settings, allow_removals=True) as index:
        index.remove(index.add([1, 0]))
        assert index.knn_ids([1, 0], 1).size == 0
    assert settings["allow_removals"] is False


def test_only_batch_queries_pad_missing_neighbors():
    with Index(size=2) as index:
        first, second = index.add([[0, 0], [1, 0]])
        query = [1, 0]
        ids, distances = index.knn_query(query, 3)
        np.testing.assert_array_equal(ids, [[second, first, -1]])
        np.testing.assert_array_equal(distances, [[0, 1, np.nan]])
        np.testing.assert_array_equal(index.batch_knn_query(query, 3), ids)
        np.testing.assert_array_equal(index.knn_ids(query, 3), [second, first])


def test_remove_releases_batch_after_its_last_row():
    with Index(size=2) as index:
        rows = np.eye(2, dtype=np.float32)
        batch = weakref.ref(rows)
        first, last = index.add(rows)
        del rows

        index.remove([first])
        assert batch() is not None
        np.testing.assert_array_equal(index.knn_ids([0, 1], 1), [last])
        index.remove([last])
        assert batch() is None
