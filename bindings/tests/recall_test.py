import numpy as np
from hnswindex import Index

DIM = 128


def test_default_recall():
    vectors = np.random.rand(2_000, DIM)
    index = Index(DIM)

    ids = index.add(vectors)
    result_ids = index.knn_query(vectors, 1)[0][:, 0]
    recall = (ids == result_ids).sum() / len(ids)

    assert recall > 0.85


def test_removal():
    vectors = np.random.rand(2_000, DIM)
    index = Index(DIM)

    ids = index.add(vectors)
    result_ids = index.knn_query(vectors, 1)[0][:, 0]
    add_recall = (ids == result_ids).sum() / len(ids)

    remove_ids = ids[:1000]
    remain_ids = ids[1000:]
    remain_vectors = vectors[1000:]

    index.remove(remove_ids)
    result_ids = index.knn_query(remain_vectors, 1)[0][:, 0]
    remove_recall = (remain_ids == result_ids).sum() / len(remain_ids)

    assert abs(remove_recall - add_recall) < 0.02


def test_resize():
    vectors = np.random.rand(2_000, DIM)
    index = Index(DIM)
    index.set_collection_size(100)

    ids = index.add(vectors)
    result_ids = index.knn_query(vectors, 1)[0][:, 0]
    recall = (ids == result_ids).sum() / len(ids)

    assert recall > 0.85


def test_range_query():
    with Index(size=3) as index:
        ids = index.add([[0, 0], [1, 0], [2, 0]])
        matches, distances = index.range_query([[0, 0], [10, 0]], 1.0)
        np.testing.assert_array_equal(matches[0], ids[:2])
        np.testing.assert_array_equal(distances[0], [0, 1])
        assert matches[1].size == distances[1].size == 0
