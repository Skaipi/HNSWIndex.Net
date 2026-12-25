"""Check that the installed wheel can build, query and update an index."""

from hnswindex import Index


if __name__ == "__main__":
    with Index(size=2) as index:
        first, second = index.add([[0, 0], [1, 0]])
        assert index.knn_ids([0, 0], 1).item() == first
        index.remove([first])
        assert index.knn_ids([0, 0], 1).item() == second
    print("HNSWIndex smoke test passed")
