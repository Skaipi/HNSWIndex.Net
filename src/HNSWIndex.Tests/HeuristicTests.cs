namespace HNSWIndex.Tests
{
    using HNSWIndex;
    using ProtoBuf;

    [TestClass]
    public sealed class HeuristicTests
    {
        [TestMethod]
        [DataRow(0, 4)] // Closest, excludes two neighbors.
        [DataRow(2, 1)] // Excluded by an earlier neighbor.
        [DataRow(4, 4)] // Equal separation is acceptable.
        [DataRow(6, 9)] // Displaces the farthest neighbor.
        [DataRow(8, 9)] // Beyond the capacity of the list.
        public void InsertionOnlyComparesPairsWithTheNewNeighbor(int distance, int separation)
        {
            int maxEdges = 4;
            NodeDistance<int>[] candidates = [new(1, 1), new(2, 3), new(3, 5), new(4, 7), new(5, distance)];
            int Distance(int a, int b) => a == 5 || b == 5 ? separation : 10;

            var expected = Heuristic<int>.RelativeNeighborPruning(candidates.ToArray(), Distance, maxEdges);
            var actual = Heuristic<int>.PruneAfterInsertion(candidates, (a, b) =>
            {
                Assert.IsTrue(a == 5 || b == 5);
                return Distance(a, b);
            });

            CollectionAssert.AreEqual(expected.ToArray(), actual.ToArray());
            Assert.AreEqual(actual.Count, actual.PrunedCount);
        }

        [TestMethod]
        public void OnlyAppendsPreserveThePrunedPrefix()
        {
            int fittedMaxEdges = 3;
            NodeDistance<int>[] candidates = [new(1, 1), new(2, 2)];
            var unpruned = Heuristic<int>.RelativeNeighborPruning(candidates, (a, b) => 3, fittedMaxEdges);
            Assert.AreEqual(0, unpruned.PrunedCount);

            int overflowedMaxEdges = 2;
            var edges = Heuristic<int>.RelativeNeighborPruning(candidates, (a, b) => 3, overflowedMaxEdges);
            edges.Add(3);
            Assert.AreEqual(2, edges.PrunedCount);
            Assert.AreEqual(0, Serializer.DeepClone(edges).PrunedCount);

            edges.Remove(1);
            Assert.AreEqual(0, edges.PrunedCount);

            var writable = Heuristic<int>.RelativeNeighborPruning(candidates, (a, b) => 3, overflowedMaxEdges);
            writable.AsWritableSpan()[0] = 4;
            Assert.AreEqual(0, writable.PrunedCount);
        }
    }
}
