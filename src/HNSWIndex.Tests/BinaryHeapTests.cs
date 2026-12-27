namespace HNSWIndex.Tests
{
    using HNSWIndex;

    [TestClass]
    public sealed class BinaryHeapTests
    {
        [TestMethod]
        public void GrowingHeapPreservesAllCandidates()
        {
            using var heap = new BinaryHeap<NodeDistance<int>, DistanceComparer<int>>(0);
            for (int i = 0; i < 257; i++) heap.Push(new NodeDistance<int>(i, i));

            for (int i = 256; i >= 0; i--) Assert.AreEqual(i, heap.Pop().Id);
            Assert.AreEqual(0, heap.Count);
        }

        [TestMethod]
        public void HeapifyUsesOnlyTheSuppliedItems()
        {
            NodeDistance<int>[] items = [new(1, 1), new(3, 3), new(2, 2)];
            using var heap = new BinaryHeap<NodeDistance<int>, DistanceComparer<int>>(items);

            Assert.AreEqual(items.Length, heap.Count);
            Assert.AreEqual(3, heap.Pop().Id);
            Assert.AreEqual(2, heap.Pop().Id);
            Assert.AreEqual(1, heap.Pop().Id);
        }

        [TestMethod]
        public void LaterSearchDoesNotOverwritePreviousResults()
        {
            var parameters = new HNSWParameters<int> { CollectionSize = 1, DistributionRate = 0 };
            var index = new HNSWIndex<int, int>((a, b) => Math.Abs(a - b), parameters);
            int entry = index.Add(10);
            var navigator = new GraphNavigator<int, int>(index.Data);

            var first = navigator.SearchLayerQuery(entry, 0, 1, 12);
            var second = navigator.SearchLayerQuery(entry, 0, 1, 15);

            Assert.AreEqual(2, first[0].Dist);
            Assert.AreEqual(5, second[0].Dist);
        }
    }
}
