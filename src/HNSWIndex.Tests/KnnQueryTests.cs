namespace HNSWIndex.Tests
{
    [TestClass]
    public sealed class KnnQueryTests
    {
        private static HNSWIndex<int, int> CreateIndex()
        {
            var parameters = new HNSWParameters<int> { CollectionSize = 8, MinNN = 5, DistributionRate = 0 };
            var index = new HNSWIndex<int, int>((a, b) => Math.Abs(a - b), parameters);
            foreach (int value in new[] { 10, 30, 20, 40, 50, 60 }) index.Add(value);
            return index;
        }

        [TestMethod]
        [DataRow(1)]
        [DataRow(4)]
        [DataRow(8)]
        public void BuffersMatchOrderedResults(int k)
        {
            var index = CreateIndex();
            var expected = index.KnnQuery(35, k);
            Span<int> ids = stackalloc int[k];
            Span<int> distances = stackalloc int[k + 1];
            ids.Fill(-1);
            distances.Fill(-1);

            int count = index.KnnQuery(35, ids, distances);

            Assert.AreEqual(expected.Count, count);
            for (int i = 0; i < count; i++)
            {
                Assert.AreEqual(expected[i].Id, ids[i]);
                Assert.AreEqual(expected[i].Distance, distances[i]);
            }
            for (int i = count; i < ids.Length; i++) Assert.AreEqual(-1, ids[i]);
            for (int i = count; i < distances.Length; i++) Assert.AreEqual(-1, distances[i]);
        }

        [TestMethod]
        public void FilteredIdsLeaveUnusedSlotsUntouched()
        {
            var index = CreateIndex();
            int[] ids = [-1, -1, -1];
            int count = index.KnnQuery(10, ids, filterFnc: value => value >= 50);

            Assert.AreEqual(2, count);
            CollectionAssert.AreEqual(new[] { 4, 5, -1 }, ids);
        }

        [TestMethod]
        public void EmptyQueriesLeaveBuffersUntouched()
        {
            var index = new HNSWIndex<int, int>((a, b) => Math.Abs(a - b));
            int[] ids = [-1];
            int[] distances = [-1];
            Assert.AreEqual(0, index.KnnQuery(1, ids, distances));

            index.Add(1);
            Assert.AreEqual(0, index.KnnQuery(1, Span<int>.Empty, distances));
            Assert.AreEqual(0, index.KnnQuery(1, ids, distances, _ => false));
            Assert.AreEqual(-1, ids[0]);
            Assert.AreEqual(-1, distances[0]);
        }

        [TestMethod]
        public void ShortDistanceBufferIsRejectedBeforeWriting()
        {
            var index = CreateIndex();
            int[] ids = [-1, -1];
            int[] distances = [-1];

            Assert.ThrowsExactly<ArgumentException>(() => index.KnnQuery(10, ids, distances));
            CollectionAssert.AreEqual(new[] { -1, -1 }, ids);
            Assert.AreEqual(-1, distances[0]);
        }

        [TestMethod]
        public void ParallelQueriesWriteOnlyTheirOwnRows()
        {
            var index = CreateIndex();
            const int count = 512;
            int[] ids = new int[count];
            int[] distances = new int[count];

            var testCases = (
                from item in new[] { 10, 20, 30, 40, 50, 60 }
                from distance in new[] { 0, 1, 2, 3, 4 }
                select (Query: item + distance, ExpectedItem: item, ExpectedDistance: distance)
            ).ToArray();

            Parallel.For(0, count, i =>
            {
                var testCase = testCases[i % testCases.Length];
                Assert.AreEqual(1, index.KnnQuery(testCase.Query, ids.AsSpan(i, 1), distances.AsSpan(i, 1)));
            });

            for (int i = 0; i < count; i++)
            {
                var testCase = testCases[i % testCases.Length];

                Assert.AreEqual(testCase.ExpectedItem, index.Data.Items[ids[i]]);
                Assert.AreEqual(testCase.ExpectedDistance, distances[i]);
            }
        }
    }
}
