namespace HNSWIndex.Tests
{
    using HNSWIndex;

    [TestClass]
    public sealed class VisitedListTests
    {
        [TestMethod]
        [DataRow(0)]
        [DataRow(1)]
        public void GrowingTheListPreservesEarlierVisits(int initialCapacity)
        {
            var pool = new VisitedListPool(1, initialCapacity);
            using var visited = pool.GetFreeVisitedList();

            Assert.IsTrue(visited.Add(0));
            Assert.IsTrue(visited.Add(4));
            Assert.IsFalse(visited.Add(0));
            Assert.IsFalse(visited.Add(4));
        }

        [TestMethod]
        public void ReusingTheListStartsANewSearch()
        {
            var pool = new VisitedListPool(1, 1);
            using (var first = pool.GetFreeVisitedList())
            {
                Assert.IsTrue(first.Add(0));
                Assert.IsFalse(first.Add(0));
            }

            using var second = pool.GetFreeVisitedList();
            Assert.IsTrue(second.Add(0));
            Assert.IsFalse(second.Add(0));
        }
    }
}
