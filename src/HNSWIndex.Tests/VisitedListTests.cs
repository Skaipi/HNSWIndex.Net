namespace HNSWIndex.Tests
{
    using HNSWIndex;

    [TestClass]
    public sealed class VisitedListTests
    {
        [TestMethod]
        [DataRow(0)]
        [DataRow(1)]
        [DataRow(17)]
        public void GrowingTheListPreservesEarlierVisits(int initialCapacity)
        {
            var pool = new VisitedListPool(1, initialCapacity);
            using var visited = pool.GetFreeVisitedList();

            int[] ids = [0, 4, 15, 16, 17, 31, 32];
            foreach (int id in ids) Assert.IsTrue(visited.Add(id));
            foreach (int id in ids) Assert.IsFalse(visited.Add(id));
        }

        [TestMethod]
        public void ReusingTheListStartsANewSearch()
        {
            var pool = new VisitedListPool(1, 16);
            using (var first = pool.GetFreeVisitedList())
            {
                Assert.IsTrue(first.Add(0));
                Assert.IsFalse(first.Add(0));
                Assert.IsTrue(first.Add(15));
            }

            using var second = pool.GetFreeVisitedList();
            Assert.IsTrue(second.Add(0));
            Assert.IsTrue(second.Add(15));
            Assert.IsFalse(second.Add(0));
        }
    }
}
