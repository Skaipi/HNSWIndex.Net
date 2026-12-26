namespace HNSWIndex.Tests
{
    using HNSWIndex;
    using ProtoBuf;

    [TestClass]
    public sealed class GraphSerializationTests
    {
        private List<float[]>? vectors;

        [TestInitialize]
        public void TestInitialize()
        {
            vectors = Utils.RandomVectors(128, 2_000);
        }

        private static HNSWIndex<int, int> RoundTrip(HNSWIndex<int, int> index)
        {
            string path = Path.GetTempFileName();
            try
            {
                index.Serialize(path);
                return HNSWIndex<int, int>.Deserialize((a, b) => Math.Abs(a - b), path);
            }
            finally { File.Delete(path); }
        }

        [TestMethod]
        public void ReloadPreservesZeroEntryPointAndDisabledRemovals()
        {
            var parameters = new HNSWParameters<int>
            {
                CollectionSize = 8,
                RandomSeed = 0,
                DistributionRate = 0,
                AllowRemovals = false
            };
            var index = new HNSWIndex<int, int>((a, b) => Math.Abs(a - b), parameters);

            index.Add(12);
            var loaded = RoundTrip(index);

            Assert.AreEqual(0, loaded.KnnQuery(12, 1).Single().Id);
            Assert.AreEqual(1, loaded.Add(13));
            Assert.AreEqual(0, loaded.GetInfo().Layers.Single().MaxInEdges);
            Assert.ThrowsExactly<InvalidOperationException>(() => loaded.Remove(0));
        }

        [TestMethod]
        public void ReloadRestoresSparseSlotsAndFreeStack()
        {
            var parameters = new HNSWParameters<int> { CollectionSize = 8, DistributionRate = 0 };
            var index = new HNSWIndex<int, int>((a, b) => Math.Abs(a - b), parameters);
            for (int i = 0; i < 5; i++) index.Add(10 + i);

            index.Remove(1);
            index.ReleaseItem(1);
            index.Remove(3);

            var snapshot = new GraphDataSnapshot<int, int>(index.Data);
            CollectionAssert.AreEqual(index.Ids(), snapshot.Nodes.Select(n => n.Id).ToArray());
            CollectionAssert.AreEqual(index.Items(), snapshot.Items.Select(i => i.Values).ToArray());

            var loaded = RoundTrip(index);
            CollectionAssert.AreEqual(index.Ids(), loaded.Ids());
            CollectionAssert.AreEqual(index.Items(), loaded.Items());

            Assert.IsNull(loaded.Data.Nodes[1]);
            Assert.IsNull(loaded.Data.Nodes[3]);
            Assert.AreEqual(0, loaded.Data.Items[3]);

            loaded.ReleaseItems(new int[] { 1, 3 }, _ => Assert.Fail("Removed items must not survive reload."));

            Assert.AreEqual(13, index.Data.Items[3]);
            Assert.AreEqual(4, loaded.KnnQuery(14, 1).Single().Id);

            Assert.AreEqual(3, loaded.Add(23));
            Assert.AreEqual(1, loaded.Add(21));
            Assert.AreEqual(5, loaded.Add(25));
            Assert.AreEqual(6, loaded.Count);
        }

        [TestMethod]
        [DataRow(true)]
        [DataRow(false)]
        public void ReloadEmptyIndexCanReuseRemovedSlots(bool releaseBeforeSaving)
        {
            var index = new HNSWIndex<int, int>((a, b) => Math.Abs(a - b),
                new HNSWParameters<int> { CollectionSize = 0 });
            index = RoundTrip(index);

            int id = index.Add(8);
            index.Remove(id);

            if (releaseBeforeSaving) index.ReleaseItem(id);
            var loaded = RoundTrip(index);

            Assert.AreEqual(0, loaded.Count);
            Assert.AreEqual(-1, loaded.Data.EntryPointId);
            Assert.IsNull(loaded.Data.Nodes[id]);
            Assert.AreEqual(0, loaded.Data.Items[id]);
            Assert.AreEqual(id, loaded.Add(9));
            Assert.AreEqual(9, loaded.KnnQuery(9, 1).Single().Label);
        }

        [TestMethod]
        public void ReloadPreservesItemOrderAfterReusingSlotsAtCapacity()
        {
            var parameters = new HNSWParameters<int> { CollectionSize = 4, DistributionRate = 0 };
            var index = new HNSWIndex<int, int>((a, b) => Math.Abs(a - b), parameters);
            for (int i = 0; i < 4; i++) index.Add(10 + i);

            index.Remove(1);
            Assert.AreEqual(1, index.Add(21));

            var loaded = RoundTrip(index);

            CollectionAssert.AreEqual(index.Ids(), loaded.Ids());
            CollectionAssert.AreEqual(index.Items(), loaded.Items());

            Assert.AreEqual(21, loaded.Data.Items[1]);
            Assert.AreEqual(13, loaded.Data.Items[3]);
            Assert.AreEqual(4, loaded.Add(24));
        }

        [TestMethod]
        public void EncodeDecodeTest()
        {
            Assert.IsNotNull(vectors);

            var path = Path.Combine(Path.GetTempPath(), Path.GetRandomFileName());
            var index = new HNSWIndex<float[], float>(Metrics.SquaredEuclideanMetric.Compute);

            for (int i = 0; i < vectors.Count; i++)
                index.Add(vectors[i]);

            try
            {
                index.Serialize(path);
                var decodedIndex = HNSWIndex<float[], float>.Deserialize(Metrics.SquaredEuclideanMetric.Compute, path);

                for (int i = 0; i < vectors.Count; i++)
                {
                    var originalResults = index.KnnQuery(vectors[i], 5);
                    var decodeResults = decodedIndex.KnnQuery(vectors[i], 5);
                    for (int j = 0; j < originalResults.Count; j++)
                    {
                        Assert.AreEqual(originalResults[j].Id, decodeResults[j].Id);
                        Assert.IsTrue(originalResults[j].Label.SequenceEqual(decodeResults[j].Label));
                        Assert.AreEqual(originalResults[j].Distance, decodeResults[j].Distance);
                    }
                }
            }
            finally
            {
                if (File.Exists(path)) File.Delete(path);
            }
        }
    }
}
