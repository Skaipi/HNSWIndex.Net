using System.Buffers;
using HNSWIndex.Metrics;
using SharpBind;

namespace HNSWIndex.Python
{
    /// <summary>Nearest-neighbor index over shared float32 vectors.</summary>
    [PythonExport(ConcurrentCalls = true)]
    public sealed unsafe class VectorIndex : IDisposable
    {
        private readonly HNSWIndex<Vector, float> index;
        private readonly HashSet<Storage> buffers = new();
        private int dimension;

        /// <summary>Create an index with the requested metric and graph parameters.</summary>
        /// <param name="metric">Squared Euclidean (sq_euclid), cosine, or cosine on unit vectors (ucosine).</param>
        /// <param name="size">Initial capacity.</param>
        /// <param name="maxEdges">Maximum outgoing edges above the base layer.</param>
        /// <param name="maxCandidates">Insertion candidate limit.</param>
        /// <param name="removeMaxCandidates">Removal candidate limit.</param>
        /// <param name="minNN">Minimum number of search candidates.</param>
        /// <param name="distributionRate">Exponential rate for assigning node layers.</param>
        /// <param name="seed">Random seed.</param>
        /// <param name="allowRemovals">Maintain incoming edges for removal.</param>
        [PythonExport]
        public VectorIndex(string metric, int size, int maxEdges, int maxCandidates, int removeMaxCandidates,
            int minNN, double distributionRate, int seed, bool allowRemovals)
            : this(new HNSWParameters<float>
            {
                CollectionSize = size,
                MaxEdges = maxEdges,
                MaxCandidates = maxCandidates,
                RemoveMaxCandidates = removeMaxCandidates,
                MinNN = minNN,
                DistributionRate = distributionRate,
                RandomSeed = seed,
                AllowRemovals = allowRemovals
            }, metric)
        { }

        /// <summary>Create an index from the managed graph parameters.</summary>
        public VectorIndex(HNSWParameters<float> parameters, string metric = "sq_euclid")
        {
            Func<Vector, Vector, float> distance = metric switch
            {
                "sq_euclid" => (a, b) => SquaredEuclideanMetric.Compute(a.Span, b.Span),
                "cosine" => (a, b) => CosineMetric.Compute(a.Span, b.Span),
                "ucosine" => (a, b) => CosineMetric.UnitCompute(a.Span, b.Span),
                _ => throw new ArgumentException($"Unsupported distance metric: {metric}", nameof(metric))
            };
            index = new HNSWIndex<Vector, float>(distance, parameters);
        }

        // Only inserted rows outlive the call. A SharpBind pin retains the whole
        // buffer, so releasing the last row returns it to its original owner.
        private sealed class Storage(Tensor<float> items, int count) : IDisposable
        {
            private MemoryHandle pin = items.Memory.Pin();
            private int remaining = count;

            internal float* Data => (float*)pin.Pointer;

            internal bool ReleaseRow() => Interlocked.Decrement(ref remaining) == 0;

            public void Dispose() => pin.Dispose();
        }

        private readonly struct Vector(float* data, int length, Storage? owner = null)
        {
            internal ReadOnlySpan<float> Span => new(data, length);
            internal Storage? Owner => owner;
        }

        private static (int Count, int Width) MatrixShape(ReadOnlySpan<long> shape)
        {
            if (shape.Length != 2) throw new ArgumentException("Expected a matrix of row vectors.");
            return (checked((int)shape[0]), checked((int)shape[1]));
        }

        private static List<Vector> Rows(float* data, ReadOnlySpan<long> shape)
        {
            var (count, width) = MatrixShape(shape);
            var rows = new List<Vector>(count);
            for (int i = 0; i < count; i++) rows.Add(new Vector(data + i * width, width));
            return rows;
        }

        /// <summary>Insert a contiguous matrix without copying its elements.</summary>
        /// <param name="items">Float32 row vectors. Keep the underlying storage unchanged while indexed.</param>
        /// <returns>Item identifiers in input order.</returns>
        [PythonExport]
        public int[] Add(Tensor<float> items)
        {
            var (count, width) = MatrixShape(items.Shape);
            if (count == 0) return [];

            // Concurrent first batches must agree on width before any row is linked.
            Storage storage;
            lock (buffers)
            {
                if (buffers.Count != 0 && width != dimension)
                    throw new InvalidOperationException("Vectors must have the same dimension.");
                storage = new Storage(items, count);
                buffers.Add(storage);
                dimension = width;
            }

            var ids = new int[count];
            Parallel.For(0, count, i =>
                ids[i] = index.Add(new Vector(storage.Data + i * width, width, storage)));
            return ids;
        }

        /// <summary>Remove items and release their storage.</summary>
        /// <param name="ids">Distinct active identifiers.</param>
        [PythonExport]
        public void Remove(ReadOnlyTensorView<int> ids)
        {
            var indexes = ids.AsSpan();
            int before = index.Count;
            index.Remove(indexes);

            // Deduplicate input
            if (before - index.Count != indexes.Length)
                indexes = indexes.ToArray().Distinct().ToArray();
            index.ReleaseItems(indexes, ReleaseRow);
        }

        private void ReleaseRow(Vector vector)
        {
            var storage = vector.Owner!;
            if (!storage.ReleaseRow()) return;
            lock (buffers) buffers.Remove(storage);
            storage.Dispose();
        }

        /// <summary>Find up to k nearest identifiers for one vector.</summary>
        /// <param name="query">Contiguous float32 vector.</param>
        /// <param name="k">Number of neighbors.</param>
        /// <returns>Identifiers in distance order.</returns>
        [PythonExport]
        public int[] KnnQuery(ReadOnlyTensorView<float> query, int k)
        {
            var values = query.AsSpan();
            fixed (float* data = values)
                return index.KnnQuery(new Vector(data, values.Length), k).Select(item => item.Id).ToArray();
        }

        /// <summary>Search a matrix in parallel, writing results into the provided arrays.</summary>
        /// <param name="queries">Contiguous float32 row vectors.</param>
        /// <param name="ids">Output identifier matrix with k columns.</param>
        /// <param name="distances">Matching distance matrix, or an empty array for identifiers only.</param>
        [PythonExport]
        public void BatchKnnQuery(ReadOnlyTensorView<float> queries, TensorView<int> ids, TensorView<float> distances)
        {
            int k = checked((int)ids.Shape[1]);
            var labels = ids.AsSpan();
            var scores = distances.AsSpan();
            fixed (float* data = queries.AsSpan())
            {
                var results = index.BatchKnnQuery(Rows(data, queries.Shape), k);
                for (int i = 0; i < results.Length; i++)
                {
                    var row = results[i];
                    for (int j = 0; j < row.Count; j++)
                    {
                        labels[i * k + j] = row[j].Id;
                        if (!scores.IsEmpty) scores[i * k + j] = row[j].Distance;
                    }
                }
            }
        }

        /// <summary>Find neighbors within the requested distance.</summary>
        /// <param name="queries">Contiguous float32 row vectors.</param>
        /// <param name="radius">Inclusive distance threshold.</param>
        /// <returns>One mapping of identifiers to distances per query.</returns>
        [PythonExport]
        public IReadOnlyList<Dictionary<int, float>> RangeQuery(ReadOnlyTensorView<float> queries, float radius)
        {
            fixed (float* data = queries.AsSpan())
            {
                var results = index.BatchRangeQuery(Rows(data, queries.Shape), radius);
                return results.Select(row => row.ToDictionary(item => item.Id, item => item.Distance)).ToArray();
            }
        }

        /// <summary>Release the buffers still held by the index.</summary>
        public void Dispose()
        {
            foreach (var storage in buffers) storage.Dispose();
            buffers.Clear();
        }
    }
}
