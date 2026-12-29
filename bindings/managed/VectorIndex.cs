using System.Runtime.InteropServices;
using HNSWIndex.Metrics;
using SharpBind;

namespace HNSWIndex.Python
{
    /// <summary>Nearest-neighbor index that owns a copy of each float32 vector.</summary>
    [PythonExport(ConcurrentCalls = true)]
    public sealed class VectorIndex
    {
        private readonly HNSWIndex<float[], float> index;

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
            index = new HNSWIndex<float[], float>(metric switch
            {
                "sq_euclid" => SquaredEuclideanMetric.Compute,
                "cosine" => CosineMetric.Compute,
                "ucosine" => CosineMetric.UnitCompute,
                _ => throw new ArgumentException($"Unsupported distance metric: {metric}", nameof(metric))
            }, parameters);
        }

        private static (int Count, int Width) MatrixShape(ReadOnlyTensorView<float> matrix)
        {
            if (matrix.Shape.Length != 2) throw new ArgumentException("Expected a matrix of row vectors.");
            return (checked((int)matrix.Shape[0]), checked((int)matrix.Shape[1]));
        }

        private static List<float[]> CopyRows(ReadOnlyTensorView<float> matrix)
        {
            var (count, width) = MatrixShape(matrix);
            var data = matrix.AsSpan();
            var rows = new List<float[]>(count);
            for (int i = 0; i < count; i++)
                rows.Add(data.Slice(i * width, width).ToArray());
            return rows;
        }

        /// <summary>Copy each row into independent index storage.</summary>
        /// <param name="items">Contiguous float32 matrix with the same vector width as previous batches.</param>
        /// <returns>Item identifiers in input order.</returns>
        [PythonExport]
        public int[] Add(ReadOnlyTensorView<float> items) => index.Add(CopyRows(items));

        /// <summary>Remove items and release their storage.</summary>
        /// <param name="ids">Distinct active identifiers.</param>
        [PythonExport]
        public void Remove(int[] ids)
        {
            index.Remove(ids);
            index.ReleaseItems(ids);
        }

        /// <summary>Find up to k nearest identifiers for one vector.</summary>
        /// <param name="query">Float32 query vector.</param>
        /// <param name="k">Number of neighbors.</param>
        /// <returns>Identifiers in distance order.</returns>
        [PythonExport]
        public int[] KnnQuery(float[] query, int k) =>
            index.KnnQuery(query, k).Select(item => item.Id).ToArray();

        /// <summary>Search a matrix in parallel. The input and output buffers must be disjoint.</summary>
        /// <param name="queries">Contiguous float32 row vectors.</param>
        /// <param name="ids">Output identifier matrix with k columns.</param>
        /// <param name="distances">Matching distance matrix, or an empty array for identifiers only.</param>
        [PythonExport]
        public void BatchKnnQuery(ReadOnlyTensorView<float> queries, TensorView<int> ids, TensorView<float> distances)
        {
            var (count, width) = MatrixShape(queries);
            if (ids.Shape.Length != 2 || ids.Shape[0] != count)
                throw new ArgumentException("Expected one row of IDs per query.", nameof(ids));
            if (distances.Length != 0 && !distances.Shape.SequenceEqual(ids.Shape))
                throw new ArgumentException("Expected the same shape as the ID matrix.", nameof(distances));

            int k = checked((int)ids.Shape[1]);
            var data = queries.AsSpan();
            var labels = ids.AsSpan();
            var scores = distances.AsSpan();
            var labelStorage = MemoryMarshal.Cast<int, float>(labels);
            if (data.Overlaps(labelStorage) || data.Overlaps(scores) || scores.Overlaps(labelStorage))
                throw new ArgumentException("Query and result buffers must not overlap.");

            QueryRows(data, count, width, k, labels, scores);
        }

        private unsafe void QueryRows(ReadOnlySpan<float> data, int count, int width, int k, Span<int> ids, Span<float> distances)
        {
            if (ids.IsEmpty) return;

            // Each worker owns its output row. Parallel.For joins before the buffers are unpinned.
            fixed (float* start = data, distanceStart = distances)
            fixed (int* idStart = ids)
            {
                float* rows = start;
                int* labels = idStart;
                float* scores = distanceStart;
                Parallel.For(0, count, () => new float[width], (i, _, query) =>
                {
                    new ReadOnlySpan<float>(rows + i * width, width).CopyTo(query);
                    var rowIds = new Span<int>(labels + i * k, k);
                    var rowDistances = scores == null ? Span<float>.Empty : new Span<float>(scores + i * k, k);
                    index.KnnQuery(query, rowIds, rowDistances);
                    return query;
                }, _ => { });
            }
        }

        /// <summary>Find neighbors within the requested distance.</summary>
        /// <param name="queries">Contiguous float32 row vectors.</param>
        /// <param name="radius">Inclusive distance threshold.</param>
        /// <returns>One mapping of identifiers to distances per query.</returns>
        [PythonExport]
        public IReadOnlyList<Dictionary<int, float>> RangeQuery(ReadOnlyTensorView<float> queries, float radius)
        {
            var results = index.BatchRangeQuery(CopyRows(queries), radius);
            return results.Select(row => row.ToDictionary(item => item.Id, item => item.Distance)).ToArray();
        }
    }
}
