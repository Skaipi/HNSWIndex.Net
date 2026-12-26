using System.Numerics;
using ProtoBuf;

namespace HNSWIndex
{
    // Older snapshots omitted zeros and false. Skip initializers when reading them
    // and write every parameter explicitly in new snapshots.
    [ProtoContract(SkipConstructor = true)]
    public class HNSWParameters<TDistance> where TDistance : struct, INumber<TDistance>, IMinMaxValue<TDistance>
    {
        /// <summary>
        /// Number of outgoing edges from nodes. Number of edges on layer 0 might not obey this limit.
        /// </summary>
        [ProtoMember(1, IsRequired = true)]
        public int MaxEdges { get; set; } = 16;

        /// <summary>
        /// Rate parameter for exponential distribution.
        /// </summary>
        [ProtoMember(2, IsRequired = true)]
        public double DistributionRate { get; set; } = 1 / Math.Log(16);

        /// <summary>
        /// The minimal number of nodes obtained by knn search. If provided k exceeds this value, the search result will be trimmed to k. Improves recall for small k.
        /// </summary>
        [ProtoMember(3, IsRequired = true)]
        public int MinNN { get; set; } = 5;

        /// <summary>
        /// Maximum number of nodes taken as candidates for neighbor check during insertion
        /// </summary>
        [ProtoMember(4, IsRequired = true)]
        public int MaxCandidates { get; set; } = 100;

        /// <summary>
        /// Maximum number of nodes taken as candidates for neighbor check during removal
        /// </summary>
        [ProtoMember(5, IsRequired = true)]
        public int RemoveMaxCandidates { get; set; } = 100;

        /// <summary>
        /// Expected amount of nodes in the graph.
        /// </summary>
        [ProtoMember(6, IsRequired = true)]
        public int CollectionSize { get; set; } = 65536;

        /// <summary>
        /// Seed for RNG. Values below 0 are taken as no seed.
        /// </summary>
        [ProtoMember(7, IsRequired = true)]
        public int RandomSeed { get; set; } = 31337;

        /// <summary>
        /// Indicates if removals are allowed in the index. Setting this to false improves parallelization performance.
        /// </summary>
        [ProtoMember(8, IsRequired = true)]
        public bool AllowRemovals = true;

        internal HNSWParameters<TDistance> ValidatedCopy()
        {
            var copy = (HNSWParameters<TDistance>)MemberwiseClone();
            ArgumentOutOfRangeException.ThrowIfNegative(copy.CollectionSize, nameof(CollectionSize));
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(copy.MaxEdges, nameof(MaxEdges));
            ArgumentOutOfRangeException.ThrowIfGreaterThan(copy.MaxEdges, (Array.MaxLength - 1) / 2, nameof(MaxEdges));
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(copy.MaxCandidates, nameof(MaxCandidates));
            ArgumentOutOfRangeException.ThrowIfNegative(copy.RemoveMaxCandidates, nameof(RemoveMaxCandidates));
            ArgumentOutOfRangeException.ThrowIfNegative(copy.MinNN, nameof(MinNN));
            if (!double.IsFinite(copy.DistributionRate) || copy.DistributionRate < 0)
                throw new ArgumentOutOfRangeException(nameof(DistributionRate));
            return copy;
        }
    }
}
