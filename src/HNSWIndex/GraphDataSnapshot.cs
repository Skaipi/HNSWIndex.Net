using System.Numerics;
using ProtoBuf;

namespace HNSWIndex
{
    /// <summary>
    /// Wrapper for GraphData for serialization.
    /// </summary>
    [ProtoContract]
    internal class GraphDataSnapshot<TVector, TDistance> where TDistance : struct, INumber<TDistance>, IMinMaxValue<TDistance>
    {
        [ProtoMember(1)]
        internal Node[] Nodes { get; set; } = [];

        [ProtoMember(3)]
        internal NestedArrayWrapper<TVector>[] Items { get; set; } = [];

        [ProtoMember(4)]
        internal int[] RemovedIndexes { get; set; } = [];

        [ProtoMember(5)]
        internal int EntryPointId;

        [ProtoMember(6)]
        internal int Capacity;

        internal GraphDataSnapshot() { }

        internal GraphDataSnapshot(GraphData<TVector, TDistance> data)
        {
            // Node IDs preserve slot numbers, and pair order preserves active-set order.
            Nodes = Array.ConvertAll(data.ActiveIds, id => data.Nodes[id]);
            Items = Array.ConvertAll(Nodes, node => new NestedArrayWrapper<TVector>(data.Items[node.Id]));
            RemovedIndexes = data.RemovedIndexes.ToArray();
            EntryPointId = data.EntryPointId;
            Capacity = data.Capacity;
        }
    }
}
