using System.Collections.Concurrent;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace HNSWIndex
{
    /// <summary>
    /// Class storing the data containers for HNSW index.
    /// All lock related members are ommitted from serialization 
    /// and should be initialized in deserialization constructor.
    /// </summary>
    internal class GraphData<TVector, TDistance> where TDistance : struct, INumber<TDistance>, IMinMaxValue<TDistance>
    {
        internal event EventHandler<ReallocateEventArgs>? Reallocated;

        private readonly object indexLock = new();
        private readonly List<int> nodesOnLayer = new();
        internal Node[] Nodes { get; private set; }
        internal TVector[] Items { get; private set; }
        internal ConcurrentStack<int> RemovedIndexes { get; private set; }
        internal GraphRegionLocker GraphLocker;
        internal object entryPointLock = new object();
        internal volatile int EntryPointId = -1;
        internal Node EntryPoint => NodeAt(EntryPointId);
        internal int Capacity;
        internal int Length = 0;
        internal int Count => activeNodes.Count;
        internal int[] ActiveIds => activeNodes.Snapshot();
        private ActiveSet activeNodes;
        private object rngLock = new object();
        private Random rng;
        private double distRate;
        private int maxEdges;
        private bool allowRemovals;
        private readonly Func<TVector, TVector, TDistance> distanceFnc;

        private Node NodeAt(int id) => Nodes[id];

        /// <summary>
        /// Constructor for the graph data.
        /// </summary>
        internal GraphData(Func<TVector, TVector, TDistance> distance, HNSWParameters<TDistance> parameters,
            GraphDataSnapshot<TVector, TDistance>? snapshot = null)
        {
            ArgumentNullException.ThrowIfNull(distance);

            distanceFnc = distance;
            rng = parameters.RandomSeed < 0 ? new Random() : new Random(parameters.RandomSeed);
            distRate = parameters.DistributionRate;
            maxEdges = parameters.MaxEdges;
            allowRemovals = parameters.AllowRemovals;
            Capacity = snapshot?.Capacity ?? parameters.CollectionSize;

            RemovedIndexes = new ConcurrentStack<int>();
            Nodes = new Node[Capacity];
            Items = new TVector[Capacity];
            activeNodes = new ActiveSet(Capacity);
            GraphLocker = new GraphRegionLocker(Capacity);
            if (snapshot != null) Restore(snapshot);
        }

        /// <summary>
        /// Restore live slots in active-set order and free slots in stack order.
        /// </summary>
        private void Restore(GraphDataSnapshot<TVector, TDistance> snapshot)
        {
            var free = snapshot.RemovedIndexes;
            Length = checked(snapshot.Nodes.Length + free.Length);
            if (Length > Capacity || snapshot.Items.Length != snapshot.Nodes.Length || (!allowRemovals && free.Length > 0))
                throw new InvalidDataException("Inconsistent graph sizes.");

            for (int i = 0; i < snapshot.Nodes.Length; i++)
            {
                var node = snapshot.Nodes[i];
                int id = node.Id;
                if ((uint)id >= (uint)Length || Nodes[id] != null || node.IsRemoved || node.OutEdges.Length == 0 ||
                    (allowRemovals && node.InEdges.Length != node.OutEdges.Length))
                    throw new InvalidDataException("Invalid graph node.");
                Nodes[id] = node;
                Items[id] = snapshot.Items[i].Values;
                activeNodes.Add(id);
                RecordLayer(node.MaxLayer);
            }

            EntryPointId = snapshot.EntryPointId;
            if (Count == 0 ? EntryPointId != -1 :
                (uint)EntryPointId >= (uint)Length || Nodes[EntryPointId]?.MaxLayer != nodesOnLayer.Count - 1)
                throw new InvalidDataException("Invalid graph entry point.");

            if (free.Length == 0) return;
            var seen = new HashSet<int>(free.Length);
            for (int i = free.Length - 1; i >= 0; i--)
            {
                int id = free[i];
                if ((uint)id >= (uint)Length || Nodes[id] != null || !seen.Add(id))
                    throw new InvalidDataException("Invalid or duplicate free slot.");
                RemovedIndexes.Push(id);
            }
        }

        /// <summary>
        /// Store the item and register its ID and layer before linking the node.
        /// </summary>
        internal Node AddItem(TVector item)
        {
            var topLayer = GetRandomLayer();
            if (topLayer < 0) throw new ArgumentException("Cannot allocate the requested node layers.");

            var node = NewNode(topLayer);
            lock (indexLock)
            {
                // Reused slots must be written to the same arrays that a resize publishes.
                if (!allowRemovals || !RemovedIndexes.TryPop(out int slotId)) slotId = Length;
                if (slotId == Capacity)
                {
                    int newCapacity = Math.Max(1, checked(Capacity * 2));
                    var nodes = Nodes;
                    var items = Items;
                    Array.Resize(ref nodes, newCapacity);
                    Array.Resize(ref items, newCapacity);
                    Nodes = nodes;
                    Items = items;
                    activeNodes.EnsureCapacity(newCapacity);
                    Reallocated?.Invoke(this, new ReallocateEventArgs(newCapacity));
                    GraphLocker.UpdateCapacity(newCapacity);
                    Capacity = newCapacity;
                }
                if (slotId == Length) Length++;
                node.Id = slotId;
                Nodes[slotId] = node;
                Items[slotId] = item;
                activeNodes.Add(slotId);
                RecordLayer(topLayer);
                return node;
            }
        }

        /// <summary>
        /// Remove item from lookup table and mark its index as free.
        /// It is still possible to access the node with this index, until new item takes its place.
        /// </summary>
        internal void RemoveItem(int itemId)
        {
            RemovedIndexes.Push(itemId);
            activeNodes.Remove(itemId);
        }

        /// <summary>
        /// Release a removed item before its slot is reused.
        /// </summary>
        internal void ReleaseItem(int itemId, Action<TVector>? onRelease)
        {
            if ((uint)itemId >= (uint)Length)
                throw new ArgumentOutOfRangeException(nameof(itemId), "Item ID is outside index bounds.");
            var node = Nodes[itemId];
            if (node == null) return;
            if (!node.IsRemoved)
                throw new InvalidOperationException("Cannot release an active item. Remove it first.");

            var item = Items[itemId];
            Items[itemId] = default!;
            Nodes[itemId] = null!;
            onRelease?.Invoke(item);
        }

        private void RecordLayer(int layer)
        {
            while (nodesOnLayer.Count <= layer) nodesOnLayer.Add(0);
            nodesOnLayer[layer]++;
        }

        // Called once under the node write lock. Once marked, the node cannot
        // be chosen by a later replacement, even in a disjoint neighborhood.
        internal void MarkRemoving(Node node)
        {
            lock (entryPointLock)
            {
                node.IsRemoved = true;
                nodesOnLayer[node.MaxLayer]--;
                while (nodesOnLayer.Count > 0 && nodesOnLayer[^1] == 0)
                    nodesOnLayer.RemoveAt(nodesOnLayer.Count - 1);
            }
        }

        /// <summary>
        /// Look for a neighbor on this layer that also reaches the highest live layer.
        /// Requires the entry-point and neighborhood locks.
        /// </summary>
        internal bool TryReplaceEntryPoint(int layer)
        {
            int highestLayer = nodesOnLayer.Count - 1;
            if (highestLayer < 0)
            {
                EntryPointId = -1;
                return true;
            }

            // Lower layers can still have an edge to a highest-layer node.
            if (layer > highestLayer) return false;

            int replacementId = -1;
            int maxConnections = -1;
            foreach (int neighborId in EntryPoint.OutEdges[layer].AsSpan())
            {
                var neighbor = Nodes[neighborId];
                if (neighbor.IsRemoved || neighbor.MaxLayer != highestLayer ||
                    neighbor.OutEdges[layer].Count <= maxConnections) continue;
                maxConnections = neighbor.OutEdges[layer].Count;
                replacementId = neighborId;
            }
            if (replacementId < 0) return false;
            EntryPointId = replacementId;
            return true;
        }

        /// <summary>
        /// Force replace entry point with point at highest layer.
        /// This requires scan through all active nodes.
        /// </summary>
        internal void ForceReplaceEntryPoint()
        {
            // Only the last-resort path needs a full snapshot. Membership can shrink
            // while we scan it, and removal starts before an ID leaves the active set.
            foreach (int id in activeNodes.Snapshot())
            {
                var candidate = Nodes[id];
                if (!candidate.IsRemoved && candidate.MaxLayer == nodesOnLayer.Count - 1)
                {
                    EntryPointId = id;
                    return;
                }
            }
            EntryPointId = -1;
        }

        /// <summary>
        /// Get the maximum layer of the graph.
        /// </summary>
        internal int GetTopLayer()
        {
            int id = EntryPointId;
            return id >= 0 ? Nodes[id].MaxLayer : -1;
        }

        /// <summary>
        /// Take random layer based on parameter's distribution rate.
        /// If ZeroLayerGuaranteed flag is set then all points should be at least at layer zero.
        /// </summary>
        private int GetRandomLayer()
        {
            float random;
            lock (rngLock)
            {
                random = rng.NextSingle();
            }
            return (int)(-Math.Log(random) * distRate);
        }

        /// <summary>
        /// Constriction function for new node structure.
        /// </summary>
        private Node NewNode(int topLayer)
        {
            var outEdges = new EdgeList[topLayer + 1];
            var inEdges = allowRemovals ? new EdgeList[topLayer + 1] : [];

            for (int layer = 0; layer <= topLayer; layer++)
            {
                int maxEdges = MaxEdges(layer);
                outEdges[layer] = new EdgeList(maxEdges + 1);
                if (allowRemovals) inEdges[layer] = new EdgeList(allowRemovals ? maxEdges + 1 : 0);
            }

            return new Node
            {
                OutEdges = outEdges,
                InEdges = inEdges,
            };
        }

        /// <summary>
        /// Get maximum number of edges at given layer.
        /// </summary>
        internal int MaxEdges(int layer)
        {
            return layer == 0 ? maxEdges * 2 : maxEdges;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal TDistance Distance(int a, int b) => Distance(a, Items[b]);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal TDistance Distance(int a, TVector query) => distanceFnc(Items[a], query);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal TDistance Distance(TVector a, TVector b) => distanceFnc(a, b);
    }
}
