using System.Numerics;

namespace HNSWIndex;

internal sealed class GraphOptimizer<TVector, TDistance> where TDistance : struct, INumber<TDistance>, IMinMaxValue<TDistance>
{
    private readonly GraphData<TVector, TDistance> data;
    private HashSet<int>? removalBatch;

    internal GraphOptimizer(GraphData<TVector, TDistance> graphData)
    {
        data = graphData;
    }

    /// <summary>
    /// Build the set before the removal workers start. An invalid ID can interrupt
    /// the batch, leaving some nodes in the graph that still need their edges repaired.
    /// </summary>
    internal void BeginRemovalBatch(ReadOnlySpan<int> indexes)
    {
        if (indexes.Length < 2 || indexes.ContainsAnyExceptInRange(0, data.Length - 1)) return;

        var ids = new HashSet<int>(indexes.Length);
        foreach (int id in indexes) ids.Add(id);
        removalBatch = ids;
    }

    internal void EndRemovalBatch() => removalBatch = null;

    internal bool ShouldRepairNode(int nodeId) => removalBatch?.Contains(nodeId) != true;

    /// <summary>
    /// Avoid building links to nodes in the same removal batch. Keep the full
    /// search result if the survivors might all be the source and its old neighbors.
    /// </summary>
    internal ReadOnlySpan<NodeDistance<TDistance>> SelectRepairCandidates(Span<NodeDistance<TDistance>> candidates, int layer)
    {
        if (removalBatch is null) return candidates;

        int maxEdges = data.MaxEdges(layer);
        if (candidates.Length <= maxEdges) return candidates;

        // After detaching one edge, a source has at most maxEdges - 1 neighbors.
        int survivors = 0;
        foreach (var candidate in candidates)
        {
            if (removalBatch.Contains(candidate.Id)) continue;
            if (++survivors > maxEdges) break;
        }
        if (survivors <= maxEdges) return candidates;

        int count = 0;
        foreach (var candidate in candidates)
        {
            if (removalBatch.Contains(candidate.Id)) continue;
            candidates[count++] = candidate;
        }
        return candidates[..count];
    }

    /// <summary>
    /// A full, pruned list is ordered by distance. A candidate strictly beyond
    /// its last neighbor cannot displace any of the selected neighbors.
    /// </summary>
    internal bool IsBeyondPrunedNeighbors(Node node, int layer, int candidateId)
    {
        var edges = node.OutEdges[layer];
        if (edges.Count != data.MaxEdges(layer) || edges.PrunedCount != edges.Count) return false;

        int farthestId = edges.AsSpan()[^1];
        return data.Distance(candidateId, node.Id) > data.Distance(farthestId, node.Id);
    }

    internal EdgeList PruneAfterInsertion(Node node, int layer, Span<NodeDistance<TDistance>> candidates)
    {
        var edges = node.OutEdges[layer];
        int maxEdges = data.MaxEdges(layer);
        if (edges.PrunedCount == maxEdges && edges.Count == maxEdges + 1)
            return Heuristic<TDistance>.PruneAfterInsertion(candidates, data.Distance);

        return Heuristic<TDistance>.RelativeNeighborPruning(candidates, data.Distance, maxEdges);
    }
}
