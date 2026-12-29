using System.Numerics;
using System.Runtime.CompilerServices;

namespace HNSWIndex
{
    public static class Heuristic<TDistance> where TDistance : struct, INumber<TDistance>, IMinMaxValue<TDistance>
    {
        internal static DistanceComparer<TDistance> AscencingOrder = new DistanceComparer<TDistance>();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static EdgeList RelativeNeighborPruning(Span<NodeDistance<TDistance>> candidates, Func<int, int, TDistance> distanceFnc, int maxEdges)
        {
            if (candidates.Length < maxEdges)
            {
                var ids = new EdgeList(candidates.Length);
                // The input can be a max-heap. Descent starts at the first returned ID.
                int closest = 0;
                for (int i = 0; i < candidates.Length; i++)
                {
                    ids.Add(candidates[i].Id);
                    if (candidates[i].Dist < candidates[closest].Dist) closest = i;
                }
                if (closest != 0) (ids.Buffer[0], ids.Buffer[closest]) = (ids.Buffer[closest], ids.Buffer[0]);
                return ids;
            }

            var resultCount = 0;
            var resultList = new NodeDistance<TDistance>[maxEdges + 1];
            MemoryExtensions.Sort(candidates, AscencingOrder);
            for (int i = 0; i < candidates.Length && resultCount < maxEdges; i++)
            {
                // Make local copy to maybe improve performance
                var candidate = candidates[i];
                var candidateId = candidate.Id;
                var candidateDist = candidate.Dist;

                bool acceptable = true;
                for (int j = 0; j < resultCount; j++)
                {
                    var s = resultList[j];
                    if (distanceFnc(s.Id, candidateId) < candidateDist) { acceptable = false; break; }
                }

                if (acceptable)
                {
                    resultList[resultCount++] = candidate;
                }
            }

            var outIds = new EdgeList(maxEdges + 1);
            for (int k = 0; k < resultCount; k++) outIds.Add(resultList[k].Id);
            outIds.MarkPruned();
            return outIds;
        }

        /// <summary>
        /// Prune a full list of previously selected neighbors after one append.
        /// No earlier neighbor excluded a later one in the previous pass, so only
        /// pairs involving the new neighbor can change the selection.
        /// </summary>
        internal static EdgeList PruneAfterInsertion(Span<NodeDistance<TDistance>> candidates, Func<int, int, TDistance> distanceFnc)
        {
            var neighbors = candidates[..^1];
            var added = candidates[^1];

            int position = 0;
            while (position < neighbors.Length && AscencingOrder.Compare(neighbors[position], added) < 0)
            {
                position++;
            }

            var result = new EdgeList(candidates.Length);
            bool accept = position < neighbors.Length;
            for (int i = 0; i < position; i++)
            {
                result.Add(neighbors[i].Id);
                if (accept && distanceFnc(neighbors[i].Id, added.Id) < added.Dist) accept = false;
            }

            // Add pruned node at correct position and check validity of remaining nodes.
            if (accept) result.Add(added.Id);
            for (int i = position; i < neighbors.Length && result.Count < neighbors.Length; i++)
            {
                if (accept && distanceFnc(added.Id, neighbors[i].Id) < neighbors[i].Dist) continue;
                result.Add(neighbors[i].Id);
            }

            result.MarkPruned();
            return result;
        }


        /// <summary>
        /// A full, pruned list is ordered by distance. A candidate strictly beyond
        /// its last neighbor cannot displace any of the selected neighbors.
        /// </summary>
        internal static bool IsBeyondPrunedNeighbors(Node node, int layer, int candidateId, int maxEdges, Func<int, int, TDistance> distanceFnc)
        {
            var edges = node.OutEdges[layer];
            if (edges.Count != maxEdges || edges.PrunedCount != edges.Count) return false;

            int farthestId = edges.AsSpan()[^1];
            return distanceFnc(candidateId, node.Id) > distanceFnc(farthestId, node.Id);
        }
    }
}
