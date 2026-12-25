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
            return outIds;
        }
    }
}
