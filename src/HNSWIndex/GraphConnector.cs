using System.Buffers;
using System.Numerics;

namespace HNSWIndex
{
    internal class GraphConnector<TVector, TDistance> where TDistance : struct, INumber<TDistance>, IMinMaxValue<TDistance>
    {
        private GraphData<TVector, TDistance> data;
        private GraphNavigator<TVector, TDistance> navigator;
        private HNSWParameters<TDistance> parameters;

        internal GraphConnector(GraphData<TVector, TDistance> graphData, GraphNavigator<TVector, TDistance> graphNavigator, HNSWParameters<TDistance> hnswParams)
        {
            data = graphData;
            navigator = graphNavigator;
            parameters = hnswParams;
        }

        /// <summary>
        /// Establish connections from newly inserted node to the graph.
        /// If graph is empty, create new graph from a node.
        /// </summary>
        internal void ConnectNewNode(Node currNode)
        {
            lock (data.entryPointLock)
            {
                if (currNode.MaxLayer > data.GetTopLayer())
                {
                    AddNewConnections(currNode);
                    data.EntryPointId = currNode.Id;
                    return;
                }
            }
            AddNewConnections(currNode);
        }

        /// <summary>
        /// Remove a node from every layer.
        /// After this operation no other node in graph will point to provided item.
        /// </summary>
        internal void RemoveNodeConnections(Node item)
        {
            item.NodeLock.EnterWriteLock();
            try
            {
                if (item.IsRemoved) return;
                data.MarkRemoving(item);
            }
            finally
            {
                item.NodeLock.ExitWriteLock();
            }

            for (int layer = item.MaxLayer; layer >= 0; layer--)
            {
                // Once marked for removal, the node cannot become a replacement entry point.
                bool replaceEntryPoint = item.Id == data.EntryPointId;
                using var lockToken = data.GraphLocker.LockNodeNeighborhood(item, layer, includeOutgoing: replaceEntryPoint);

                if (replaceEntryPoint)
                {
                    lock (data.entryPointLock)
                    {
                        if (!data.TryReplaceEntryPoint(layer) && layer == 0)
                            data.ForceReplaceEntryPoint();
                    }
                }
                DetachOutgoingReferences(item, layer);
                if (item.InEdges[layer].Count != 0) RepairIncomingEdges(item, layer);
                if (layer == 0) data.RemoveItem(item.Id); // Remove label before leaving locks
            }
        }

        /// <summary>
        /// Remove incoming edges of removed node and select replacements for the affected neighbor nodes.
        /// </summary>
        private void RepairIncomingEdges(Node removedNode, int layer)
        {
            int maxEdges = data.MaxEdges(layer);
            var affectedNodes = removedNode.InEdges[layer].AsSpan();
            var searchCandidates = navigator.SearchLayer(removedNode.Id, layer, parameters.RemoveMaxCandidates, data.Items[removedNode.Id], id => id != removedNode.Id);
            var candidateDistances = ArrayPool<NodeDistance<TDistance>>.Shared.Rent(searchCandidates.Length + maxEdges);
            try
            {
                var oldSeen = new HashSet<int>(maxEdges);
                var newSeen = new HashSet<int>(maxEdges);
                for (int i = 0; i < affectedNodes.Length; i++)
                {
                    var affectedNodeId = affectedNodes[i];
                    var affectedNode = data.Nodes[affectedNodeId];
                    RemoveOutEdge(affectedNode, removedNode, layer);
                    var oldIds = affectedNode.OutEdges[layer].ToArray();
                    oldSeen.Clear();
                    newSeen.Clear();

                    int candidateCount = 0;
                    // Add existing neighbors.
                    for (int j = 0; j < oldIds.Length; j++)
                    {
                        int id = oldIds[j];
                        candidateDistances[candidateCount++] = new NodeDistance<TDistance>(id, data.Distance(id, affectedNodeId));
                        oldSeen.Add(id);
                    }

                    // Add search candidates, deduplicated against old neighbors and previous candidates.
                    for (int j = 0; j < searchCandidates.Length; j++)
                    {
                        var candidateId = searchCandidates[j].Id;
                        if (candidateId == affectedNodeId) continue;
                        if (oldSeen.Contains(candidateId)) continue;
                        candidateDistances[candidateCount++] = new NodeDistance<TDistance>(candidateId, data.Distance(candidateId, affectedNodeId));
                    }

                    var newOut = Heuristic<TDistance>.RelativeNeighborPruning(candidateDistances.AsSpan(0, candidateCount), data.Distance, maxEdges).AsSpan();
                    for (int j = 0; j < newOut.Length; j++) { newSeen.Add(newOut[j]); }

                    // Remove references for old neighbors no longer present.
                    for (int j = 0; j < oldIds.Length; j++)
                    {
                        var oldNeighborId = oldIds[j];
                        if (newSeen.Contains(oldNeighborId)) continue;

                        var oldNeighbor = data.Nodes[oldNeighborId];
                        lock (affectedNode.OutEdgesLock) affectedNode.OutEdges[layer].Remove(oldNeighborId);
                        lock (oldNeighbor.InEdgesLock) oldNeighbor.InEdges[layer].Remove(affectedNodeId);
                    }

                    // Add references for newly selected neighbors.
                    for (int j = 0; j < newOut.Length; j++)
                    {
                        var newNeighborId = newOut[j];
                        if (oldSeen.Contains(newNeighborId)) continue;

                        var newNeighbor = data.Nodes[newNeighborId];
                        var locked = newNeighbor.NodeLock.TryEnterReadLock(0);
                        try
                        {
                            if (!locked || newNeighbor.IsRemoved) continue;

                            lock (affectedNode.OutEdgesLock) affectedNode.OutEdges[layer].Add(newNeighborId);
                            lock (newNeighbor.InEdgesLock) newNeighbor.InEdges[layer].Add(affectedNodeId);
                        }
                        finally
                        {
                            if (locked) newNeighbor.NodeLock.ExitReadLock();
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<NodeDistance<TDistance>>.Shared.Return(candidateDistances);
            }
        }

        /// <summary>
        /// Establish connections to node.
        /// </summary>
        internal void AddNewConnections(Node currNode)
        {
            // Skip search on epmpty graph
            if (data.EntryPointId < 0) return;
            var bestPeer = navigator.FindEntryPoint(currNode.MaxLayer, data.Items[currNode.Id]);

            for (int layer = Math.Min(currNode.MaxLayer, data.GetTopLayer()); layer >= 0; --layer)
            {
                int nextClosestEntryPointId = ConnectAtLayer(currNode, bestPeer, layer);
                bestPeer = data.Nodes[nextClosestEntryPointId];
            }
        }

        /// <summary>
        /// Establish connections to node at given layer and return best peer.
        /// Optionally, provide filter function to discriminate certain solutions from ep status.
        /// </summary>
        internal int ConnectAtLayer(Node currNode, Node bestPeer, int layer)
        {
            var topCandidates = navigator.SearchLayer(bestPeer.Id, layer, parameters.MaxCandidates, data.Items[currNode.Id]);
            var bestNeighborsIds = Heuristic<TDistance>.RelativeNeighborPruning(topCandidates, data.Distance, data.MaxEdges(layer));
            // lock is already acquired
            currNode.OutEdges[layer] = bestNeighborsIds;
            if (parameters.AllowRemovals) currNode.InEdges[layer] = new EdgeList(bestNeighborsIds);

            var bestNeighborsIdsSpan = bestNeighborsIds.AsSpan();
            for (int i = 0; i < bestNeighborsIds.Count; ++i)
            {
                int newNeighborId = bestNeighborsIdsSpan[i];
                var neighbor = data.Nodes[newNeighborId];
                lock (neighbor.OutEdgesLock)
                {
                    if (parameters.AllowRemovals)
                    {
                        lock (neighbor.InEdgesLock) neighbor.InEdges[layer].Add(currNode.Id);
                    }

                    // Ealy exit from heuristic optimization
                    if (Heuristic<TDistance>.IsBeyondPrunedNeighbors(neighbor, layer, currNode.Id, data.MaxEdges(layer), data.Distance))
                    {
                        // Only the forward edge survives. Undo the assumed reverse edge.
                        if (parameters.AllowRemovals)
                        {
                            lock (currNode.InEdgesLock) currNode.InEdges[layer].Remove(newNeighborId);
                        }
                        continue;
                    }

                    neighbor.OutEdges[layer].Add(currNode.Id);

                    if (neighbor.OutEdges[layer].Count > data.MaxEdges(layer))
                    {
                        PruneOverflow(neighbor, layer);
                    }
                }
            }

            return bestNeighborsIdsSpan[0];
        }

        /// <summary>
        /// Prune overflow of neighbors using heuristic function.
        /// </summary>
        private void PruneOverflow(Node node, int layer)
        {
            int removedCount = 0;
            EdgeList newOut;
            var oldOut = node.OutEdges[layer];
            var oldOutSpan = oldOut.AsSpan();

            var candidates = oldOutSpan;
            var candidatesDistances = ArrayPool<NodeDistance<TDistance>>.Shared.Rent(candidates.Length);
            try
            {
                for (int i = 0; i < candidates.Length; i++)
                {
                    int cand = candidates[i];
                    candidatesDistances[i] = new NodeDistance<TDistance>(cand, data.Distance(cand, node.Id));
                }
                var distances = candidatesDistances.AsSpan(0, candidates.Length);
                int maxEdges = data.MaxEdges(layer);
                newOut = oldOut.PrunedCount == maxEdges && oldOut.Count == maxEdges + 1
                    ? Heuristic<TDistance>.PruneAfterInsertion(distances, data.Distance)
                    : Heuristic<TDistance>.RelativeNeighborPruning(distances, data.Distance, maxEdges);
                node.OutEdges[layer] = newOut;
            }
            finally
            {
                ArrayPool<NodeDistance<TDistance>>.Shared.Return(candidatesDistances);
            }
            if (parameters.AllowRemovals == false) return;

            var newOutSpan = newOut.AsSpan();
            int commonLen = oldOutSpan.Length;
            Span<int> removed = commonLen <= 128 ? stackalloc int[commonLen] : new int[commonLen];

            for (int i = 0; i < oldOutSpan.Length; i++)
            {
                int id = oldOutSpan[i];
                bool keep = false;
                for (int j = 0; j < newOut.Count; j++) { if (newOutSpan[j] == id) { keep = true; break; } }
                if (!keep) removed[removedCount++] = id;
            }

            for (int i = 0; i < removedCount; i++)
            {
                int rid = removed[i];
                var nb = data.Nodes[rid];
                lock (nb.InEdgesLock)
                {
                    nb.InEdges[layer].Remove(node.Id);
                }
            }
        }

        /// <summary>
        /// Remove outgoing edge from node to invalid target.
        /// This operation is assumed to work under neighborhood lock. 
        /// </summary>
        private void RemoveOutEdge(Node target, Node badNeighbor, int layer)
        {
            lock (target.OutEdgesLock)
                target.OutEdges[layer].Remove(badNeighbor.Id);
        }

        /// <summary>
        /// Forget node as neighbor by incomming edge.
        /// </summary>
        private void DetachOutgoingReferences(Node node, int layer)
        {
            var edgesSpan = node.OutEdges[layer].AsSpan();
            for (int i = 0; i < edgesSpan.Length; i++)
            {
                var neighborId = edgesSpan[i];
                var neighbor = data.Nodes[neighborId];

                lock (neighbor.InEdgesLock)
                    neighbor.InEdges[layer].Remove(node.Id);
            }
        }
    }
}
