namespace HNSWIndex
{
    using System;
    using System.Collections.Generic;
    using System.Runtime.CompilerServices;

    /// <summary>
    /// Tracks which nodes have already been visited during a graph search.
    ///
    /// Node IDs are partitioned into blocks of 16 consecutive nodes. Each block
    /// stores a bitmask of visited nodes and the version of the search to which
    /// that bitmask belongs.
    ///
    /// Starting a new search increments the current version, implicitly
    /// invalidating all previous visits.
    /// </summary>
    internal sealed class VisitedList : IDisposable
    {
        private const int NodesPerBlock = 16;
        private readonly VisitedListPool owner;
        private (ushort Version, ushort Mask)[] blocks;
        private ushort version;
        internal int Count { get; private set; }

        [SkipLocalsInit]
        internal VisitedList(VisitedListPool owner, int numElements)
        {
            this.owner = owner;
            Count = numElements;
            blocks = new (ushort, ushort)[BlockCount(numElements)];
        }

        public void Dispose() => owner.ReleaseVisitedList(this);

        /// <summary>
        /// Mark the node as visited and return true only on its first visit in this search.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal bool Add(int nodeId)
        {
            uint id = (uint)nodeId;
            if (id >= (uint)Count) Grow(nodeId);

            ref var block = ref blocks[id / NodesPerBlock]; // block number
            int bit = 1 << (int)(id % NodesPerBlock); // position in block

            int mask = block.Version == version ? block.Mask : 0; // clear on new version
            if ((mask & bit) != 0) return false;
            block = (version, (ushort)(mask | bit));
            return true;
        }

        /// <summary>
        /// Moves onwership over the list to the new unique version.
        /// </summary>
        internal void Next()
        {
            version++;
            if (version == 0)
            {
                Array.Clear(blocks);
                version++;
            }
        }

        private static int BlockCount(int count) => (int)(((long)count + NodesPerBlock - 1) / NodesPerBlock);

        /// <summary>
        /// The graph can grow while this list is in use.
        /// </summary>
        private void Grow(int nodeId)
        {
            int newLen = Count == 0 ? checked(nodeId + 1) : Count;
            while (newLen <= nodeId) newLen = checked(newLen * 2);
            Array.Resize(ref blocks, BlockCount(newLen));
            Count = newLen;
        }
    }

    /// <summary>
    /// Pool of VisitedList objects, allowing multiple threads to share them.
    /// Gives exclusive access to a list via GetFreeVisitedList method.
    /// Dispose each borrowed list to return it, including on callback exceptions.
    /// </summary>
    internal class VisitedListPool
    {
        private readonly Stack<VisitedList> pool;
        private readonly object poolLock = new object();
        private int numElements;
        private int initialSize;

        internal VisitedListPool(int initPoolSize, int elementsAmount)
        {
            numElements = elementsAmount;
            initialSize = initPoolSize;
            pool = new Stack<VisitedList>(initPoolSize);

            for (int i = 0; i < initPoolSize; i++)
            {
                pool.Push(new VisitedList(this, elementsAmount));
            }
        }


        /// <summary>
        /// Retrieves a VisitedList from the pool if available, otherwise allocates a new one.
        /// </summary>
        internal VisitedList GetFreeVisitedList()
        {
            VisitedList result;
            int expectedSize;

            lock (poolLock)
            {
                expectedSize = numElements;
                if (pool.Count > 0)
                {
                    result = pool.Pop();
                }
                else
                {
                    result = new VisitedList(this, expectedSize);
                }
            }

            if (result.Count < expectedSize)
            {
                result = new VisitedList(this, expectedSize);
            }

            result.Next();
            return result;
        }

        /// <summary>
        /// Returns a VisitedList to the pool, making it available for reuse.
        /// </summary>
        internal void ReleaseVisitedList(VisitedList visitedList)
        {
            lock (poolLock)
            {
                // Do not return list with old capacity
                if (visitedList.Count == numElements)
                {
                    pool.Push(visitedList);
                }
            }
        }

        /// <summary>
        /// Resize lists in pool to new capacity
        /// </summary>
        internal void Resize(int newCapacity)
        {
            lock (poolLock)
            {
                numElements = newCapacity;
                var currCapacity = Math.Max(pool.Count, initialSize);

                pool.Clear();
                for (int i = 0; i < currCapacity; i++)
                {
                    pool.Push(new VisitedList(this, newCapacity));
                }
            }
        }
    }
}
