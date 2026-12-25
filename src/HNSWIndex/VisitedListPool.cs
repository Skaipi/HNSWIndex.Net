namespace HNSWIndex
{
    using System;
    using System.Collections.Generic;
    using System.Runtime.CompilerServices;

    /// <summary>
    /// List of visited nodes. Every element of the list has associated unique version which describe when it was discovered.
    /// </summary>
    internal sealed class VisitedList : IDisposable
    {
        private readonly VisitedListPool owner;
        internal short CurrVersion;
        internal short[] Nodes;
        internal int Count => Nodes.Length;

        [SkipLocalsInit]
        internal VisitedList(VisitedListPool owner, int numElements)
        {
            this.owner = owner;
            CurrVersion = 0;
            Nodes = new short[numElements];
        }

        public void Dispose() => owner.ReleaseVisitedList(this);

        /// <summary>
        /// Marks node as visited in current version of the list.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal void Add(int nodeId)
        {
            if ((uint)nodeId >= (uint)Nodes.Length) EnsureCapacity(nodeId + 1);
            Nodes[nodeId] = CurrVersion;
        }

        /// <summary>
        /// Check if node has been visited.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal bool Contains(int nodeId)
        {
            if ((uint)nodeId >= (uint)Nodes.Length) return false; // nothing marked yet
            return Nodes[nodeId] == CurrVersion;
        }

        /// <summary>
        /// Moves onwership over the list to the new unique version.
        /// </summary>
        internal void Next()
        {
            CurrVersion++;
            // Overflow occurred and version is no longer unique
            if (CurrVersion == 0)
            {
                Array.Clear(Nodes, 0, Nodes.Length);
                CurrVersion++;
            }
        }

        /// <summary>
        /// Expand existing list. This happend when data expanded during search operation, hence, within one version.
        /// </summary>
        private void EnsureCapacity(int min)
        {
            if (Nodes.Length >= min) return;
            int newLen = Nodes.Length == 0 ? min : Nodes.Length;
            while (newLen < min) newLen <<= 1;
            Array.Resize(ref Nodes, newLen);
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
