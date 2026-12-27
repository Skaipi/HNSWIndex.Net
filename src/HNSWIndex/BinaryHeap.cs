
using System.Buffers;
using System.Runtime.CompilerServices;

namespace HNSWIndex
{
    internal ref struct BinaryHeap<T, TComparer> where TComparer : struct, IComparer<T>
    {
        private TComparer comparer;
        private T[] buffer;
        private int _count;
        internal bool Any => _count > 0;
        internal int Count => _count;

        internal BinaryHeap(int capacity = 0, TComparer cmp = default)
        {
            if (capacity < 0) throw new ArgumentOutOfRangeException(nameof(capacity));
            buffer = capacity > 0 ? ArrayPool<T>.Shared.Rent(capacity) : Array.Empty<T>();
            comparer = cmp;
        }

        internal BinaryHeap(ReadOnlySpan<T> items, TComparer cmp = default)
            : this(items.Length, cmp)
        {
            _count = items.Length;
            items.CopyTo(buffer);
            try
            {
                for (int i = (_count >> 1) - 1; i >= 0; --i) SiftDown(i, buffer[i], _count);
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            ReturnBuffer();
            buffer = Array.Empty<T>();
            _count = 0;
        }

        private void ReturnBuffer()
        {
            if (buffer.Length > 0)
                ArrayPool<T>.Shared.Return(buffer, clearArray: RuntimeHelpers.IsReferenceOrContainsReferences<T>());
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal void Push(T item)
        {
            if (_count == buffer.Length) ExtendBuffer();
            SiftUp(_count++, item);
        }

        internal T Peek()
        {
            if (_count == 0) throw new InvalidOperationException("Heap is empty");
            return buffer[0];
        }

        internal T[] ToArray()
        {
            return buffer[0.._count];
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal void Clear()
        {
            _count = 0;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal T Pop()
        {
            int jitCount = _count;
            if (jitCount == 0) throw new InvalidOperationException("Heap is empty");

            var result = buffer[0];
            var lastLeaf = buffer[--jitCount];
            _count = jitCount;

            if (jitCount != 0) SiftDown(0, lastLeaf, jitCount);
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void SiftDown(int i, T item, int count)
        {
            var jitBuffer = buffer;
            var jitComparer = comparer;
            var half = count >> 1;

            while (i < half)
            {
                int left = (i << 1) + 1;
                int right = left + 1;
                int maxChild = (right < count && jitComparer.Compare(jitBuffer[left], jitBuffer[right]) < 0) ? right : left;

                if (jitComparer.Compare(jitBuffer[maxChild], item) <= 0) break;

                jitBuffer[i] = jitBuffer[maxChild];
                i = maxChild;
            }

            jitBuffer[i] = item;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void SiftUp(int i, T item)
        {
            var jitBuffer = buffer;
            var jitComparer = comparer;

            while (i > 0)
            {
                int p = (i - 1) >> 1;
                T parent = jitBuffer[p];
                if (jitComparer.Compare(item, parent) <= 0) break;

                // Move parent down and keep current item "hanging"
                jitBuffer[i] = parent;
                i = p;
            }

            // Place the original item at its correct position
            jitBuffer[i] = item;
        }

        private void ExtendBuffer()
        {
            if (buffer.Length == Array.MaxLength)
                throw new InvalidOperationException("The heap has reached the maximum supported capacity.");
            int newSize = buffer.Length == 0 ? 16 : (int)Math.Min(Array.MaxLength, (long)buffer.Length * 2);
            var larger = ArrayPool<T>.Shared.Rent(newSize);
            buffer.AsSpan(0, _count).CopyTo(larger);
            ReturnBuffer();
            buffer = larger;
        }
    }
}
