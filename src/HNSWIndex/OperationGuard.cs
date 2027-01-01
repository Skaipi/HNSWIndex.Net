namespace HNSWIndex
{
    internal enum OperationKind { Add = 1, Search, Delete, Release, Batch }

    internal sealed class OperationGuard
    {
        private const long CountMask = uint.MaxValue;

        // High 32 bits: operation kind. Low 32 bits: active calls.
        // Zero: idle.
        private long state;

        public Scope Enter(OperationKind kind)
        {
            // Allocate before admission to avoid leaking a count if allocation fails.
            var scope = new Scope(this);
            EnterCore(kind);
            return scope;
        }

        public sealed class Scope : IDisposable
        {
            private OperationGuard? owner;

            internal Scope(OperationGuard owner) => this.owner = owner;

            public void Dispose() =>
                Interlocked.Exchange(ref owner, null)?.ExitCore();
        }

        public void EnterCore(OperationKind kind)
        {
            while (true)
            {
                var before = Volatile.Read(ref state);
                var count = before & CountMask;
                var activeKind = (OperationKind)(before >> 32);

                // A batch enters once on behalf of all its workers and requires an idle index.
                if (before != 0 && (activeKind != kind || kind == OperationKind.Batch))
                    throw new InvalidOperationException(
                        $"Cannot start {kind} while {activeKind} is active.");

                if (count == CountMask)
                    throw new InvalidOperationException(
                        "Too many concurrent operations.");

                var after = ((long)kind << 32) | (count + 1);

                if (Interlocked.CompareExchange(ref state, after, before) == before)
                    return;
            }
        }

        public void ExitCore()
        {
            while (true)
            {
                var before = Volatile.Read(ref state);
                var count = before & CountMask;

                if (count == 0)
                    throw new InvalidOperationException("Unbalanced operation exit.");

                var after = count == 1 ? 0 : before - 1;

                if (Interlocked.CompareExchange(ref state, after, before) == before)
                    return;
            }
        }
    }
}
