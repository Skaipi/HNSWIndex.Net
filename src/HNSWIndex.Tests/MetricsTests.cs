namespace HNSWIndex.Tests
{
    [TestClass]
    public sealed class MetricsTests
    {
        [TestMethod]
        public void SquareEuclideanDistanceTest()
        {
            var vectors = Utils.RandomVectors(127, 2);
            var a = vectors[0];
            var b = vectors[1];

            float epsilon = 1e-6f;
            var oddVectorsResult = Metrics.SquaredEuclideanMetric.Compute(a, b);
            var oddVectorsReference = SquareEuclideanDistanceReference(a, b);

            Assert.AreEqual(oddVectorsReference, oddVectorsResult, epsilon * oddVectorsReference);

            vectors = Utils.RandomVectors(128, 2);
            a = vectors[0];
            b = vectors[1];

            var alignedVectorsResult = Metrics.SquaredEuclideanMetric.Compute(a, b);
            var alignedVectorsReference = SquareEuclideanDistanceReference(a, b);

            Assert.AreEqual(alignedVectorsReference, alignedVectorsResult, epsilon * alignedVectorsReference);
        }

        [TestMethod]
        public void EuclideanDistanceTest()
        {
            var vectors = Utils.RandomVectors(127, 2);
            var a = vectors[0];
            var b = vectors[1];

            float epsilon = 1e-6f;
            var oddVectorsResult = Metrics.EuclideanMetric.Compute(a, b);
            var oddVectorsReference = EuclideanDistanceReference(a, b);

            Assert.IsTrue(Math.Abs(oddVectorsResult - oddVectorsReference) < epsilon);

            vectors = Utils.RandomVectors(128, 2);
            a = vectors[0];
            b = vectors[1];

            var alignedVectorsResult = Metrics.EuclideanMetric.Compute(a, b);
            var alignedVectorsReference = EuclideanDistanceReference(a, b);

            Assert.IsTrue(Math.Abs(alignedVectorsResult - alignedVectorsReference) < epsilon);
        }

        [TestMethod]
        public void CosineDistanceTest()
        {
            var vectors = Utils.RandomVectors(127, 2);
            var a = vectors[0];
            var b = vectors[1];
            float epsilon = 1e-6f;

            var oddVectorsResult = Metrics.CosineMetric.Compute(a, b);
            var oddVectorsReference = CosineDistanceReference(a, b);

            Assert.IsTrue(Math.Abs(oddVectorsResult - oddVectorsReference) < epsilon);

            vectors = Utils.RandomVectors(128, 2);
            a = vectors[0];
            b = vectors[1];

            var alignedVectorsResult = Metrics.CosineMetric.Compute(a, b);
            var alignedVectorsReference = CosineDistanceReference(a, b);

            Assert.IsTrue(Math.Abs(alignedVectorsResult - alignedVectorsReference) < epsilon);
        }

        [TestMethod]
        public void UnitCosineDistanceTest()
        {
            var vectors = Utils.RandomVectors(127, 2);
            var a = vectors[0];
            var b = vectors[1];
            Utils.Normalize(a);
            Utils.Normalize(b);

            float epsilon = 1e-6f;
            var oddVectorsResult = Metrics.CosineMetric.UnitCompute(a, b);
            var oddVecorsReference = UnitCosineDistanceReference(a, b);

            Assert.IsTrue(Math.Abs(oddVectorsResult - oddVecorsReference) < epsilon);

            vectors = Utils.RandomVectors(128, 2);
            a = vectors[0];
            b = vectors[1];
            Utils.Normalize(a);
            Utils.Normalize(b);

            var alignedVectorsResult = Metrics.CosineMetric.UnitCompute(a, b);
            var alignedVectorsReference = UnitCosineDistanceReference(a, b);

            Assert.IsTrue(Math.Abs(alignedVectorsResult - alignedVectorsReference) < epsilon);
        }

        public static float SquareEuclideanDistanceReference(float[] a, float[] b)
        {
            // Compare SIMD reductions against a higher-precision scalar sum.
            double result = 0;
            for (int i = 0; i < a.Length; i++)
            {
                double diff = (double)a[i] - b[i];
                result += diff * diff;
            }
            return (float)result;
        }

        public static float EuclideanDistanceReference(float[] a, float[] b)
        {
            return MathF.Sqrt(SquareEuclideanDistanceReference(a, b));
        }

        public static float CosineDistanceReference(float[] a, float[] b)
        {
            float dot = 0f;
            float normA = 0f;
            float normB = 0f;
            for (int i = 0; i < a.Length; i++)
            {
                dot += a[i] * b[i];
                normA += a[i] * a[i];
                normB += b[i] * b[i];
            }

            float denom = (float)(Math.Sqrt(normA) * Math.Sqrt(normB));
            if (denom < 1e-30f)
                return 1f;
            return 1f - dot / denom;
        }

        public static float UnitCosineDistanceReference(float[] a, float[] b)
        {
            float result = 0;
            for (int i = 0; i < a.Length; i++)
            {
                result += a[i] * b[i];
            }
            return 1 - result;
        }
    }
}
