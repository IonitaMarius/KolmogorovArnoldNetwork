using System.Runtime.CompilerServices;

namespace KolmogorovArnoldNetwork
{
    public static class BSpline
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void ComputeBasisAndDeriv(float xNorm, float stepInv, int G, Span<float> values, Span<float> derivs)
        {
            float baseArg = xNorm * stepInv;
            for (int k = 0; k < G; k++)
            {
                float arg = baseArg - k;
                float ax = MathF.Abs(arg);
                if (ax < 1f)
                {
                    values[k] = 2f / 3f - ax * ax + 0.5f * ax * ax * ax;
                    derivs[k] = (-2f * arg + 1.5f * arg * ax) * stepInv;
                }
                else if (ax < 2f)
                {
                    float diff = 2f - ax;
                    values[k] = (1f / 6f) * diff * diff * diff;
                    float dVdarg = -0.5f * diff * diff * (arg < 0 ? -1f : 1f);
                    derivs[k] = dVdarg * stepInv;
                }
                else
                {
                    values[k] = 0f;
                    derivs[k] = 0f;
                }
            }
        }
    }
}
