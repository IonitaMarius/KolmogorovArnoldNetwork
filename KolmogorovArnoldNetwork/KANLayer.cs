using System.Runtime.CompilerServices;

namespace KolmogorovArnoldNetwork
{
    public sealed class KANLayer
    {
        public int InputSize { get; }
        public int OutputSize { get; }
        public int NumCoeffs { get; }
        public float GridStep { get; }
        private float[] _coeffs;       
        private float[] _wb;           
        private float[] _ws;        
        private float[] _coeffGrad, _wbGrad, _wsGrad;
        private float[] _coeffM, _coeffV, _wbM, _wbV, _wsM, _wsV;
        private int _step;
        private float _beta1T = 1f, _beta2T = 1f;   
        private const float Beta1 = 0.9f, Beta2 = 0.999f, Eps = 1e-8f;
        private const float MaxGradNorm = 1.0f;
        private float[] _silu, _dSilu, _basis, _dbasis;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public KANLayer(int inSize, int outSize, int numCoeffs = 5, float gridStep = 0.25f)
        {
            if (inSize <= 0 || outSize <= 0 || numCoeffs <= 0)
                throw new ArgumentOutOfRangeException();
            InputSize = inSize;
            OutputSize = outSize;
            NumCoeffs = numCoeffs;
            GridStep = gridStep;
            int edgeCount = outSize * inSize;
            _coeffs = new float[edgeCount * numCoeffs];
            _wb = new float[edgeCount];
            _ws = new float[edgeCount];
            _coeffGrad = new float[edgeCount * numCoeffs];
            _wbGrad = new float[edgeCount];
            _wsGrad = new float[edgeCount];
            _coeffM = new float[edgeCount * numCoeffs];
            _coeffV = new float[edgeCount * numCoeffs];
            _wbM = new float[edgeCount];
            _wbV = new float[edgeCount];
            _wsM = new float[edgeCount];
            _wsV = new float[edgeCount];
            _silu = new float[inSize];
            _dSilu = new float[inSize];
            _basis = new float[inSize * numCoeffs];
            _dbasis = new float[inSize * numCoeffs];
            var rng = Random.Shared;
            for (int e = 0; e < edgeCount; e++)
            {
                _wb[e] = 1f;
                _ws[e] = 1f;
                int off = e * numCoeffs;
                for (int k = 0; k < numCoeffs; k++)
                    _coeffs[off + k] = (float)((rng.NextDouble() - 0.5) * 0.01);
            }

            _step = 0;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Forward(ReadOnlySpan<float> input, Span<float> output)
        {
            if (input.Length != InputSize || output.Length != OutputSize)
                throw new ArgumentException("Size mismatch");
            int inSize = InputSize, outSize = OutputSize, G = NumCoeffs;
            float stepInv = 1f / GridStep;
            for (int i = 0; i < inSize; i++)
            {
                float x = Math.Clamp(input[i], 0f, 1f);
                float sig = 1f / (1f + MathF.Exp(-x));
                float silu = x * sig;
                _silu[i] = silu;
                _dSilu[i] = sig + x * sig * (1f - sig);
                int basisOff = i * G;
                BSpline.ComputeBasisAndDeriv(x, stepInv, G, _basis.AsSpan(basisOff, G), _dbasis.AsSpan(basisOff, G));
            }
            output.Clear();
            for (int j = 0; j < outSize; j++)
            {
                float sum = 0f;
                int edgeBase = j * inSize;
                for (int i = 0; i < inSize; i++)
                {
                    int edgeIdx = edgeBase + i;
                    float wb = _wb[edgeIdx];
                    float ws = _ws[edgeIdx];
                    int coeffOff = edgeIdx * G;
                    int basisOff = i * G;
                    float dot = 0f;
                    for (int k = 0; k < G; k++)
                        dot += _coeffs[coeffOff + k] * _basis[basisOff + k];
                    sum += wb * _silu[i] + ws * dot;
                }
                output[j] = sum;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Backward(ReadOnlySpan<float> outputGrad, Span<float> inputGrad, float learningRate)
        {
            if (outputGrad.Length != OutputSize || inputGrad.Length != InputSize)
                throw new ArgumentException("Size mismatch");
            int inSize = InputSize, outSize = OutputSize, G = NumCoeffs;
            Array.Clear(_coeffGrad, 0, _coeffGrad.Length);
            Array.Clear(_wbGrad, 0, _wbGrad.Length);
            Array.Clear(_wsGrad, 0, _wsGrad.Length);
            inputGrad.Clear();
            for (int j = 0; j < outSize; j++)
            {
                float gradOut = outputGrad[j];
                if (gradOut == 0f) continue;
                int edgeBase = j * inSize;
                for (int i = 0; i < inSize; i++)
                {
                    int edgeIdx = edgeBase + i;
                    float wb = _wb[edgeIdx];
                    float ws = _ws[edgeIdx];
                    float siluVal = _silu[i];
                    float dSiluVal = _dSilu[i];
                    int coeffOff = edgeIdx * G;
                    int basisOff = i * G;
                    float dot = 0f;
                    float dDot_dx = 0f; 
                    for (int k = 0; k < G; k++)
                    {
                        float c = _coeffs[coeffOff + k];
                        float b = _basis[basisOff + k];
                        dot += c * b;
                        _coeffGrad[coeffOff + k] += gradOut * ws * b;
                        dDot_dx += c * _dbasis[basisOff + k];
                    }
                    _wbGrad[edgeIdx] += gradOut * siluVal;
                    _wsGrad[edgeIdx] += gradOut * dot;
                    inputGrad[i] += gradOut * (wb * dSiluVal + ws * dDot_dx);
                }
            }
            ClipGradients(_coeffGrad);
            ClipGradients(_wbGrad);
            ClipGradients(_wsGrad);
            AdamUpdate(learningRate);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void ClipGradients(Span<float> grads)
        {
            for (int i = 0; i < grads.Length; i++)
            {
                if (grads[i] > MaxGradNorm) grads[i] = MaxGradNorm;
                else if (grads[i] < -MaxGradNorm) grads[i] = -MaxGradNorm;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void AdamUpdate(float learningRate)
        {
            _step++;
            _beta1T *= Beta1;
            _beta2T *= Beta2;
            float oneMinusBeta1T = 1f - _beta1T;
            float oneMinusBeta2T = 1f - _beta2T;
            for (int i = 0; i < _coeffs.Length; i++)
            {
                float g = _coeffGrad[i];
                _coeffM[i] = Beta1 * _coeffM[i] + (1 - Beta1) * g;
                _coeffV[i] = Beta2 * _coeffV[i] + (1 - Beta2) * g * g;
                float mHat = _coeffM[i] / oneMinusBeta1T;
                float vHat = _coeffV[i] / oneMinusBeta2T;
                _coeffs[i] -= learningRate * mHat / (MathF.Sqrt(vHat) + Eps);
            }
            for (int i = 0; i < _wb.Length; i++)
            {
                float g = _wbGrad[i];
                _wbM[i] = Beta1 * _wbM[i] + (1 - Beta1) * g;
                _wbV[i] = Beta2 * _wbV[i] + (1 - Beta2) * g * g;
                float mHat = _wbM[i] / oneMinusBeta1T;
                float vHat = _wbV[i] / oneMinusBeta2T;
                _wb[i] -= learningRate * mHat / (MathF.Sqrt(vHat) + Eps);
            }
            for (int i = 0; i < _ws.Length; i++)
            {
                float g = _wsGrad[i];
                _wsM[i] = Beta1 * _wsM[i] + (1 - Beta1) * g;
                _wsV[i] = Beta2 * _wsV[i] + (1 - Beta2) * g * g;
                float mHat = _wsM[i] / oneMinusBeta1T;
                float vHat = _wsV[i] / oneMinusBeta2T;
                _ws[i] -= learningRate * mHat / (MathF.Sqrt(vHat) + Eps);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal float[] GetDenseCoefficients()
        {
            int edgeCount = OutputSize * InputSize;
            float[] dense = new float[edgeCount * NumCoeffs];
            Array.Copy(_coeffs, dense, dense.Length);
            return dense;
        }
    }
}
