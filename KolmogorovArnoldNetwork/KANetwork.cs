using System.Buffers;
using System.Runtime.CompilerServices;

namespace KolmogorovArnoldNetwork
{
    public sealed class KANetwork
    {
        private readonly List<KANLayer> _layers = new();
        private readonly List<float[]> _outputs = new();      
        private readonly List<float[]> _inputGrads = new();  
        private float[]? _finalGrad;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void AddLayer(KANLayer layer)
        {
            _layers.Add(layer);
            _outputs.Add(new float[layer.OutputSize]);
            _inputGrads.Add(new float[layer.InputSize]);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Forward(ReadOnlySpan<float> input, Span<float> output)
        {
            if (_layers.Count == 0)
            {
                output.Clear();
                return;
            }
            ReadOnlySpan<float> current = input;
            for (int l = 0; l < _layers.Count; l++)
            {
                _layers[l].Forward(current, _outputs[l]);
                current = _outputs[l];
            }
            current.CopyTo(output);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public float[] Forward(float[] input)
        {
            if (_layers.Count == 0) return input.ToArray();
            float[] result = new float[_layers[^1].OutputSize];
            Forward(input.AsSpan(), result.AsSpan());
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public float TrainStep(ReadOnlySpan<float> input, ReadOnlySpan<float> target, float learningRate)
        {
            if (_layers.Count == 0) throw new InvalidOperationException("No layers");
            int nLayers = _layers.Count;
            ReadOnlySpan<float> curInput = input;
            for (int l = 0; l < nLayers; l++)
            {
                _layers[l].Forward(curInput, _outputs[l]);
                curInput = _outputs[l];
            }
            int finalOutSize = _layers[^1].OutputSize;
            Span<float> finalOutput = _outputs[^1].AsSpan(0, finalOutSize);
            if (_finalGrad == null || _finalGrad.Length != finalOutSize)
                _finalGrad = new float[finalOutSize];
            float loss = 0f;
            for (int i = 0; i < finalOutSize; i++)
            {
                float diff = finalOutput[i] - target[i];
                loss += diff * diff;
                _finalGrad[i] = 2f * diff / finalOutSize;
            }
            loss /= finalOutSize;
            Span<float> curGrad = _finalGrad;
            for (int l = nLayers - 1; l >= 0; l--)
            {
                _layers[l].Backward(curGrad, _inputGrads[l], learningRate);
                curGrad = _inputGrads[l];
            }

            return loss;
        }

        public void SaveBinary(string path) { throw new NotImplementedException(); }
        public static KANetwork LoadBinary(string path) { throw new NotImplementedException(); }
    }
}
