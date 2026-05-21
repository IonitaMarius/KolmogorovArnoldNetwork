using KolmogorovArnoldNetwork;
using System.Runtime.CompilerServices;

class Program
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    static void Main()
    {
        Logger.Initialize(level: LogLevel.Info, consoleOutput: true);
        var net = new KANetwork();
        net.AddLayer(new KANLayer(1, 16, numCoeffs: 10, gridStep: 1f / 9f));
        net.AddLayer(new KANLayer(16, 1, numCoeffs: 10, gridStep: 1f / 9f));
        Random rng = new Random(42);
        float learningRate = 0.001f;
        int epochs = 10000;
        float maxX = 2 * MathF.PI;
        int samplesPerEpoch = 3000;
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            float totalLoss = 0f;
            for (int s = 0; s < samplesPerEpoch; s++)
            {
                float x = (float)(rng.NextDouble() * maxX);
                float xNorm = x / maxX;
                float target = MathF.Sin(x);
                float loss = net.TrainStep(new[] { xNorm }, new[] { target }, learningRate);
                totalLoss += loss;
            }
            float avgLoss = totalLoss / samplesPerEpoch;
            if (epoch % 2000 == 0)
                Logger.Info($"Epoch {epoch}, avg loss = {avgLoss:F8}");
            learningRate *= 0.999f;
        }
        float testX = 1.2f;
        float testNorm = testX / maxX;
        float pred = net.Forward(new[] { testNorm })[0];
        Logger.Info($"sin({testX}) ≈ {pred:F6}, real = {MathF.Sin(testX):F6}");
        Logger.Info("=== Training finished ===");
    }
}