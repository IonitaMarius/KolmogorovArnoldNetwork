using System.Runtime.CompilerServices;

namespace KolmogorovArnoldNetwork
{
    public static class Logger
    {
        private static readonly object _lock = new();
        private static string? _logFilePath;
        private static LogLevel _currentLevel = LogLevel.Info;
        private static bool _writeToConsole = true;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Initialize(string? logFilePath = null, LogLevel level = LogLevel.Info, bool consoleOutput = true)
        {
            _logFilePath = logFilePath ?? $"training_log_{DateTime.Now:yyyyMMdd_HHmmss}.txt";
            _currentLevel = level;
            _writeToConsole = consoleOutput;
            Log(LogLevel.Info, "=== Training started ===");
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Log(LogLevel level, string message)
        {
            if (level > _currentLevel) return;
            string timestamp = DateTime.Now.ToString("HH:mm:ss.fff");
            string line = $"[{timestamp}] [{level}] {message}";
            lock (_lock)
            {
                if (_writeToConsole) Console.WriteLine(line);
                if (_logFilePath != null)
                    File.AppendAllText(_logFilePath, line + Environment.NewLine);
            }
        }

        public static void Info(string msg) => Log(LogLevel.Info, msg);
        public static void Error(string msg) => Log(LogLevel.Error, msg);
        public static void Verbose(string msg) => Log(LogLevel.Verbose, msg);
    }
}
