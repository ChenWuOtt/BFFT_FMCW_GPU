#pragma once

#include <vector>
#include <complex>
#include <memory>
#include <string>
#include "MatlabEngine.hpp"

// Owns a dedicated out-of-process MATLAB Engine session for plotting.
// Never uses connectMATLAB / shared desktop sessions — an already-open
// MATLAB IDE is left alone. Call Stop() (or destroy) to shut the Engine
// down and release client resources (helps avoid leftover blank CMD windows).
class MatlabManager
{
public:

    MatlabManager();
    ~MatlabManager();

    MatlabManager(const MatlabManager&) = delete;
    MatlabManager& operator=(const MatlabManager&) = delete;

    // Start a new dedicated Engine process (-nodesktop, -nosplash, OUT_OF_PROCESS).
    // No-op if already running. Throws matlab::engine::EngineException on failure.
    void Start();

    // Close figures, destroy the Engine process, then terminateEngineClient().
    // Safe to call more than once. After Stop(), Start() cannot restart the
    // client in this process (MathWorks API limitation).
    void Stop();

    bool IsRunning() const { return static_cast<bool>(matlabPtr); }

    void PlotSignal(const std::vector<float>& yIF, size_t StartSample, size_t NPlot);

    // Section-6 live figure: B-FFT Y vs standard FFT Z (3 subplots).
    // fMinMHz/fMaxMHz select the display band (full IF, not the old 300–323 truncation).
    // If pngPath is non-empty, also exportgraphics to that PNG.
    void PlotBfftComparison(
        const std::vector<std::complex<float>>& Y,
        const std::vector<std::complex<float>>& Z,
        double Fs,
        double relL2,
        const std::string& pngPath = "",
        double fMinMHz = 300.0,
        double fMaxMHz = 335.0);

    void SetVariable(const std::u16string& name, const matlab::data::Array& value);
    matlab::data::Array GetVariable(const std::u16string& name);
    void Eval(const std::u16string& command);

private:

    void EnsureRunning() const;
    void CaptureEnginePid();
    void ForceKillEngineProcess();

    std::unique_ptr<matlab::engine::MATLABEngine> matlabPtr;
    bool engineClientActive_ = false;
    // Windows: PID of the dedicated Engine MATLAB.exe (0 = unknown).
    unsigned long enginePid_ = 0;
};
