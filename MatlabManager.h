#pragma once

#include <vector>
#include <complex>
#include <memory>
#include <string>
#include "MatlabEngine.hpp"

class MatlabManager
{
public:

    MatlabManager();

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

    std::unique_ptr<matlab::engine::MATLABEngine> matlabPtr;
};
