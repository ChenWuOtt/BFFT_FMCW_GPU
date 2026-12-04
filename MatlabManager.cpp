#include "MatlabManager.h"
#include "MatlabDataArray.hpp"
#include <algorithm>
#include <vector>
#include <memory>
#include <string>
#include <cmath>
#include <iostream>
#include <iomanip>

MatlabManager::MatlabManager()
{
    std::cout << "Starting MATLAB..." << std::endl;
    matlabPtr = matlab::engine::startMATLAB();
    std::cout << "MATLAB Started" << std::endl;
}

void MatlabManager::PlotSignal(const std::vector<float>& yIF, size_t StartSample, size_t NPlot)
{
    std::cout << "PlotSignal called" << std::endl;

    if (StartSample >= yIF.size())
        return;
    NPlot = std::min(NPlot, yIF.size() - StartSample);
    if (NPlot == 0)
        return;

    matlab::data::ArrayFactory factory;

    matlab::data::buffer_ptr_t<float> samples(const_cast<float*>(yIF.data() + StartSample), [](float*) {});
    matlab::data::TypedArray<float> matlabArray =
        factory.createArrayFromBuffer<float>({ NPlot, 1 }, std::move(samples));

    std::vector<double> sampleIndex(NPlot);
    for (size_t i = 0; i < NPlot; ++i)
        sampleIndex[i] = static_cast<double>(StartSample + i);
    matlab::data::TypedArray<double> xArray =
        factory.createArray<double>({ NPlot, 1 }, sampleIndex.data(), sampleIndex.data() + NPlot);

    matlabPtr->setVariable(u"xPlot", xArray);
    matlabPtr->setVariable(u"yPlot", matlabArray);
    matlabPtr->eval(
        u"figure(1);"
        u"plot(xPlot, yPlot);"
        u"grid on;"
        u"xlabel('Sample');"
        u"ylabel('Amplitude');");
}

void MatlabManager::PlotBfftComparison(
    const std::vector<std::complex<float>>& Y,
    const std::vector<std::complex<float>>& Z,
    double Fs,
    double relL2,
    const std::string& pngPath,
    double fMinMHz,
    double fMaxMHz)
{
    if (Y.size() != Z.size() || Y.empty())
    {
        std::cerr << "PlotBfftComparison: empty or mismatched Y/Z" << std::endl;
        return;
    }

    const size_t N = Y.size();
    std::cout << std::scientific << "PlotBfftComparison: N=" << N
              << " Fs=" << Fs << " relL2=" << relL2 << std::endl;

    // Full-spectrum peak for normalization (same as MATLAB Y/max(abs(Y))).
    float maxAbsY = 0.f;
    float maxAbsZ = 0.f;
    for (size_t i = 0; i < N; ++i)
    {
        maxAbsY = std::max(maxAbsY, std::abs(Y[i]));
        maxAbsZ = std::max(maxAbsZ, std::abs(Z[i]));
    }
    if (maxAbsY < 1e-30f)
        maxAbsY = 1.f;
    if (maxAbsZ < 1e-30f)
        maxAbsZ = 1.f;

    // Ship bins in the display window (default covers full IF:
    // ~300 MHz to carrier+~27 MHz BW + margin ≈ 335 MHz).
    if (fMaxMHz <= fMinMHz)
    {
        fMinMHz = 300.0;
        fMaxMHz = 335.0;
    }
    const double dfMHz = Fs / static_cast<double>(N) / 1.0e6;
    size_t i0 = static_cast<size_t>(std::floor(fMinMHz / dfMHz));
    size_t i1 = static_cast<size_t>(std::ceil(fMaxMHz / dfMHz));
    const size_t iHalf = N / 2;
    if (i0 > iHalf)
        i0 = iHalf;
    if (i1 > iHalf)
        i1 = iHalf;
    if (i1 <= i0)
        i1 = std::min(i0 + 1, iHalf);
    const size_t nPlot = i1 - i0 + 1;

    std::vector<double> fMHz(nPlot);
    std::vector<std::complex<float>> Yband(nPlot);
    std::vector<std::complex<float>> Zband(nPlot);
    for (size_t j = 0; j < nPlot; ++j)
    {
        const size_t i = i0 + j;
        fMHz[j] = static_cast<double>(i) * dfMHz;
        Yband[j] = Y[i] / maxAbsY;
        Zband[j] = Z[i] / maxAbsZ;
    }

    std::cout << "Plot band: " << fMinMHz << "-" << fMaxMHz << " MHz ("
              << nPlot << " bins, df=" << dfMHz << " MHz), N=" << N << std::endl;

    matlab::data::ArrayFactory factory;

    auto yArr = factory.createArray<std::complex<float>>(
        { nPlot, 1 }, Yband.data(), Yband.data() + nPlot);
    auto zArr = factory.createArray<std::complex<float>>(
        { nPlot, 1 }, Zband.data(), Zband.data() + nPlot);
    auto fArr = factory.createArray<double>(
        { nPlot, 1 }, fMHz.data(), fMHz.data() + nPlot);

    matlabPtr->setVariable(u"Y_norm", yArr);
    matlabPtr->setVariable(u"Z_norm", zArr);
    matlabPtr->setVariable(u"Nfff", fArr);
    matlabPtr->setVariable(u"rel_l2_err", factory.createScalar(relL2));
    matlabPtr->setVariable(u"N_fft", factory.createScalar(static_cast<double>(N)));
    matlabPtr->setVariable(u"fMinMHz", factory.createScalar(fMinMHz));
    matlabPtr->setVariable(u"fMaxMHz", factory.createScalar(fMaxMHz));

    // Same section-6 layout; data already band-limited + normalized.
    matlabPtr->eval(
        u"figure(6); clf;"
        u"set(gcf, 'Color', 'w', 'Name', 'B-FFT vs FFT (Engine)');"
        u"ae1 = subplot(3,1,1);"
        u"plot(Nfff, real(Z_norm), 'r', 'LineWidth', 1.0); hold on; grid on;"
        u"plot(Nfff, real(Y_norm) - 0.1, 'b', 'LineWidth', 0.8); hold off;"
        u"ylabel('Normalized Real Part');"
        u"title(sprintf('B-FFT vs. Standard FFT Comparison (Rel L2 Error = %.2e, N = %g)', rel_l2_err, N_fft));"
        u"legend('Standard FFT (Z)', 'B-FFT (Y, offset -0.1)', 'Location', 'northeast');"
        u"ae2 = subplot(3,1,2);"
        u"plot(Nfff, imag(Z_norm), 'r', 'LineWidth', 1.0); hold on; grid on;"
        u"plot(Nfff, imag(Y_norm) - 0.1, 'b', 'LineWidth', 0.8); hold off;"
        u"ylabel('Normalized Imag Part');"
        u"legend('Standard FFT (Z)', 'B-FFT (Y, offset -0.1)', 'Location', 'northeast');"
        u"ae3 = subplot(3,1,3);"
        u"plot(Nfff, 20*log10(abs(Z_norm) + eps), 'r', 'LineWidth', 1.0); hold on; grid on;"
        u"plot(Nfff, 20*log10(abs(Y_norm) + eps) - 2, 'b', 'LineWidth', 0.8); hold off;"
        u"ylim([-40 0]);"
        u"ylabel('Magnitude (dB)');"
        u"xlabel('Frequency (MHz)');"
        u"legend('Standard FFT (Z)', 'B-FFT (Y, offset -2 dB)', 'Location', 'northeast');"
        u"linkaxes([ae1 ae2 ae3], 'x');"
        u"xlim([fMinMHz fMaxMHz]);"
        u"drawnow;");

    if (!pngPath.empty())
    {
        std::string pathFwd = pngPath;
        for (char& c : pathFwd)
        {
            if (c == '\\')
                c = '/';
        }
        const std::u16string uPath(pathFwd.begin(), pathFwd.end());
        matlabPtr->eval(u"exportgraphics(gcf, '" + uPath + u"', 'Resolution', 150);");
        std::cout << "Exported Engine figure PNG: " << pngPath << std::endl;
    }

    std::cout << "MATLAB figure(6) comparison plot ready." << std::endl;
}

void MatlabManager::SetVariable(const std::u16string& name, const matlab::data::Array& value)
{
    matlabPtr->setVariable(name, value);
}

matlab::data::Array MatlabManager::GetVariable(const std::u16string& name)
{
    return matlabPtr->getVariable(name);
}

void MatlabManager::Eval(const std::u16string& command)
{
    matlabPtr->eval(command);
}
