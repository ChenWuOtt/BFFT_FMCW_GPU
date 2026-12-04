#include "MatlabManager.h"
#include "MatlabDataArray.hpp"
#include <algorithm>
#include <vector>
#include <memory>
#include <string>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

MatlabManager::MatlabManager()
{
    Start();
}

MatlabManager::~MatlabManager()
{
    Stop();
}

void MatlabManager::CaptureEnginePid()
{
    enginePid_ = 0;
    if (!matlabPtr)
        return;
    try
    {
        // feature('GetPid') → this Engine MATLAB.exe PID (not the desktop IDE).
        matlabPtr->eval(
            u"bfft_engine_pid = double(feature('GetPid'));");
        matlab::data::Array raw = matlabPtr->getVariable(u"bfft_engine_pid");
        if (raw.getNumberOfElements() == 0)
            return;

        double v = 0.0;
        if (raw.getType() == matlab::data::ArrayType::DOUBLE)
            v = static_cast<matlab::data::TypedArray<double>>(raw)[0];
        else if (raw.getType() == matlab::data::ArrayType::SINGLE)
            v = static_cast<double>(
                static_cast<matlab::data::TypedArray<float>>(raw)[0]);
        else if (raw.getType() == matlab::data::ArrayType::INT64)
            v = static_cast<double>(
                static_cast<matlab::data::TypedArray<int64_t>>(raw)[0]);
        else if (raw.getType() == matlab::data::ArrayType::UINT64)
            v = static_cast<double>(
                static_cast<matlab::data::TypedArray<uint64_t>>(raw)[0]);
        else if (raw.getType() == matlab::data::ArrayType::INT32)
            v = static_cast<double>(
                static_cast<matlab::data::TypedArray<int32_t>>(raw)[0]);

        if (v > 0.0 && v < 4294967295.0)
            enginePid_ = static_cast<unsigned long>(v);
    }
    catch (const std::exception& ex)
    {
        std::cerr << "MatlabManager: could not read Engine PID (" << ex.what()
                  << "); orphan-console force-kill disabled." << std::endl;
        enginePid_ = 0;
    }
    catch (...)
    {
        enginePid_ = 0;
    }
}

void MatlabManager::ForceKillEngineProcess()
{
#ifdef _WIN32
    if (enginePid_ == 0)
        return;

    HANDLE h = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, enginePid_);
    if (!h)
    {
        enginePid_ = 0;
        return;
    }

    // If terminateEngineClient already reaped it, wait returns quickly.
    const DWORD wait = WaitForSingleObject(h, 2000);
    if (wait == WAIT_TIMEOUT)
    {
        std::cout << "Engine MATLAB.exe (PID " << enginePid_
                  << ") still alive after client terminate; force-closing "
                     "to avoid orphan blank CMD..."
                  << std::endl;
        TerminateProcess(h, 1);
        WaitForSingleObject(h, 3000);
    }
    CloseHandle(h);
    enginePid_ = 0;
#else
    enginePid_ = 0;
#endif
}

void MatlabManager::Start()
{
    if (matlabPtr)
        return;

    std::cout << "Starting dedicated MATLAB Engine (out-of-process, -nodesktop)..."
              << std::endl;

    // Dedicated child MATLAB process. Do NOT use connectMATLAB() — that would
    // attach to (or create) a shared session and can take over an already-open
    // desktop IDE. Do NOT pass -desktop.
    //
    // -nodesktop / -nosplash: Engine-only process with figure windows, no IDE.
    // Explicit OUT_OF_PROCESS (R2026a+): never in-process into this app.
    const std::vector<matlab::engine::String> opts = {
        u"-nodesktop",
        u"-nosplash"
    };

    matlabPtr = matlab::engine::startMATLAB(
        matlab::engine::MATLABApplicationMode::OUT_OF_PROCESS,
        opts);
    engineClientActive_ = true;

    // Tag this Engine session (figures use an "Engine" window Name separately).
    matlabPtr->eval(u"setappdata(groot,'BFFT_FMCW_GPU_ENGINE',true);");
    CaptureEnginePid();

    if (enginePid_ != 0)
        std::cout << "MATLAB Engine started (dedicated PID " << enginePid_
                  << "; desktop IDE untouched)." << std::endl;
    else
        std::cout << "MATLAB Engine started (dedicated process; desktop IDE untouched)."
                  << std::endl;
}

void MatlabManager::Stop()
{
    if (matlabPtr)
    {
        std::cout << "Stopping MATLAB Engine..." << std::endl;
        try
        {
            // Close figures first so the process is willing to exit.
            matlabPtr->eval(u"try, close all force; catch, end");
        }
        catch (...)
        {
            // Best-effort close; still tear down the process below.
        }

        // Destructor calls cpp_engine_terminate_matlab_v2 for OUT_OF_PROCESS.
        matlabPtr.reset();
    }

    // MathWorks guidance (.NET/C++): after disposing the Engine, call
    // terminateEngineClient() so out-of-process runtime / console helpers
    // are released. Without this, Windows often leaves a blank CMD window.
    // Note: cannot startMATLAB again in this process afterward.
    if (engineClientActive_)
    {
        try
        {
            matlab::engine::terminateEngineClient();
        }
        catch (...)
        {
        }
        engineClientActive_ = false;
        std::cout << "MATLAB Engine client terminated." << std::endl;
    }

    // R2026a on Windows can leave a headless MATLAB.exe (-NamedPipeHandle)
    // plus blank console after client terminate. Force-kill only *our* PID.
    ForceKillEngineProcess();
}

void MatlabManager::EnsureRunning() const
{
    if (!matlabPtr)
        throw std::runtime_error("MatlabManager: Engine is not running (call Start first).");
}

void MatlabManager::PlotSignal(const std::vector<float>& yIF, size_t StartSample, size_t NPlot)
{
    EnsureRunning();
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
        u"set(gcf,'Name','BFFT_FMCW_GPU Engine — signal','NumberTitle','off');"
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
    EnsureRunning();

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
    // Figure name marks this as Engine-owned (not the desktop IDE).
    matlabPtr->eval(
        u"figure(6); clf;"
        u"set(gcf, 'Color', 'w', 'Name', 'BFFT_FMCW_GPU Engine — B-FFT vs FFT', 'NumberTitle', 'off');"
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

    std::cout << "MATLAB Engine figure(6) comparison plot ready." << std::endl;
}

void MatlabManager::SetVariable(const std::u16string& name, const matlab::data::Array& value)
{
    EnsureRunning();
    matlabPtr->setVariable(name, value);
}

matlab::data::Array MatlabManager::GetVariable(const std::u16string& name)
{
    EnsureRunning();
    return matlabPtr->getVariable(name);
}

void MatlabManager::Eval(const std::u16string& command)
{
    EnsureRunning();
    matlabPtr->eval(command);
}
