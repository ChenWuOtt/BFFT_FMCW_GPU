#include <iostream>
#include <iomanip>
#include <fstream>
#include <cmath>
#include <complex>
#include <vector>
#include <string>
#include <algorithm>
#include <functional>
#include <limits>

#include "signal_gen.h"
#include "bfft.h"
#include "MatlabManager.h"

// 1 discarded warmup, then R timed runs (avg + min reported).
static constexpr int kTimingRuns = 10;

static bool WriteCompareCsv(
    const std::string& path,
    double Fs,
    int N,
    double relL2,
    const std::vector<std::complex<float>>& Y,
    const std::vector<std::complex<float>>& Z)
{
    std::ofstream out(path);
    if (!out)
    {
        std::cerr << "Failed to write " << path << std::endl;
        return false;
    }
    out << "Fs,N,rel_l2\n";
    out << std::scientific << std::setprecision(17)
        << Fs << "," << N << "," << relL2 << "\n";
    out << "Y_re,Y_im,Z_re,Z_im\n";
    for (int i = 0; i < N; ++i)
    {
        const auto& y = Y[static_cast<std::size_t>(i)];
        const auto& z = Z[static_cast<std::size_t>(i)];
        out << y.real() << "," << y.imag() << ","
            << z.real() << "," << z.imag() << "\n";
    }
    std::cout << "Wrote plot data: " << path << std::endl;
    return true;
}

struct TimedPathStats
{
    BfftResult sample;   // Y (+ Z for baseline) from last timed run
    double avgMs = 0.0;
    double minMs = 0.0;
    double avgFftMs = 0.0; // only meaningful for baseline
    double minFftMs = 0.0;
    int runs = 0;
    bool ok = false;
};

// 1 discarded warmup + R timed runs. Keeps spectrum from the last timed run.
static TimedPathStats TimeBfftPath(
    const char* label,
    int R,
    const std::function<BfftResult()>& runOnce,
    bool trackRefFft)
{
    TimedPathStats stats;
    std::cout << "Timing " << label << ": 1 warmup + " << R << " timed runs..." << std::endl;

    BfftResult warm = runOnce();
    if (!warm.ran)
    {
        stats.sample = std::move(warm);
        stats.ok = false;
        return stats;
    }

    double sumMs = 0.0;
    double minMs = std::numeric_limits<double>::infinity();
    double sumFft = 0.0;
    double minFft = std::numeric_limits<double>::infinity();
    BfftResult last;

    for (int i = 0; i < R; ++i)
    {
        last = runOnce();
        if (!last.ran)
        {
            stats.sample = std::move(last);
            stats.ok = false;
            return stats;
        }
        const double ms = last.bfftSeconds * 1e3;
        sumMs += ms;
        minMs = std::min(minMs, ms);
        if (trackRefFft)
        {
            const double fMs = last.fftSeconds * 1e3;
            sumFft += fMs;
            minFft = std::min(minFft, fMs);
        }
    }

    stats.sample = std::move(last);
    stats.avgMs = sumMs / static_cast<double>(R);
    stats.minMs = minMs;
    if (trackRefFft)
    {
        stats.avgFftMs = sumFft / static_cast<double>(R);
        stats.minFftMs = minFft;
    }
    stats.runs = R;
    stats.ok = true;
    return stats;
}

static void PrintTimedRow(
    const char* label,
    const TimedPathStats& s,
    const std::vector<std::complex<float>>& Z)
{
    if (!s.ok)
    {
        std::cout << std::left << std::setw(28) << label
                  << "  SKIPPED (" << s.sample.name << ")\n";
        return;
    }
    double maxAbs = 0.0, relL2 = 0.0;
    CompareToReference(s.sample.Y, Z, maxAbs, relL2);
    std::cout << std::left << std::setw(28) << label
              << "  avg=" << std::fixed << std::setprecision(3) << s.avgMs << " ms"
              << "  min=" << s.minMs << " ms"
              << "  maxAbs=" << std::scientific << std::setprecision(3) << maxAbs
              << "  relL2=" << relL2
              << std::endl;
}

int main()
{
    std::cout << "=== BFFT_FMCW_GPU: multi-path B-FFT (baseline / fused / device-FFT) ===" << std::endl;

    const int N = 1 << 15;          // 2^15 (set 1<<20 for full-size)
    const int M = 128;
    const int K = N / M;
    const double Fs = 1.01e9;
    const double PW = 2e-3;
    const double SB = 70e7;
    const double carrier1 = 305.1e6;
    const float Amp1 = 1.f;
    const double SNR = 20.0;
    const unsigned seed = 42;

    std::cout << "N=" << N << " M=" << M << " K=" << K
              << "  timing: 1 warmup + R=" << kTimingRuns << std::endl;

    std::vector<float> yFull = GenerateFmcwIfAwgn(Fs, PW, SB, carrier1, Amp1, SNR, seed);
    std::vector<float> yIF = TakeFirstN(yFull, static_cast<std::size_t>(N));
    if (yIF.empty())
        return 1;

    TimedPathStats baseline = TimeBfftPath(
        "baseline_loop", kTimingRuns,
        [&]() { return RunBfftAndReference(yIF, N, M, K); },
        /*trackRefFft=*/true);

    TimedPathStats fused = TimeBfftPath(
        "fused_chunked_cufft", kTimingRuns,
        [&]() { return RunBfftFused(yIF, N, M, K); },
        false);

    TimedPathStats deviceFft = TimeBfftPath(
        "device_fft / cuFFTdx", kTimingRuns,
        [&]() { return RunBfftDeviceFft(yIF, N, M, K); },
        false);

    if (!baseline.ok)
    {
        std::cerr << "Baseline path failed; cannot compare.\n";
        return 1;
    }

    std::cout << "\n--- Averaged path comparison vs reference Z ---"
              << " (R=" << kTimingRuns << ", 1 warmup discarded each)\n";
    PrintTimedRow("1) baseline_loop", baseline, baseline.sample.Z);
    std::cout << std::left << std::setw(28) << "   ref N-point FFT"
              << "  avg=" << std::fixed << std::setprecision(3) << baseline.avgFftMs << " ms"
              << "  min=" << baseline.minFftMs << " ms" << std::endl;
    PrintTimedRow("2) fused_chunked_cufft", fused, baseline.sample.Z);
    PrintTimedRow("3) device_fft / cuFFTdx", deviceFft, baseline.sample.Z);

    double maxAbs = 0.0, relL2 = 0.0;
    CompareToReference(baseline.sample.Y, baseline.sample.Z, maxAbs, relL2);

    if (N <= (1 << 16))
        WriteCompareCsv("bfft_compare_data.csv", Fs, N, relL2,
                        baseline.sample.Y, baseline.sample.Z);
    else
        std::cout << "Skipping full CSV dump for N=" << N << std::endl;

    const double carrierMHz = carrier1 / 1e6;
    const double ifBwMHz = 27.0;
    const double fMinPlot = 300.0;
    const double fMaxPlot = carrierMHz + ifBwMHz + 3.0;

    MatlabManager matlabMgr;
    matlabMgr.PlotBfftComparison(baseline.sample.Y, baseline.sample.Z, Fs, relL2,
                                 "bfft-vs-fft-comparison.png", fMinPlot, fMaxPlot);

    matlabMgr.Eval(u"fig_ok = isgraphics(6) && strcmp(get(6,'Type'),'figure');");
    matlab::data::TypedArray<bool> figOk = matlabMgr.GetVariable(u"fig_ok");
    if (figOk[0])
        std::cout << "Confirmed: dedicated MATLAB Engine figure(6) is open." << std::endl;

    std::cout << "Press ENTER to stop the Engine and exit "
                 "(desktop MATLAB IDE is not touched)..." << std::endl;
    std::cin.get();
    // Explicit Stop: closes figures, kills the Engine process, then
    // terminateEngineClient() so Windows does not leave a blank MATLAB CMD.
    matlabMgr.Stop();
    std::cout << "=== Done ===" << std::endl;
    return 0;
}
