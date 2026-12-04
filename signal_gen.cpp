#include "signal_gen.h"

#include <cmath>
#include <random>
#include <iostream>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

std::vector<float> GenerateFmcwIfAwgn(
    double Fs,
    double PW,
    double SB,
    double carrierHz,
    float Amp,
    double snrDb,
    unsigned seed)
{
    // phased.FMCWWaveform Up-sweep: complex baseband chirp
    //   wBB(t) = Amp * exp(j * pi * (SB/PW) * t^2)
    // then mix to IF with carrier:
    //   wIF = Re(wBB)*cos(2*pi*fc*t) - Im(wBB)*sin(2*pi*fc*t)
    const std::size_t numSamples = static_cast<std::size_t>(PW * Fs + 0.5);
    const double beta = SB / PW;
    const double Ts = 1.0 / Fs;

    std::vector<float> wIF(numSamples);
    for (std::size_t n = 0; n < numSamples; ++n)
    {
        const double t = static_cast<double>(n) * Ts;
        const double phaseChirp = M_PI * beta * t * t;
        const double re = Amp * std::cos(phaseChirp);
        const double im = Amp * std::sin(phaseChirp);
        const double c = std::cos(2.0 * M_PI * carrierHz * t);
        const double s = std::sin(2.0 * M_PI * carrierHz * t);
        wIF[n] = static_cast<float>(re * c - im * s);
    }

    // awgn(x, SNR, 'measured'): noise power from measured signal power
    double sumSq = 0.0;
    for (float v : wIF)
        sumSq += static_cast<double>(v) * static_cast<double>(v);
    const double sigPow = sumSq / static_cast<double>(numSamples);
    const double noisePow = sigPow / std::pow(10.0, snrDb / 10.0);
    const double noiseStd = std::sqrt(noisePow);

    std::mt19937 rng(seed);
    std::normal_distribution<double> gauss(0.0, noiseStd);
    for (std::size_t n = 0; n < numSamples; ++n)
        wIF[n] += static_cast<float>(gauss(rng));

    std::cout << "Generated FMCW IF + AWGN: " << numSamples
              << " samples (Fs=" << Fs << ", PW=" << PW
              << ", SB=" << SB << ", fc=" << carrierHz
              << ", SNR=" << snrDb << " dB, seed=" << seed << ")" << std::endl;

    return wIF;
}

std::vector<float> TakeFirstN(const std::vector<float>& x, std::size_t N)
{
    if (x.size() < N)
    {
        std::cerr << "Signal shorter than N=" << N << std::endl;
        return {};
    }
    return std::vector<float>(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(N));
}
