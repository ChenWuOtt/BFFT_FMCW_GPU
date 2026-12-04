#pragma once

#include <vector>
#include <complex>
#include <cstddef>
#include <string>

// GPU B-FFT matching the MATLAB revised vectorized algorithm:
//   W_static[m,k] = exp(-j*2*pi*m*k/N)
//   for each TS: FFT_m(b .* W_static) along columns, * w_ts, accumulate

struct BfftResult
{
    std::vector<std::complex<float>> Y; // B-FFT spectrum
    std::vector<std::complex<float>> Z; // reference N-point FFT (filled by baseline runner)
    double bfftSeconds = 0.0;
    double fftSeconds = 0.0;
    std::string name;
    bool ran = false;
};

// Path 1 (current): per-timeslot multiply + batched K x M-pt cuFFT + twiddle/accumulate.
BfftResult RunBfftAndReference(
    const std::vector<float>& yIF,
    int N,
    int M,
    int K);

// Path 2: fused / chunked — few cuFFT launches (batch = K * chunk) + on-device twiddle/accumulate.
BfftResult RunBfftFused(
    const std::vector<float>& yIF,
    int N,
    int M,
    int K);

// Path 3: device-side M-point FFTs fused in-kernel.
// Uses cuFFTdx when built with BFFT_HAS_CUFFTDX; otherwise a hand-rolled M=128 smem FFT prototype.
BfftResult RunBfftDeviceFft(
    const std::vector<float>& yIF,
    int N,
    int M,
    int K);

// Host-side error metrics vs reference Z.
void CompareToReference(
    const std::vector<std::complex<float>>& Y,
    const std::vector<std::complex<float>>& Z,
    double& maxAbsErr,
    double& relL2);
