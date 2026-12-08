#pragma once

#include <vector>
#include <complex>
#include <cstddef>
#include <string>

// GPU B-FFT using Section 3 symbols (Wu et al., Electronics 2022, 11, 1018):
//   N = K*M, n = u + k*M, v = K*r + m
//   y(n,m) = x(n) W_N^{n m}; K independent M-point FFTs; X(v) = sum_k Y_k(v)

struct BfftResult
{
    std::vector<std::complex<float>> Y; // B-FFT spectrum
    std::vector<std::complex<float>> Z; // reference N-point FFT (filled by baseline runner)
    double bfftSeconds = 0.0;
    double fftSeconds = 0.0;
    std::string name;
    bool ran = false;
};

// Path 1: 3-stream pipeline. Slot k+1 multiply, slot k M-point FFT, and slot k-1
// twiddle/accumulate run together. Accumulate stays ordered on one stream.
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
