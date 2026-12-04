#pragma once

#include <vector>
#include <cstddef>

// Generate FMCW IF + AWGN matching the MATLAB reference parameters.
// Returns real samples of length at least N (full sweep); caller uses first N.
//
// Parameters match:
//   Fs=1.01e9, PW=2e-3, SB=70e7, carrier=305.1e6, Amp=1, SNR=10 dB, seed=42
std::vector<float> GenerateFmcwIfAwgn(
    double Fs,
    double PW,
    double SB,
    double carrierHz,
    float Amp,
    double snrDb,
    unsigned seed);

// Truncate / copy first N samples into a contiguous buffer.
std::vector<float> TakeFirstN(const std::vector<float>& x, std::size_t N);
