#pragma once

#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include <cufft.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error: " << cudaGetErrorString(err) \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(1); \
        } \
    } while (0)

#define CUFFT_CHECK(call) \
    do { \
        cufftResult err = call; \
        if (err != CUFFT_SUCCESS) { \
            std::cerr << "cuFFT error: " << err \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(1); \
        } \
    } while (0)

inline void precomputeWStaticHost(std::vector<cufftComplex>& W, int M, int K, int N)
{
    W.resize(static_cast<std::size_t>(M) * static_cast<std::size_t>(K));
    for (int k = 0; k < K; ++k)
    {
        for (int m = 0; m < M; ++m)
        {
            const double angle = -2.0 * M_PI * static_cast<double>(m) * static_cast<double>(k)
                                 / static_cast<double>(N);
            W[static_cast<std::size_t>(m) + static_cast<std::size_t>(k) * static_cast<std::size_t>(M)] =
                make_cuFloatComplex(static_cast<float>(std::cos(angle)),
                                    static_cast<float>(std::sin(angle)));
        }
    }
}
