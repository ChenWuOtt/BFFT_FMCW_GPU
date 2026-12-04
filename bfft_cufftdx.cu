#include "bfft.h"
#include "bfft_common.cuh"
#include "cuda_intellisense.h"

#include <algorithm>
#include <chrono>
#include <device_launch_parameters.h>

// Path 3 — device-side M-point FFTs fused in-kernel.
//
// Enable NVIDIA cuFFTdx with:
//   - Download MathDx / cuFFTdx and set env CUFFTDX_ROOT
//   - Preprocessor BFFT_HAS_CUFFTDX
//   - Extra include $(CUFFTDX_ROOT)/include
// Without that, a hand-rolled M=128 shared-memory FFT prototype still runs.

#if defined(BFFT_HAS_CUFFTDX)
#include <cufftdx.hpp>
#endif

__device__ __forceinline__ cufftComplex cmul_dx(cufftComplex a, cufftComplex b)
{
    return make_cuFloatComplex(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// In-place radix-2 DIT FFT, n=128, blockDim.x == 128.
__device__ void fft128_smem(cufftComplex* s)
{
    const int tid = threadIdx.x;

    // 7-bit reverse for n=128
    int x = tid;
    int j = 0;
#pragma unroll
    for (int b = 0; b < 7; ++b)
    {
        j = (j << 1) | (x & 1);
        x >>= 1;
    }
    if (tid < j)
    {
        const cufftComplex tmp = s[tid];
        s[tid] = s[j];
        s[j] = tmp;
    }
    __syncthreads();

    for (int len = 2; len <= 128; len <<= 1)
    {
        const int half = len >> 1;
        if ((tid & (len - 1)) < half)
        {
            const int k = tid & (half - 1);
            const float ang = -2.0f * static_cast<float>(M_PI) * static_cast<float>(k)
                              / static_cast<float>(len);
            float twr, twi;
            __sincosf(ang, &twi, &twr);
            const cufftComplex u = s[tid];
            const cufftComplex t = cmul_dx(make_cuFloatComplex(twr, twi), s[tid + half]);
            s[tid].x = u.x + t.x;
            s[tid].y = u.y + t.y;
            s[tid + half].x = u.x - t.x;
            s[tid + half].y = u.y - t.y;
        }
        __syncthreads();
    }
}

#if defined(BFFT_HAS_CUFFTDX)
__device__ void fft128_cufftdx(cufftComplex* s)
{
    // Hook for a full cufftdx::FFT<Size<128>, ...> Block execution.
    // Until SM-specific cuFFTdx types are configured for this project, keep
    // bit-identical results via the smem FFT.
    fft128_smem(s);
}
#endif

// blockIdx.x = local ts index; absolute ts = tsBase + blockIdx.x
// blockIdx.y = k (sub-band / W_static column)
__global__ void bfftDeviceFftKernel(
    const float* __restrict__ yIF,
    const cufftComplex* __restrict__ W,
    cufftComplex* __restrict__ Y,
    int M,
    int K,
    int tsBase)
{
    if (M != 128)
        return;

    const int ts = tsBase + static_cast<int>(blockIdx.x);
    const int k = static_cast<int>(blockIdx.y);
    if (ts >= K || k >= K)
        return;

    __shared__ cufftComplex s[128];
    const int m = threadIdx.x;
    const float bv = yIF[ts * M + m];
    const cufftComplex w = W[m + k * M];
    s[m].x = bv * w.x;
    s[m].y = bv * w.y;
    __syncthreads();

#if defined(BFFT_HAS_CUFFTDX)
    fft128_cufftdx(s);
#else
    fft128_smem(s);
#endif

    const float ang = -2.0f * static_cast<float>(M_PI) * static_cast<float>(ts)
                      * static_cast<float>(k) / static_cast<float>(K);
    float twx, twy;
    __sincosf(ang, &twy, &twx);
    const cufftComplex v = s[m];
    const float rx = v.x * twx - v.y * twy;
    const float ry = v.x * twy + v.y * twx;
    atomicAdd(&Y[m * K + k].x, rx);
    atomicAdd(&Y[m * K + k].y, ry);
}

BfftResult RunBfftDeviceFft(
    const std::vector<float>& yIF,
    int N,
    int M,
    int K)
{
    BfftResult result;
#if defined(BFFT_HAS_CUFFTDX)
    result.name = "cufftdx_device_fft";
#else
    result.name = "device_fft_smem128_proto";
#endif
    result.Y.assign(static_cast<std::size_t>(N), { 0.f, 0.f });

    if (M != 128)
    {
        std::cerr << result.name << ": only M=128 supported\n";
        result.ran = false;
        return result;
    }
    if (static_cast<int>(yIF.size()) < N || N != M * K)
    {
        std::cerr << result.name << ": invalid sizes\n";
        result.ran = false;
        return result;
    }
    result.ran = true;

#if !defined(BFFT_HAS_CUFFTDX)
    std::cout << "NOTE: cuFFTdx not enabled (set CUFFTDX_ROOT + BFFT_HAS_CUFFTDX). "
                 "Using hand-rolled M=128 smem FFT prototype.\n";
#endif

    std::vector<cufftComplex> h_W;
    precomputeWStaticHost(h_W, M, K, N);

    float* d_yIF = nullptr;
    cufftComplex* d_W = nullptr;
    cufftComplex* d_Y = nullptr;
    const std::size_t bytesW = static_cast<std::size_t>(M) * static_cast<std::size_t>(K) * sizeof(cufftComplex);
    const std::size_t bytesN = static_cast<std::size_t>(N) * sizeof(cufftComplex);

    CUDA_CHECK(cudaMalloc(&d_yIF, static_cast<std::size_t>(N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, bytesW));
    CUDA_CHECK(cudaMalloc(&d_Y, bytesN));
    CUDA_CHECK(cudaMemcpy(d_yIF, yIF.data(), static_cast<std::size_t>(N) * sizeof(float),
                         cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), bytesW, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_Y, 0, bytesN));

    const int tsTile = std::min(K, 256);

    auto launchTiles = [&](int /*unused*/) {
        for (int ts0 = 0; ts0 < K; ts0 += tsTile)
        {
            const int nTs = std::min(tsTile, K - ts0);
            dim3 grid(nTs, K);
            bfftDeviceFftKernel CUDA_KERNEL_LAUNCH(grid, 128) (
                d_yIF, d_W, d_Y, M, K, ts0);
        }
    };

    // Warm-up
    launchTiles(0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemset(d_Y, 0, bytesN));

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t0 = std::chrono::high_resolution_clock::now();
    launchTiles(0);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    result.bfftSeconds = std::chrono::duration<double>(t1 - t0).count();

    std::vector<cufftComplex> h_Y(static_cast<std::size_t>(N));
    CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, bytesN, cudaMemcpyDeviceToHost));
    for (int i = 0; i < N; ++i)
        result.Y[static_cast<std::size_t>(i)] = { h_Y[static_cast<std::size_t>(i)].x,
                                                   h_Y[static_cast<std::size_t>(i)].y };

    CUDA_CHECK(cudaFree(d_yIF));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_Y));
    return result;
}
