#include "bfft.h"
#include "bfft_common.cuh"
#include "cuda_intellisense.h"

#include <algorithm>
#include <chrono>
#include <device_launch_parameters.h>

// Path 2 — fused / chunked cuFFT:
//   For CHUNK timeslots at once:
//     1) one multiply kernel  (size M*K*CHUNK)
//     2) one cufftExecC2C with batch = K*CHUNK
//     3) one twiddle+accumulate kernel (atomics across chunk)
//   Launch count ~ 3 * ceil(K/CHUNK) instead of ~3*K.

__global__ void multiplySlotsChunk(
    const float* __restrict__ yIF,   // full length-N
    const cufftComplex* __restrict__ W, // M*K
    cufftComplex* __restrict__ work,    // [nchunk][K][M] = (c*K+k)*M + m
    int M,
    int K,
    int ts0,
    int nchunk)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * K * nchunk;
    if (idx >= total)
        return;
    const int m = idx % M;
    const int tmp = idx / M;
    const int k = tmp % K;
    const int c = tmp / K;
    const float bv = yIF[(ts0 + c) * M + m];
    const cufftComplex w = W[m + k * M];
    work[idx].x = bv * w.x;
    work[idx].y = bv * w.y;
}

__global__ void applyTwiddleAccumulateChunk(
    const cufftComplex* __restrict__ work,
    cufftComplex* __restrict__ Y,
    int M,
    int K,
    int ts0,
    int nchunk)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * K * nchunk;
    if (idx >= total)
        return;
    const int m = idx % M;
    const int tmp = idx / M;
    const int k = tmp % K;
    const int c = tmp / K;
    const int ts = ts0 + c;

    const cufftComplex v = work[idx];
    const double angle = -2.0 * M_PI * static_cast<double>(ts) * static_cast<double>(k)
                         / static_cast<double>(K);
    const float twx = static_cast<float>(cos(angle));
    const float twy = static_cast<float>(sin(angle));
    const float rx = v.x * twx - v.y * twy;
    const float ry = v.x * twy + v.y * twx;
    const int yIdx = m * K + k;
    atomicAdd(&Y[yIdx].x, rx);
    atomicAdd(&Y[yIdx].y, ry);
}

BfftResult RunBfftFused(
    const std::vector<float>& yIF,
    int N,
    int M,
    int K)
{
    BfftResult result;
    result.name = "fused_chunked_cufft";
    result.ran = true;
    result.Y.assign(static_cast<std::size_t>(N), { 0.f, 0.f });

    if (static_cast<int>(yIF.size()) < N || N != M * K)
    {
        std::cerr << "RunBfftFused: invalid sizes\n";
        result.ran = false;
        return result;
    }

    // Cap device workspace: M*K*CHUNK complex floats.
    // For N=2^15 (K=256): CHUNK=32 → 8 MiB work. For N=2^20: CHUNK=8 → 64 MiB.
    int CHUNK = 32;
    if (K >= 2048)
        CHUNK = 8;
    else if (K >= 512)
        CHUNK = 16;
    CHUNK = std::min(CHUNK, K);

    std::vector<cufftComplex> h_W;
    precomputeWStaticHost(h_W, M, K, N);

    float* d_yIF = nullptr;
    cufftComplex* d_W = nullptr;
    cufftComplex* d_work = nullptr;
    cufftComplex* d_Y = nullptr;

    const std::size_t bytesW = static_cast<std::size_t>(M) * static_cast<std::size_t>(K) * sizeof(cufftComplex);
    const std::size_t bytesWork = bytesW * static_cast<std::size_t>(CHUNK);
    const std::size_t bytesN = static_cast<std::size_t>(N) * sizeof(cufftComplex);

    CUDA_CHECK(cudaMalloc(&d_yIF, static_cast<std::size_t>(N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, bytesW));
    CUDA_CHECK(cudaMalloc(&d_work, bytesWork));
    CUDA_CHECK(cudaMalloc(&d_Y, bytesN));

    CUDA_CHECK(cudaMemcpy(d_yIF, yIF.data(), static_cast<std::size_t>(N) * sizeof(float),
                         cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), bytesW, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_Y, 0, bytesN));

    cufftHandle planFull = 0;
    cufftHandle planTail = 0;
    {
        int n[] = { M };
        int inembed[] = { M };
        int onembed[] = { M };
        CUFFT_CHECK(cufftPlanMany(
            &planFull, 1, n,
            inembed, 1, M,
            onembed, 1, M,
            CUFFT_C2C, K * CHUNK));
    }

    const int threads = 256;

    auto runChunk = [&](int ts0, int nchunk, cufftHandle plan) {
        const int total = M * K * nchunk;
        const int blocks = (total + threads - 1) / threads;
        multiplySlotsChunk CUDA_KERNEL_LAUNCH(blocks, threads) (
            d_yIF, d_W, d_work, M, K, ts0, nchunk);
        CUFFT_CHECK(cufftExecC2C(plan, d_work, d_work, CUFFT_FORWARD));
        applyTwiddleAccumulateChunk CUDA_KERNEL_LAUNCH(blocks, threads) (
            d_work, d_Y, M, K, ts0, nchunk);
    };

    // Warm-up
    {
        const int n0 = std::min(CHUNK, K);
        if (n0 == CHUNK)
            runChunk(0, n0, planFull);
        else
        {
            int n[] = { M };
            int inembed[] = { M };
            int onembed[] = { M };
            CUFFT_CHECK(cufftPlanMany(
                &planTail, 1, n, inembed, 1, M, onembed, 1, M, CUFFT_C2C, K * n0));
            runChunk(0, n0, planTail);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemset(d_Y, 0, bytesN));
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t0 = std::chrono::high_resolution_clock::now();

    for (int ts0 = 0; ts0 < K; ts0 += CHUNK)
    {
        const int nchunk = std::min(CHUNK, K - ts0);
        if (nchunk == CHUNK)
        {
            runChunk(ts0, nchunk, planFull);
        }
        else
        {
            if (planTail)
                CUFFT_CHECK(cufftDestroy(planTail));
            int n[] = { M };
            int inembed[] = { M };
            int onembed[] = { M };
            CUFFT_CHECK(cufftPlanMany(
                &planTail, 1, n, inembed, 1, M, onembed, 1, M, CUFFT_C2C, K * nchunk));
            runChunk(ts0, nchunk, planTail);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    result.bfftSeconds = std::chrono::duration<double>(t1 - t0).count();

    std::vector<cufftComplex> h_Y(static_cast<std::size_t>(N));
    CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, bytesN, cudaMemcpyDeviceToHost));
    for (int i = 0; i < N; ++i)
        result.Y[static_cast<std::size_t>(i)] = { h_Y[static_cast<std::size_t>(i)].x,
                                                   h_Y[static_cast<std::size_t>(i)].y };

    std::cout << "fused_chunked_cufft: CHUNK=" << CHUNK
              << " cuFFT launches≈" << ((K + CHUNK - 1) / CHUNK) << std::endl;

    CUFFT_CHECK(cufftDestroy(planFull));
    if (planTail)
        CUFFT_CHECK(cufftDestroy(planTail));
    CUDA_CHECK(cudaFree(d_yIF));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_work));
    CUDA_CHECK(cudaFree(d_Y));

    return result;
}
