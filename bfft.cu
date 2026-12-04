#include "bfft.h"
#include "bfft_common.cuh"
#include "cuda_intellisense.h"

#include <chrono>
#include <cmath>
#include <complex>
#include <device_launch_parameters.h>

// ---------------------------------------------------------------------------
// Path 1 — current per-timeslot loop (KEEP)
// ---------------------------------------------------------------------------

__global__ void multiplySlotByW(
    const float* __restrict__ b,
    const cufftComplex* __restrict__ W,
    cufftComplex* __restrict__ work,
    int M,
    int K)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * K;
    if (idx >= total)
        return;
    const int m = idx % M;
    const float bv = b[m];
    const cufftComplex w = W[idx];
    work[idx].x = bv * w.x;
    work[idx].y = bv * w.y;
}

__global__ void applyTwiddleAccumulate(
    const cufftComplex* __restrict__ work,
    cufftComplex* __restrict__ Y,
    int M,
    int K,
    int ts)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * K;
    if (idx >= total)
        return;
    const int m = idx % M;
    const int k = idx / M;
    const cufftComplex v = work[idx];
    const double angle = -2.0 * M_PI * static_cast<double>(ts) * static_cast<double>(k)
                         / static_cast<double>(K);
    const float twx = static_cast<float>(cos(angle));
    const float twy = static_cast<float>(sin(angle));
    const float rx = v.x * twx - v.y * twy;
    const float ry = v.x * twy + v.y * twx;
    const int yIdx = m * K + k;
    Y[yIdx].x += rx;
    Y[yIdx].y += ry;
}

BfftResult RunBfftAndReference(
    const std::vector<float>& yIF,
    int N,
    int M,
    int K)
{
    if (static_cast<int>(yIF.size()) < N || N != M * K)
    {
        std::cerr << "Invalid sizes: yIF=" << yIF.size()
                  << " N=" << N << " M=" << M << " K=" << K << std::endl;
        exit(1);
    }

    BfftResult result;
    result.name = "baseline_loop";
    result.ran = true;
    result.Y.assign(static_cast<std::size_t>(N), { 0.f, 0.f });
    result.Z.assign(static_cast<std::size_t>(N), { 0.f, 0.f });

    std::vector<cufftComplex> h_in(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i)
        h_in[static_cast<std::size_t>(i)] = make_cuFloatComplex(yIF[static_cast<std::size_t>(i)], 0.f);

    std::vector<cufftComplex> h_W;
    precomputeWStaticHost(h_W, M, K, N);

    float* d_yIF = nullptr;
    cufftComplex* d_W = nullptr;
    cufftComplex* d_work = nullptr;
    cufftComplex* d_Y = nullptr;
    cufftComplex* d_in = nullptr;
    cufftComplex* d_Z = nullptr;

    const std::size_t bytesMK = static_cast<std::size_t>(M) * static_cast<std::size_t>(K) * sizeof(cufftComplex);
    const std::size_t bytesN = static_cast<std::size_t>(N) * sizeof(cufftComplex);

    CUDA_CHECK(cudaMalloc(&d_yIF, static_cast<std::size_t>(N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, bytesMK));
    CUDA_CHECK(cudaMalloc(&d_work, bytesMK));
    CUDA_CHECK(cudaMalloc(&d_Y, bytesN));
    CUDA_CHECK(cudaMalloc(&d_in, bytesN));
    CUDA_CHECK(cudaMalloc(&d_Z, bytesN));

    CUDA_CHECK(cudaMemcpy(d_yIF, yIF.data(), static_cast<std::size_t>(N) * sizeof(float),
                         cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), bytesMK, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_Y, 0, bytesN));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytesN, cudaMemcpyHostToDevice));

    cufftHandle planBatch;
    {
        int n[] = { M };
        int inembed[] = { M };
        int onembed[] = { M };
        CUFFT_CHECK(cufftPlanMany(
            &planBatch, 1, n,
            inembed, 1, M,
            onembed, 1, M,
            CUFFT_C2C, K));
    }

    cufftHandle planN;
    CUFFT_CHECK(cufftPlan1d(&planN, N, CUFFT_C2C, 1));

    const int threads = 256;
    const int blocksMK = (M * K + threads - 1) / threads;

    {
        multiplySlotByW CUDA_KERNEL_LAUNCH(blocksMK, threads) (d_yIF, d_W, d_work, M, K);
        CUFFT_CHECK(cufftExecC2C(planBatch, d_work, d_work, CUFFT_FORWARD));
        applyTwiddleAccumulate CUDA_KERNEL_LAUNCH(blocksMK, threads) (d_work, d_Y, M, K, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemset(d_Y, 0, bytesN));
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t0 = std::chrono::high_resolution_clock::now();

    for (int ts = 0; ts < K; ++ts)
    {
        multiplySlotByW CUDA_KERNEL_LAUNCH(blocksMK, threads) (d_yIF + ts * M, d_W, d_work, M, K);
        CUFFT_CHECK(cufftExecC2C(planBatch, d_work, d_work, CUFFT_FORWARD));
        applyTwiddleAccumulate CUDA_KERNEL_LAUNCH(blocksMK, threads) (d_work, d_Y, M, K, ts);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    result.bfftSeconds = std::chrono::duration<double>(t1 - t0).count();

    CUFFT_CHECK(cufftExecC2C(planN, d_in, d_Z, CUFFT_FORWARD));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t2 = std::chrono::high_resolution_clock::now();
    CUFFT_CHECK(cufftExecC2C(planN, d_in, d_Z, CUFFT_FORWARD));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t3 = std::chrono::high_resolution_clock::now();
    result.fftSeconds = std::chrono::duration<double>(t3 - t2).count();

    std::vector<cufftComplex> h_Y(static_cast<std::size_t>(N));
    std::vector<cufftComplex> h_Z(static_cast<std::size_t>(N));
    CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, bytesN, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_Z.data(), d_Z, bytesN, cudaMemcpyDeviceToHost));

    for (int i = 0; i < N; ++i)
    {
        result.Y[static_cast<std::size_t>(i)] = { h_Y[static_cast<std::size_t>(i)].x,
                                                   h_Y[static_cast<std::size_t>(i)].y };
        result.Z[static_cast<std::size_t>(i)] = { h_Z[static_cast<std::size_t>(i)].x,
                                                   h_Z[static_cast<std::size_t>(i)].y };
    }

    CUFFT_CHECK(cufftDestroy(planBatch));
    CUFFT_CHECK(cufftDestroy(planN));
    CUDA_CHECK(cudaFree(d_yIF));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_work));
    CUDA_CHECK(cudaFree(d_Y));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_Z));

    return result;
}

void CompareToReference(
    const std::vector<std::complex<float>>& Y,
    const std::vector<std::complex<float>>& Z,
    double& maxAbsErr,
    double& relL2)
{
    maxAbsErr = 0.0;
    double sumErrSq = 0.0;
    double sumZSq = 0.0;
    const std::size_t N = Y.size();
    for (std::size_t i = 0; i < N; ++i)
    {
        const std::complex<double> y(Y[i].real(), Y[i].imag());
        const std::complex<double> z(Z[i].real(), Z[i].imag());
        const double ae = std::abs(y - z);
        if (ae > maxAbsErr)
            maxAbsErr = ae;
        sumErrSq += ae * ae;
        sumZSq += std::norm(z);
    }
    relL2 = (sumZSq > 0.0) ? (std::sqrt(sumErrSq) / std::sqrt(sumZSq)) : 0.0;
}
