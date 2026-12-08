#include "bfft.h"
#include "bfft_common.cuh"
#include "cuda_intellisense.h"

#include <chrono>
#include <cmath>
#include <complex>
#include <device_launch_parameters.h>


// Section 3 symbols (Wu et al., Electronics 2022, 11, 1018):
//   N = K*M
//   k : time-slot index           (0 ... K-1)
//   u : local sample index        (0 ... M-1)
//   m : frequency-block index     (0 ... K-1)
//   r : M-point FFT bin           (0 ... M-1)
//   n = u + k*M
//   v = K*r + m
//   W_N^{n m} = exp(-j 2 pi n m / N)
// Eq. (7): y(n, m) = x(n) W_N^{n m} = x(n) W_N^{m u} W_N^{m k M}
// W_N^{m k M} does not depend on u, so it is applied after the M-point FFT.
// Eq. (9): Y_k(v) = sum_u y(n, m) W_M^{r u}
// Eqs. (5), (10): X(v) = sum_k Y_k(v)
//
// The three steps for one slot must stay in order, but consecutive slots overlap:
//   streamMul: x(u+kM)*W_N^{m u} for slot k, then k+1, ...
//   streamFft: M-point FFTs for slot k while multiply works on a later slot
//   streamAcc: W_N^{m k M} and X(v) += Y_k(v), in slot order (same bins)

__global__ void multiplySlotByW(
    const float* __restrict__ x_slot,          // x(u + k*M) for the current time-slot k
    const cufftComplex* __restrict__ W,        // W_N^{m*u}, layout W[m*M + u]
    cufftComplex* __restrict__ work,           // x(n) * W_N^{m*u}, FFT along u
    int M,
    int K)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * K;
    if (idx >= total) return;

    const int u = idx % M;
    const int m = idx / M;
    const int wu = m * M + u;

    const float x_val = x_slot[u];
    const cufftComplex w = W[wu];             // W_N^{m*u}

    // u-dependent part of eq. (7). W_N^{m*k*M} is applied in applyTwiddleAccumulate.
    work[wu].x = x_val * w.x;
    work[wu].y = x_val * w.y;
}

__global__ void applyTwiddleAccumulate(
    const cufftComplex* __restrict__ work,     // M-point FFT over u: bin r of block m
    cufftComplex* __restrict__ X,              // accumulated spectrum X(v)
    int M,
    int K,
    int k)                                     // current time-slot (paper's k)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * K;
    if (idx >= total) return;

    const int r = idx % M;
    const int m = idx / M;

    // cuFFT bin r is eq. (9) without the u-independent factor W_N^{m*k*M}.
    const cufftComplex Yk_partial = work[m * M + r];

    // W_N^{(k*M)*m} = exp(-j 2 pi k m / K), since N = K*M
    const double angle = -2.0 * M_PI * static_cast<double>(k) * static_cast<double>(m)
        / static_cast<double>(K);
    const float twx = static_cast<float>(cos(angle));
    const float twy = static_cast<float>(sin(angle));

    const float rx = Yk_partial.x * twx - Yk_partial.y * twy;
    const float ry = Yk_partial.x * twy + Yk_partial.y * twx;

    const int v = K * r + m;                   // eq. (6): v = K*r + m
    X[v].x += rx;                              // eqs. (5), (10): X(v) += Y_k(v)
    X[v].y += ry;
}

BfftResult RunBfftAndReference(
    const std::vector<float>& x,               // time-domain samples x(n), n = 0...N-1
    int N,
    int M,
    int K)
{
    if (static_cast<int>(x.size()) < N || N != M * K)
    {
        std::cerr << "Invalid sizes: x=" << x.size()
            << " N=" << N << " M=" << M << " K=" << K << std::endl;
        exit(1);
    }

    BfftResult result;
    result.name = "baseline_loop";
    result.ran = true;
    result.Y.assign(static_cast<std::size_t>(N), { 0.f, 0.f });   // BFFT result X(v)
    result.Z.assign(static_cast<std::size_t>(N), { 0.f, 0.f });   // reference FFT

    // Host buffers
    std::vector<cufftComplex> h_x(static_cast<std::size_t>(N));
    for (int n = 0; n < N; ++n)
        h_x[static_cast<std::size_t>(n)] = make_cuFloatComplex(x[static_cast<std::size_t>(n)], 0.f);

    std::vector<cufftComplex> h_W;
    precomputeWStaticHost(h_W, M, K, N);       // W[m*M + u] = W_N^{m*u}

    // Device pointers
    float* d_x = nullptr;
    cufftComplex* d_W = nullptr;
    cufftComplex* d_work = nullptr;
    cufftComplex* d_X = nullptr;               // accumulated X(v)
    cufftComplex* d_in = nullptr;
    cufftComplex* d_Z = nullptr;

    const std::size_t bytesMK = static_cast<std::size_t>(M) * static_cast<std::size_t>(K) * sizeof(cufftComplex);
    const std::size_t bytesN = static_cast<std::size_t>(N) * sizeof(cufftComplex);

    CUDA_CHECK(cudaMalloc(&d_x, static_cast<std::size_t>(N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, bytesMK));
    // Three slot buffers so multiply, FFT, and accumulate each own one slot.
    CUDA_CHECK(cudaMalloc(&d_work, bytesMK * 3));
    CUDA_CHECK(cudaMalloc(&d_X, bytesN));
    CUDA_CHECK(cudaMalloc(&d_in, bytesN));
    CUDA_CHECK(cudaMalloc(&d_Z, bytesN));

    CUDA_CHECK(cudaMemcpy(d_x, x.data(), static_cast<std::size_t>(N) * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), bytesMK, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_X, 0, bytesN));
    CUDA_CHECK(cudaMemcpy(d_in, h_x.data(), bytesN, cudaMemcpyHostToDevice));

    // Batched plan: K independent M-point FFTs  (eq. 9)
    cufftHandle planBatch;
    {
        int n[] = { M };
        int inembed[] = { M };
        int onembed[] = { M };
        CUFFT_CHECK(cufftPlanMany(&planBatch, 1, n,
            inembed, 1, M,
            onembed, 1, M,
            CUFFT_C2C, K));
    }

    // Reference full N-point FFT
    cufftHandle planN;
    CUFFT_CHECK(cufftPlan1d(&planN, N, CUFFT_C2C, 1));

    const int threads = 256;
    const int blocksMK = (M * K + threads - 1) / threads;
    const std::size_t nComplex = static_cast<std::size_t>(M) * static_cast<std::size_t>(K);

    cudaStream_t streamMul = nullptr;
    cudaStream_t streamFft = nullptr;
    cudaStream_t streamAcc = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&streamMul, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&streamFft, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&streamAcc, cudaStreamNonBlocking));
    CUFFT_CHECK(cufftSetStream(planBatch, streamFft));

    // One event per slot. Re-recording a ring of 3 events is not safe while a
    // later stream is still waiting on the previous record.
    std::vector<cudaEvent_t> mulDone(static_cast<std::size_t>(K), nullptr);
    std::vector<cudaEvent_t> fftDone(static_cast<std::size_t>(K), nullptr);
    std::vector<cudaEvent_t> accDone(static_cast<std::size_t>(K), nullptr);
    for (int k = 0; k < K; ++k)
    {
        CUDA_CHECK(cudaEventCreateWithFlags(&mulDone[static_cast<std::size_t>(k)], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&fftDone[static_cast<std::size_t>(k)], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&accDone[static_cast<std::size_t>(k)], cudaEventDisableTiming));
    }

    auto enqueueSlot = [&](int k) {
        const int b = k % 3;
        cufftComplex* work = d_work + static_cast<std::size_t>(b) * nComplex;
        // Buffer b is still held by slot k-3 until its accumulate finishes.
        if (k >= 3)
            CUDA_CHECK(cudaStreamWaitEvent(streamMul, accDone[static_cast<std::size_t>(k - 3)], 0));

        multiplySlotByW CUDA_KERNEL_LAUNCH_STREAM(blocksMK, threads, streamMul)
            (d_x + static_cast<std::size_t>(k) * static_cast<std::size_t>(M), d_W, work, M, K);
        CUDA_CHECK(cudaEventRecord(mulDone[static_cast<std::size_t>(k)], streamMul));

        CUDA_CHECK(cudaStreamWaitEvent(streamFft, mulDone[static_cast<std::size_t>(k)], 0));
        CUFFT_CHECK(cufftExecC2C(planBatch, work, work, CUFFT_FORWARD));
        CUDA_CHECK(cudaEventRecord(fftDone[static_cast<std::size_t>(k)], streamFft));

        CUDA_CHECK(cudaStreamWaitEvent(streamAcc, fftDone[static_cast<std::size_t>(k)], 0));
        applyTwiddleAccumulate CUDA_KERNEL_LAUNCH_STREAM(blocksMK, threads, streamAcc)
            (work, d_X, M, K, k);
        CUDA_CHECK(cudaEventRecord(accDone[static_cast<std::size_t>(k)], streamAcc));
    };

    // Warm the three streams and the cross-slot buffer handoff.
    const int warmSlots = (K < 4) ? K : 4;
    for (int k = 0; k < warmSlots; ++k)
        enqueueSlot(k);
    CUDA_CHECK(cudaStreamSynchronize(streamAcc));
    CUDA_CHECK(cudaMemset(d_X, 0, bytesN));
    CUDA_CHECK(cudaDeviceSynchronize());

    auto t0 = std::chrono::high_resolution_clock::now();

    // Enqueue every slot. Each stream starts its next slot as soon as that
    // stream's previous slot (and the producing stage) has finished.
    for (int k = 0; k < K; ++k)
        enqueueSlot(k);
    CUDA_CHECK(cudaStreamSynchronize(streamAcc));
    auto t1 = std::chrono::high_resolution_clock::now();
    result.bfftSeconds = std::chrono::duration<double>(t1 - t0).count();

    // Reference timing
    CUFFT_CHECK(cufftExecC2C(planN, d_in, d_Z, CUFFT_FORWARD));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t2 = std::chrono::high_resolution_clock::now();
    CUFFT_CHECK(cufftExecC2C(planN, d_in, d_Z, CUFFT_FORWARD));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t3 = std::chrono::high_resolution_clock::now();
    result.fftSeconds = std::chrono::duration<double>(t3 - t2).count();

    // Copy results back
    std::vector<cufftComplex> h_X(static_cast<std::size_t>(N));
    std::vector<cufftComplex> h_Z(static_cast<std::size_t>(N));
    CUDA_CHECK(cudaMemcpy(h_X.data(), d_X, bytesN, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_Z.data(), d_Z, bytesN, cudaMemcpyDeviceToHost));

    for (int v = 0; v < N; ++v)
    {
        result.Y[static_cast<std::size_t>(v)] = { h_X[static_cast<std::size_t>(v)].x,
                                                   h_X[static_cast<std::size_t>(v)].y };
        result.Z[static_cast<std::size_t>(v)] = { h_Z[static_cast<std::size_t>(v)].x,
                                                   h_Z[static_cast<std::size_t>(v)].y };
    }

    CUFFT_CHECK(cufftDestroy(planBatch));
    CUFFT_CHECK(cufftDestroy(planN));
    for (int k = 0; k < K; ++k)
    {
        CUDA_CHECK(cudaEventDestroy(mulDone[static_cast<std::size_t>(k)]));
        CUDA_CHECK(cudaEventDestroy(fftDone[static_cast<std::size_t>(k)]));
        CUDA_CHECK(cudaEventDestroy(accDone[static_cast<std::size_t>(k)]));
    }
    CUDA_CHECK(cudaStreamDestroy(streamMul));
    CUDA_CHECK(cudaStreamDestroy(streamFft));
    CUDA_CHECK(cudaStreamDestroy(streamAcc));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_work));
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_Z));

    return result;
}

void CompareToReference(
    const std::vector<std::complex<float>>& X,     // BFFT result
    const std::vector<std::complex<float>>& Z,     // reference FFT
    double& maxAbsErr,
    double& relL2)
{
    maxAbsErr = 0.0;
    double sumErrSq = 0.0;
    double sumZSq = 0.0;
    const std::size_t N = X.size();
    for (std::size_t v = 0; v < N; ++v)
    {
        const std::complex<double> x_val(X[v].real(), X[v].imag());
        const std::complex<double> z_val(Z[v].real(), Z[v].imag());
        const double ae = std::abs(x_val - z_val);
        if (ae > maxAbsErr) maxAbsErr = ae;
        sumErrSq += ae * ae;
        sumZSq += std::norm(z_val);
    }
    relL2 = (sumZSq > 0.0) ? (std::sqrt(sumErrSq) / std::sqrt(sumZSq)) : 0.0;
}