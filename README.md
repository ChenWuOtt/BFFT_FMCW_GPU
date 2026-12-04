# BFFT_FMCW_GPU

C++/CUDA replica of the MATLAB revised vectorized B-FFT (FMCW IF + AWGN), built as a sibling of `E:\StudyCUDA\BFFT_Leason2_GPU`.

## Copied settings from BFFT_Leason2_GPU

| Setting | Value |
|--------|--------|
| Solution layout | Visual Studio `.sln` + `.vcxproj` (not CMake) |
| Platform toolset | `v143` (VS 2022) |
| CUDA toolkit | **12.8** (`CUDA 12.8.props` / `.targets`) |
| Platform | x64 Debug / Release |
| FFT library | **cuFFT** (`cufft.lib`), `cufftComplex` / `float` |
| Error macros | `CUDA_CHECK` / `CUFFT_CHECK` (same style as `FFT.cu`) |
| Runtime | No MATLAB Engine (signal generated in C++) |

`CudaToolkitDir` is set explicitly in the `.vcxproj` to  
`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\` so CLI MSBuild works when `CUDA_PATH` is unset.

## Parameters (match MATLAB)

- `N = 2^20` (1,048,576), `M = 128`, `K = N/M = 8192` (full-size MATLAB test; use `1<<15` for a quicker smoke run)
- Expect longer B-FFT wall time (~K timeslots of batched M-point FFTs) and ~tens of MB GPU buffers
- Live plot band ≈ **300–335 MHz** (`carrier1` 305.1 MHz + ~27 MHz IF BW + margin); old 300–323 truncated the plateau
- `Fs = 1.01e9`, `PW = 2e-3`, `SB = 70e7`, `carrier = 305.1e6`
- `SNR = 10 dB`, `seed = 42`

## Build

**Visual Studio:** open `BFFT_FMCW_GPU.sln`, select **Release | x64**, Build.

**PowerShell:**

```powershell
cd E:\StudyCUDA\BFFT_FMCW_GPU
.\build_and_run.ps1 -Config Release
```

Or:

```powershell
& "${env:ProgramFiles}\Microsoft Visual Studio\2022\Enterprise\MSBuild\Current\Bin\MSBuild.exe" `
  E:\StudyCUDA\BFFT_FMCW_GPU\BFFT_FMCW_GPU.sln /p:Configuration=Release /p:Platform=x64 /m
```

## Run

```powershell
E:\StudyCUDA\BFFT_FMCW_GPU\x64\Release\BFFT_FMCW_GPU.exe
```

Prints max absolute error and relative L2 error of GPU B-FFT `Y` vs N-point cuFFT `Z`, and writes `bfft_compare_data.csv`.

## Comparison plot (MATLAB section 6)

**Live Engine (preferred):** after the GPU run, `MatlabManager` starts a **dedicated** out-of-process MATLAB Engine (`-nodesktop`, never `connectMATLAB` / `-desktop`) and opens **figure(6)** with the Z vs Y comparison. An already-open MATLAB IDE is left alone. Press ENTER → `Stop()` closes figures, destroys the Engine process, and calls `terminateEngineClient()` (reduces leftover blank MATLAB CMD windows on Windows).

**MATLAB DLL PATH (`libMatlabEngine.dll`):**
- **VS F5 / Ctrl+F5:** `LocalDebuggerEnvironment` prepends R2026b / R2026a / R2025b `extern\bin\win64` (+ `bin\win64`).
- **Explorer:** do **not** double-click the `.exe` alone — use `run_BFFT_FMCW_GPU.bat` (project root or `x64\Release\`).
- **PowerShell:** `.\build_and_run.ps1` sets PATH automatically (honors `$env:MATLABROOT`).

**Offline fallback:**

```powershell
cd E:\StudyCUDA\BFFT_FMCW_GPU
.\make_plot.ps1
```

PNG: `bfft-vs-fft-comparison.png`.
## Algorithm mapping

1. Precompute `W_static[M x K]` once on the host, upload to GPU.
2. For each timeslot `ts = 0..K-1`: multiply slot by `W_static` → **batched cuFFT** (`K` transforms of length `M`) → apply `w_ts` and scatter-accumulate into `Y[m*K + k]`.
3. Reference: single `CUFFT_C2C` length-`N` plan on the same real input (imag = 0).

## Multi-path B-FFT

`main` runs three implementations vs the same reference `Z`. Each path: **1 warmup (discarded) + R=10 timed runs** (`kTimingRuns`); prints **avg/min** ms; keeps Y from the last timed run for errors / MATLAB plot.


| Path | Source | Notes |
|------|--------|--------|
| 1 `baseline_loop` | `bfft.cu` | Original per-TS multiply + cuFFT + twiddle (kept) |
| 2 `fused_chunked_cufft` | `bfft_fused.cu` | Chunked TS: few `cufftExec` with batch=`K*CHUNK` + on-device twiddle/accumulate |
| 3 `device_fft_smem128_proto` / `cufftdx_device_fft` | `bfft_cufftdx.cu` | In-kernel M=128 FFT + twiddle; cuFFTdx when enabled |

### Enable cuFFTdx (optional)

1. Install [NVIDIA MathDx / cuFFTdx](https://developer.nvidia.com/cufftdx-downloads) and set `CUFFTDX_ROOT` to its root (must contain `include\cufftdx.hpp`).
2. Rebuild — `BFFT_FMCW_GPU.vcxproj` auto-defines `BFFT_HAS_CUFFTDX` when that header exists.
3. Without cuFFTdx, path 3 still runs a hand-rolled shared-memory M=128 FFT prototype.
