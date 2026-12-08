#pragma once
// Quiet VS C++ IntelliSense on .cu files (E0020 blockIdx / E0029 <<<>>>).
// nvcc ignores this path; real device code still uses CUDA builtins + launches.

#if defined(__INTELLISENSE__)
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#ifndef __CUDACC__
#define __CUDACC__ 1
#endif
// Host IntelliSense cannot parse <<<>>>; treat launch as an ordinary call.
#define CUDA_KERNEL_LAUNCH(grid, block)
#define CUDA_KERNEL_LAUNCH_STREAM(grid, block, stream)
#else
#define CUDA_KERNEL_LAUNCH(grid, block) <<< (grid), (block) >>>
#define CUDA_KERNEL_LAUNCH_STREAM(grid, block, stream) <<< (grid), (block), 0, (stream) >>>
#endif
