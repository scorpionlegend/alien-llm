# GPU Acceleration & Optimization (Milestone 15)

## Overview

`llm-compute::gpu` provides a pure-Rust GPU/accelerator foundation:

- **Backend abstraction:** `ComputeBackend` trait (`matmul`, availability, kind)
- **Backends:** `CpuBackend` (working), `CudaBackend` (stub), `MetalBackend` (stub)
- **Backend selection:** `select_backend(...)` prefers available accelerator, falls back to CPU
- **GPU memory management:** `MemoryManager` with alloc/free/read/write, capacity tracking, buffer reuse pool
- **Distributed data-parallel foundation:** `GradientBucket` + `all_reduce_average(...)` (synchronous sum/average simulation)
- **Performance optimization helpers:** `ScratchPool` for buffer reuse

## Status / Limits

- Pure Rust only (no CUDA/Metal FFI bindings in this build).
- CUDA/Metal backends are interface/stub placeholders that report unavailable until platform runtime bindings are added.
- CPU backend is functional and tested.
- Memory manager and DDP all-reduce are working pure-Rust foundations/simulations.

## Next Steps

- Add real CUDA/Metal runtime bindings behind platform-specific features.
- Implement GPU kernels and device memory transfers.
- Replace simulated all-reduce with real multi-worker transport.
