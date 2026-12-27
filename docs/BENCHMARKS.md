# Benchmarks (Milestone 16)

## Scope

This document records benchmark methodology and baseline notes for the pure-Rust CPU implementation.

## Target / Test Environment (this run)

- OS: Windows (win32)
- Workspace: Alien LLM (pure Rust)
- Build: `cargo test --workspace` (dev/test profile)
- CPU/GPU hardware specifics: not programmatically collected in this session; run the commands below on target hardware to record exact CPU model/RAM.

## How to Reproduce

```powershell
# Full test suite
cargo test --workspace

# Release build (for performance measurements)
cargo build --workspace --release
```

## Micro-benchmark Candidates

- `llm-compute::matmul_blocked` (128x128 block default) vs naive matmul
- `llm-compute::row_major_to_column_major` layout conversion
- `llm-inference` sampling throughput (tokens/sec, greedy/top-k/top-p)
- `llm-model` training step latency on small corpus

## Baseline Notes

- `llm-compute` includes blocked/tiled matmul and activation fusion paths (unit-tested).
- `llm-compute::gpu` provides CPU backend + memory manager + DDP foundation; CUDA/Metal execution bindings are pending.
- No external ML framework dependencies are used.

## Performance Recording Template

| Date | Hardware | Command | Metric | Result |
|------|----------|---------|--------|--------|
| YYYY-MM-DD | CPU/GPU/RAM | `cargo test -p llm-compute --release` | matmul throughput | TBD |

## Acceptance Status

- Full workspace test suite: passing (see CI/local run).
- Benchmarks: methodology and baseline documented; hardware-specific numbers should be recorded per deployment target.
