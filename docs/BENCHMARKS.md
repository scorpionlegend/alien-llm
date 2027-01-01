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
| 2026-12-27 | Windows x86_64 (local dev machine) | `cargo run -p llm-bench --release` | matmul 128x128x128 | 3.617 ms/iter, 1.160 GFLOP/s (100 iters) |
| 2026-12-27 | Windows x86_64 (local dev machine) | `cargo run -p llm-bench --release` | inference top-k (64 tokens) | 0.219 ms, 292237.44 tokens/sec* |
| 2026-12-27 | macOS (Apple M4 Mac mini, 16GB RAM) | `cargo run -p llm-bench --release` | matmul 128x128x128 | 1.079 ms/iter, 3.886 GFLOP/s (100 iters) |
| 2026-12-27 | macOS (Apple M4 Mac mini, 16GB RAM) | `cargo run -p llm-bench --release` | inference top-k (64 tokens) | 0.048 ms, 1325298.71 tokens/sec* |
| 2026-12-27 | Kubuntu Linux x86_64 (Intel Core i5-4308U, 8GB RAM) | `cargo run -p llm-bench --release` | matmul 128x128x128 | 1.996 ms/iter, 2.102 GFLOP/s (100 iters) |
| 2026-12-27 | Kubuntu Linux x86_64 (Intel Core i5-4308U, 8GB RAM) | `cargo run -p llm-bench --release` | inference top-k (64 tokens) | 0.108 ms, 592900.02 tokens/sec* |

## GTX 1060 6GB Hardware Benchmarks (Pending)

**Hardware target:** NVIDIA GeForce GTX 1060 6GB
- Architecture: Pascal
- VRAM: 6 GB dedicated
- CUDA compute capability: 6.1 (`sm_61`)
- Tensor Cores: None
- Platform: Windows/Linux (PCIe)

**Status:** Pending. No GTX 1060 6GB hardware is available in this session, and the GPU backend (Milestone 15 / Phase 3) has not been implemented yet. CPU-only pure-Rust build runs on any x86_64 machine; GPU-accelerated benchmarks require a GPU backend first.

### Hardware spec collection (run on GTX 1060 machine)

Before recording benchmarks, collect and document:

```powershell
# GPU details
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv

# CPU details
wmic cpu get Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed

# System RAM
wmic computersystem get TotalPhysicalMemory

# OS details
ver
```

### Prerequisites before running GTX 1060 benchmarks

1. Implement GPU backend (wgpu/Vulkan or CUDA bindings behind feature gate) — see `llm-compute::gpu` stubs.
2. Build with GPU feature enabled: `cargo build --workspace --release --features cuda` (or `metal`/`vulkan` as appropriate).
3. Confirm GPU detection and CPU fallback work.

### Benchmark commands to run on GTX 1060 machine

```powershell
# Full test suite on target
cargo test --workspace --release

# Performance micro-benchmarks
cargo run -p llm-bench --release

# Coding-model evaluation benchmark (quality, not speed)
cargo run -p llm-cli -- benchmark-code <code-corpus.txt> 20 16 60 20
```

### Metrics to record for GTX 1060 6GB

| Metric | Command | What to record |
|--------|---------|----------------|
| Matmul throughput | `cargo run -p llm-bench --release` | ms/iter, GFLOP/s for 128x128x128 and larger |
| Inference throughput | `cargo run -p llm-bench --release` | tokens/sec for top-k/greedy |
| VRAM usage | nvidia-smi or equivalent | MB used during inference/training |
| Generation speed | `cargo run -p llm-cli -- infer-transformer` | tokens/sec, time-to-first-token |
| Training step latency | `cargo run -p llm-cli -- train-transformer` | ms/step, loss convergence |
| 4-bit quantization | cargo run with quantized model | VRAM reduction, quality impact |

### Recording Template

| Date | Hardware | Command | Metric | Result |
|------|----------|---------|--------|--------|
| 2027-01-01 | GTX 1060 6GB (Pascal, sm_61, 6GB VRAM) / i5-6400 4c/4t / 25.7GB RAM / Windows 10 | `cargo run -p llm-bench --release` | matmul 128x128x128 | 6.573 ms/iter, 0.638 GFLOP/s (100 iters) |
| 2027-01-01 | GTX 1060 6GB (Pascal, sm_61, 6GB VRAM) / i5-6400 4c/4t / 25.7GB RAM / Windows 10 | `cargo run -p llm-bench --release` | inference top-k (64 tokens) | 0.362 ms, 176844.43 tokens/sec |
| 2027-01-01 | GTX 1060 6GB (Pascal, sm_61, 6GB VRAM) / i5-6400 4c/4t / 25.7GB RAM / Windows 10 | `cargo run -p llm-cli -- benchmark-code ...` | pass_rate | TBD |

## Coding-Model Evaluation Benchmarks (Quality)

Coding-model evaluation benchmarks measure **code generation quality**, not raw speed. They train a small model on a code corpus and evaluate whether generated output contains expected language keywords and constructs.

### How to Run

```powershell
# Create a code corpus file (plain text with code snippets, one per line or block)
# Then run:
cargo run -p llm-cli -- benchmark-code <code-file> [merges] [dim] [steps] [max_new_tokens]
```

Example:
```powershell
cargo run -p llm-cli -- benchmark-code code_corpus.txt 20 16 60 20
```

### Output

- `total_cases` — number of code evaluation cases run
- `passed_cases` / `failed_cases` — pass/fail count
- `pass_rate` — fraction of cases where all expected keywords appeared
- `avg_keyword_match` — average keyword match ratio across all cases
- `forbidden_violations` — count of forbidden keywords found in output
- Per-case: language, matched/total keywords, pass/fail, truncated output

### Default Code Evaluation Cases

18 cases across 4 language families:

| Language | Cases |
|----------|-------|
| Rust | rust_add, rust_main, rust_struct, rust_impl, rust_match, rust_loop |
| Python | python_def, python_class, python_if, python_for, python_list |
| JavaScript | js_function, js_arrow, js_for, js_if |
| Generic | general_function, general_return, general_print |

Each case has a prompt prefix and expected keywords that should appear in the generated output.

## Acceptance Status

- Full workspace test suite: passing (see CI/local run).
- Performance benchmarks: methodology and baseline documented; hardware-specific numbers should be recorded per deployment target.
- Coding-model evaluation benchmarks: 18 default cases across Rust/Python/JavaScript/Generic; CLI `benchmark-code` command implemented.
- GTX 1060 6GB hardware benchmarks: pending — requires GTX 1060 6GB hardware and GPU backend implementation (Milestone 15 / Phase 3). No GPU benchmark numbers can be recorded without both.

*Inference number is a micro-benchmark on a tiny reference model (no KV cache, small vocab/dim) and should not be interpreted as large-model throughput. Linux/macOS numbers should be recorded on target hardware using the same command. GTX 1060 6GB numbers require a GPU backend and actual Pascal hardware; do not fabricate or extrapolate GPU results from CPU micro-benchmarks.

