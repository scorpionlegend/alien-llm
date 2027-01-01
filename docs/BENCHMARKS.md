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

*Inference number is a micro-benchmark on a tiny reference model (no KV cache, small vocab/dim) and should not be interpreted as large-model throughput. Linux/macOS numbers should be recorded on target hardware using the same command.

