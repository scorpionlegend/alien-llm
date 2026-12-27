# What You Need To Do

This page lists the actions that require a human/environment decision or access outside this coding session.

## 1. Run benchmarks on target hardware (Linux/macOS)

Run on each target machine and record results in `docs/BENCHMARKS.md`:

```bash
cargo run -p llm-bench --release
```

Record:
- OS / CPU model / RAM
- Command used
- Matmul result
- Inference result

## 2. Decide the GPU policy

Current state: CUDA/Metal are feature-gated interfaces/stubs (pure-Rust default preserved).

Choose one:
- **Real GPU backends:** allow platform SDK/FFI bindings behind `cuda`/`metal` features (breaks strict “pure Rust only” for those features).
- **Strict pure Rust:** keep CPU backend only and document GPU as unsupported for now.

## 3. Provide training data and goals

- Select a small code/text dataset to start.
- Run baseline training/inference:

```bash
cargo run -p llm-cli -- train <text-file> 200 30
cargo run -p llm-cli -- infer <text-file> "fn add" 64
cargo run -p llm-cli -- eval <text-file> 30
```

- Decide target model size/quality (toy demo vs useful coding model).

## 4. Validate CI on GitHub

- Confirm `.github/workflows/ci.yml` passes on Windows/Linux/macOS.
- Fix any platform-specific issues reported by Actions.

## 5. Publish the release

- Create a GitHub Release for tag `v1.0.0`.
- Include caveats (GPU stubs, TCP transport limits, micro-benchmark scope).
- Decide whether to publish crates to crates.io or keep repo-only.

## 6. Real distributed training (if needed)

If you want multi-machine training:
- Provide environment details (nodes, IPs/ports, launcher/SSH).
- Decide security requirements (auth/TLS) and failure/retry policy.

The current TCP all-reduce transport is a local-tested foundation, not a full production orchestrator.
