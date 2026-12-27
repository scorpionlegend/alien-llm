# Project Status (Implemented vs Planned)

This document distinguishes implemented functionality from planned/foundation work. The roadmap (`wiki/Development-Roadmap.md`) is the source of milestone tracking and is kept in sync with the GitHub wiki.

## Implemented (working code + tests)

- **Tensor engine (`llm-tensor`)**: tensor ops, matmul/transpose/reshape/broadcasting.
- **Autograd (`llm-autograd`)**: tape-based reverse-mode AD.
- **Tokenizer (`llm-tokenizer`)**: BPE train/encode/decode/special tokens.
- **Transformer (`llm-transformer`)**: decoder-only block components (RoPE, RMSNorm, SwiGLU, causal self-attention).
- **Compute (`llm-compute`)**: blocked CPU matmul, activation fusion, layout conversion, dot products.
- **Training (`llm-training`)**: AdamW, next-token training loop, checkpoint save/load/resume, logging, SFT dataset/loop baseline.
- **Model (`llm-model`)**: small trainable reference LM (train/generate/checkpoint).
- **Inference (`llm-inference`)**: greedy/top-k/top-p, temperature, window truncation, batch generation.
- **Tools (`llm-tools`)**: structured tool schema/protocol, permissions, runtime dispatch interface.
- **Vision (`llm-vision`)**: resize/normalize, patch extraction/embedding, visual tokens.
- **Multimodal (`llm-multimodal`)**: letterbox resize, joint text+vision projection, multi-image sequence assembly.
- **Agent workflow (`llm-agent`)**: visual-debug workflow foundation (analysis/retrieval/suggestions/build-test cycle).
- **GPU foundation (`llm-compute::gpu`)**: backend abstraction, CPU backend, memory manager, DDP all-reduce simulation, scratch pool.

## Foundation / Partial (not full production capability)

- **CUDA/Metal backends**: interface/stubs only (no real runtime bindings/kernels in pure-Rust build).
- **Distributed training**: local all-reduce simulation/foundation, not real multi-node transport.
- **Visual debugging**: workflow foundation; real screenshot understanding depends on multimodal model/OCR outputs.
- **Model quality**: small reference model/training baselines; not a large fully-trained production LLM.

## Planned / Future Work

- Real CUDA/Metal/Vulkan runtime bindings and kernels (platform-specific, feature-gated).
- Real distributed training transport (multi-process/multi-node).
- Larger end-to-end Transformer training/instruction tuning on real datasets.
- Stronger evaluation/benchmarks on documented target hardware.
- Stable v1.0.0 API hardening beyond RC.

## Documentation Sync

- Roadmap is maintained in `wiki/Development-Roadmap.md` and synced to the GitHub wiki clone.
- Milestone implementation docs are in `docs/`.
