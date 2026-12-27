# Changelog

## v1.0.0 (2026-12-27)

- Stabilized workspace release at v1.0.0.
- Added CLI commands: 	okenize, 	rain, infer, eval, ersion.
- Completed post-RC roadmap items N1-N7 (with documented caveats for GPU/real multi-node transport).
- Full workspace tests passing. Pure-Rust policy audited.


## v1.0.0-rc.1 (2026-12-27)

Release candidate for the first stable Alien LLM milestone series.

### Added
- **llm-tensor**: pure-Rust tensor engine (arithmetic, matmul, transpose, reshape, broadcasting).
- **llm-autograd**: tape-based reverse-mode automatic differentiation.
- **llm-tokenizer**: BPE tokenizer (train/encode/decode/special tokens).
- **llm-transformer**: decoder-only Transformer blocks (causal self-attention, RoPE, RMSNorm, SwiGLU).
- **llm-compute**: optimized CPU kernels (blocked matmul, activation fusion, layout conversion, dot products).
- **llm-training**: AdamW optimizer, next-token training loop, checkpoint save/load/resume, loss logging, SFT dataset/loop baseline.
- **llm-model**: small trainable reference Alien model (train/generate/checkpoint).
- **llm-inference**: greedy/top-k/top-p sampling, temperature, token window truncation, batch generation.
- **llm-tools**: structured tool schema/protocol, permission policy, runtime dispatch interface.
- **llm-vision**: image resize/normalize, patch extraction/embedding, visual tokens.
- **llm-multimodal**: letterbox resize, joint text+vision embedding, multi-image sequence assembly.
- **llm-agent**: visual debugging workflow foundation (analysis, source retrieval, suggestions, build/test cycle integration).
- **llm-compute::gpu**: backend abstraction, CPU backend, CUDA/Metal stubs, memory manager, DDP all-reduce foundation, scratch pool.

### Docs
- Architecture/design/pure-Rust policy docs.
- Training, model, inference, tools, vision, multimodal, visual debugging, GPU acceleration, and benchmark notes.

### Notes
- Pure Rust workspace (no external ML frameworks).
- CUDA/Metal are interface stubs pending platform runtime bindings.
- This is an RC; APIs may still be refined before v1.0.0 stable.
