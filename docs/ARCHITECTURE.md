# Alien LLM Architecture

## Overview

**Alien LLM** is a Pure Rust Large Language Model implementation designed for coding, multimodal understanding, and tool use. The architecture follows a modular Cargo workspace structure with separation of concerns between tensor computation, model architecture, training, and inference.

## Core Principles

### Pure Rust Policy
- All first-party functionality is implemented in Rust
- No Python dependencies for model training, inference, or core functionality
- No C or C++ source code in the project
- No external machine learning frameworks or inference runtimes
- Rust dependencies are permitted when compatible with Pure Rust requirement
- Dependencies that introduce prohibited C/C++ implementations are avoided

### Cross-Platform Support
- Target platforms: Windows, Linux, and macOS from the beginning
- CPU support first, designed for later GPU acceleration
- Portable Rust implementations prioritized over platform-specific optimizations

### Modular Workspace Structure
The project is organized as a Cargo workspace with the following initial crates:

1. **llm-core** — Shared types, configuration, and common interfaces
2. **llm-tensor** — Tensor representation and operations
3. **llm-autograd** — Automatic differentiation
4. **llm-compute** — CPU computation kernels
5. **llm-tokenizer** — Tokenizer training and encoding
6. **llm-model** — Model configuration and model abstractions
7. **llm-transformer** — Transformer implementation
8. **llm-training** — Training loops, optimizers, and checkpoints
9. **llm-dataset** — Dataset ingestion and processing
10. **llm-inference** — Text generation and inference
11. **llm-format** — Native model and checkpoint formats
12. **llm-vision** — Image processing and visual encoding
13. **llm-multimodal** — Integration of text and vision
14. **llm-tools** — Structured tool definitions and calling
15. **llm-agent** — Multi-step tool orchestration
16. **llm-cli** — Command-line interface

### Numerical Stability
- All implementations prioritize numerical correctness
- Reproducible training configurations documented
- Deterministic tests where practical
- Benchmark performance claims against documented hardware

### Vision and Tools as Core Capabilities
- Vision and Tools are treated as core long-term capabilities, not afterthoughts
- Visual debugging use case is prioritized when designing multimodal functionality
- Structured tool-call protocol with explicit definitions, arguments, results, errors, and execution status

## Architecture Layers

### 1. Data Layer
- **Tensor Engine** (llm-tensor): Multi-dimensional arrays with operations
- **Automatic Differentiation** (llm-autograd): Reverse-mode autograd for gradient computation
- **Tokenizer** (llm-tokenizer): BPE or unigram tokenizer trained from scratch

### 2. Model Layer
- **Transformer Architecture** (llm-transformer): Decoder-only causal Transformer
- **Model Configuration** (llm-model): Hyperparameters, RoPE, RMSNorm, SwiGLU config
- **Compute Kernels** (llm-compute): Optimized CPU operations for matmul, attention, etc.

### 3. Training Layer
- **Training Engine** (llm-training): Training loops, optimizer (AdamW), checkpoint I/O
- **Dataset Processing** (llm-dataset): Ingestion, cleaning, deduplication, preprocessing

### 4. Inference Layer
- **Text Generation** (llm-inference): Greedy decoding, top-k, top-p sampling, temperature
- **Model Export** (llm-format): Checkpoint format for storage and loading

### 5. Multimodal Layer
- **Vision System** (llm-vision): Image preprocessing, visual encoder, patch embedding
- **Multimodal Integration** (llm-multimodal): Text-and-image joint processing
- **Tool System** (llm-tools): Structured tool definitions and calling protocol
- **Agent System** (llm-agent): Multi-step tool orchestration

### 6. Application Layer
- **CLI** (llm-cli): Command-line interface with all planned commands
- **Documentation** (docs/): ARCHITECTURE, DESIGN_PRINCIPLES, PURE_RUST_POLICY, etc.
- **Wiki** (wiki/): Home, Getting-Started, Architecture, Development-Roadmap, and all technical pages

## Key Component Design

### Transformer Decoder Block
- Causal self-attention with RoPE (Rotary Positional Embeddings)
- RMSNorm normalization pre- and post-attention
- SwiGLU activation in feed-forward pathway
- Configurable number of layers, heads, hidden dimension
- kv_cache support designed in (not implemented prematurely)

### Rotary Positional Embeddings (RoPE)
- Sinusoidal rotation applied to query and key vectors
- Relative position encoding without learned embeddings
- Scales to longer context windows naturally
- Implementation documented and testable

### RMSNorm
- Root Mean Square Layer Normalization
- No learnable shift parameter (unlike standard LayerNorm)
- Faster forward pass, slightly reduced expressivity
- Well-suited for Transformer architectures

### SwiGLU
- Swish-Gated Linear Unit activation function
- Two weight matrices with gating mechanism
- Shown to improve model quality over ReLU and GELU in LLM research
- Correct gradient computation through gate

### Attention Mechanisms
- Causal self-attention (decoder-only)
- Designed for future: Grouped-Query Attention (GQA)
- KV caching designed in for inference optimization
- Attention matrix sparsity considered for long contexts

### Automatic Differentiation
- Reverse-mode (backpropagation) tape-based system
- Supports scalar and tensor gradients
- Gradient accumulation and zeroing
- Chain rule composition for composite operations

### Checkpoint Format
- Model state dict (weights, biases)
- Optimizer state (AdamW moments)
- RNG state for reproducibility
- Trainer state (step count, epoch, best loss)
- Format designed for cross-platform I/O

## Data Flow

### Training Forward Pass
1. Input tokens -> Tokenizer -> Token embeddings
2. Embeddings -> Transformer blocks (sequential)
3. Final layer norm -> Logits projection
4. Cross-entropy loss computation
5. Backward pass through autograd tape
6. Optimizer step (AdamW weight update)
7. Checkpoint save (optional)

### Inference Forward Pass
1. Input tokens -> Tokenizer -> Token embeddings
2. Embeddings -> Transformer blocks (sequential, with kv_cache)
3. Final layer norm -> Logits projection
4. Sampling strategy (greedy, top-k, top-p)
5. Next token selection -> appended to sequence
6. Repeat until EOS or max length

### Multimodal Forward Pass (Planned)
1. Image preprocessing -> Visual encoder -> Patch embeddings
2. Text tokens -> Tokenizer -> Token embeddings
3. Visual + text embeddings -> Concatenation/Projection -> Transformer
4. Standard Transformer forward pass
5. Text generation from multimodal context

## Design Decisions and Tradeoffs

### RoPE vs Learned Positional Embeddings
- **Choice:** RoPE (Rotary Positional Embeddings)
- **Tradeoff:** RoPE scales better to longer context windows and integrates more naturally with attention math, but adds computational overhead. Learned embeddings are simpler but limited to trained context lengths.

### RMSNorm vs LayerNorm
- **Choice:** RMSNorm
- **Tradeoff:** RMSNorm is faster (no mean computation, no learnable shift) and has shown strong performance in LLM research. Standard LayerNorm has a learnable shift parameter which can be beneficial but adds complexity and computation.

### BPE vs Unigram vs Character Tokenizer
- **Choice:** BPE (Byte Pair Encoding) initially, with unigram as alternative
- **Tradeoff:** BPE provides good compression for code and text, supports unknown words via subword units. Character-level is simplest but requires longer sequences. Unigram has probabilistic vocabulary selection.

### Decoder-Only vs Encoder-Decoder
- **Choice:** Decoder-only Transformer
- **Tradeoff:** Decoder-only is simpler to implement and train, good for auto-regressive generation (code, text). Encoder-decoder (like BART, T5) is better for sequence-to-sequence tasks but adds complexity. For coding focus, decoder-only is the natural choice.

### Pure Rust vs External Dependencies
- **Choice:** Pure Rust implementations first, external dependencies audited
- **Tradeoff:** Purity ensures no hidden C/C++ code and full control over numerical behavior, but may mean reinventing well-optimized operations. Standard Rust ML crates (ndarray, etc.) are acceptable if Pure Rust compatible.

### Vision Implementation Approach
- **Choice:** Modular visual encoder with patching and embedding
- **Tradeoff:** Dedicated visual encoder allows for better image processing and resolution handling. Simply adding image tokens to text tokenizer is insufficient for true vision capability (as noted in requirements). Modular approach enables future improvements without redesign.

### Tool Protocol Design
- **Choice:** Structured tool-call protocol with separate runtime execution
- **Tradeoff:** Separating tool execution from model generation ensures safety and allows independent improvement of tool runtime. Embedding tool execution in model weights would make safeguards harder to implement.

## Future Considerations (Not Implemented Prematurely)

- Grouped-Query Attention (GQA) for improved inference efficiency
- Quantization (int8, int4 weight compression)
- GPU acceleration (CUDA, Metal, Vulkan backends)
- Distributed training (data parallel, model parallel)
- Longer context windows (attention optimization, RoPE scaling)
- Multimodal training objectives (image-text contrastive loss)
- Expert routing (Mixture-of-Experts)
- Reinforcement Learning from Human Feedback (RLHF)

## Implementation Status

| Component | Status | Version |
|-----------|--------|---------|
| Project Foundation | Completed | v0.0.1 |
| Tensor Engine | Planned | v0.1.0 |
| Automatic Differentiation | Planned | v0.2.0 |
| Tokenizer | Planned | v0.3.0 |
| Transformer Architecture | Planned | v0.4.0 |
| CPU Computation Engine | Planned | v0.5.0 |
| Training Engine | Planned | v0.6.0 |
| First Trained Model | Planned | v0.7.0 |
| Inference Engine | Planned | v0.8.0 |
| Coding Capabilities | Planned | v0.9.0 |
| Structured Tool Calling | Planned | v1.0.0-rc1 |
| Vision Encoder | Planned | v1.0.0-rc2 |
| Multimodal Integration | Planned | v1.0.0-rc3 |
| Visual Debugging | Planned | v1.0.0 |
| GPU Acceleration | Future | v1.1.0 |
| Stable Release | Future | v1.0.0 |

*Status reflects roadmap planning, not necessarily implemented state.*