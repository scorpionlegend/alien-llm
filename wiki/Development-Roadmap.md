# Alien LLM Development Roadmap

## Overview

This roadmap outlines the planned development milestones for the **Alien LLM** project, a Pure Rust LLM workspace capable of coding, understanding images, and using tools. The project now follows a **hybrid model development strategy** with two parallel tracks:

- **Track A** � Existing open-weight foundation models adapted for local use (Qwen3.5-4B, Gemma 4 E4B, etc.)
- **Track B** � Independent Alien models trained from scratch in Pure Rust

Both tracks share the same runtime, CLI, and model-management infrastructure where technically practical.

The project follows semantic versioning and is organized into a Cargo workspace with modular crates.

--- 

## Milestones Summary

| # | Status | Milestone | Version | Focus | Key Crate(s) | Dependencies |
|---|--------|-----------|---------|-------|--------------|--------------|
| 1 | [x] | Project Foundation | v0.0.1 | Repo, workspace, CI, governance | (root) | None |
| 2 | [x] | Tensor Engine | v0.1.0 | Tensor ops & linear algebra | llm-tensor | None |
| 3 | [x] | Automatic Differentiation | v0.2.0 | Reverse-mode autograd | llm-autograd | llm-tensor |
| 4 | [x] | Tokenizer | v0.3.0 | BPE tokenizer (pure Rust) | llm-tokenizer | None |
| 5 | [x] | Transformer Architecture | v0.4.0 | Decoder-only Transformer (RoPE, RMSNorm, SwiGLU) | llm-transformer | llm-tensor, llm-autograd |
| 6 | [x] | CPU Computation Engine | v0.5.0 | Optimized CPU kernels | llm-compute | llm-tensor, llm-autograd, llm-transformer |
| 7 | [x] | Training Engine | v0.6.0 | Training loop, AdamW, checkpoints | llm-training | llm-tensor, llm-autograd, llm-transformer, llm-tokenizer |
| 8 | [x] | First Trained Alien Model | v0.7.0 | Train & validate first model | (all) | All prior |
| 9 | [x] | Inference Engine | v0.8.0 | Generation, sampling, windows | llm-inference | llm-tensor, llm-autograd, llm-transformer |
| 10 | [x] | Coding Capabilities & Instruction Tuning | v0.9.0 | SFT for coding tasks | llm-training, llm-tokenizer, llm-transformer |
| 11 | [x] | Structured Tool Calling | v1.0.0-rc1 | Tool protocol & permissions | llm-tools | llm-model, llm-transformer |
| 12 | [x] | Vision Encoder | v1.0.0-rc2 | Image preprocessing & patching | llm-vision | llm-tensor, llm-transformer |
| 13 | [x] | Multimodal Integration | v1.0.0-rc3 | Text+image integration | llm-multimodal | llm-vision, llm-model, llm-transformer |
| 14 | [x] | Visual Debugging Workflows | v1.0.0 | Screenshot-to-code-fix | llm-multimodal, llm-tools, llm-transformer |
| 15 | [ ] | GPU Acceleration & Optimization | v1.1.0 | CUDA/Metal/Vulkan backends (GTX 1060 6GB target) | llm-compute, llm-transformer, llm-training |
| 16 | [ ] | Stable Release | v1.0.0 | Production-ready, stable API | (all) | All prior |

--- 

## Cross-Milestone Requirements

| Status | Requirement | Description |
|--------|-------------|-------------|
| [x] | Pure Rust Policy | All crates must remain Pure Rust compatible. No C/C++ deps, no Python wrappers, no external ML frameworks. Audit deps for Pure Rust compatibility. (Audited: no external deps) |
| [x] | Cross-Platform Support | Target Windows, Linux, macOS from the beginning. GPU acceleration is secondary and platform-specific. (CI matrix added; OS-specific code gated) |
| [x] | Numerical Stability | Prioritize numerical stability & reproducibility. Deterministic tests where practical. Benchmark claims against documented hardware. |
| [x] | Documentation Standards | Distinguish implemented vs planned functionality. Identify incomplete features & future plans. Keep wiki and docs/ synchronized. |
| [x] | Versioning | Semantic versioning per milestones above; milestones may be revised as development progresses. |
| [x] | Community | GitHub repo organized for community contributions. |

--- 

## Phase 1 � Project foundation and evaluation

- [x] Preserve existing scratch-trained Transformer.
- [x] Implement deterministic dataset splitting. ? (completed)
- [x] Establish training, validation, and test evaluation.
- [x] Create coding-model evaluation benchmarks.
- [x] Establish GTX 1060 6GB hardware benchmarks.

## Phase 2 � Foundation model selection

- [x] Evaluate Qwen3.5-4B (completed - see docs/FOUNDATION_MODEL_EVAL_QWEN35-4B.md).
- [ ] Evaluate Gemma 4 E4B.
- [ ] Evaluate architecture compatibility.
- [ ] Evaluate vision support.
- [ ] Evaluate fine-tuning compatibility.
- [ ] Compare quantization formats.
- [ ] Select the first foundation model.

## Phase 3 � Local inference infrastructure

- [ ] Establish CPU inference.
- [ ] Investigate wgpu/Vulkan GPU inference.
- [ ] Verify GTX 1060 compatibility.
- [ ] Implement model loading.
- [ ] Implement quantized inference.
- [ ] Implement memory management.
- [ ] Benchmark generation speed and VRAM use.

## Phase 4 � Alien runtime

- [ ] Model registry.
- [ ] Model downloader.
- [ ] Model storage.
- [ ] Model manifests.
- [ ] CLI integration.
- [ ] Local API server.
- [ ] Model management commands.

## Phase 5 � Coding specialization

- [ ] Select and prepare programming datasets.
- [ ] Supervised fine-tuning.
- [ ] Coding evaluation.
- [ ] Debugging evaluation.
- [ ] Software-development instruction following.
- [ ] Tool-use training.

## Phase 6 � Unified Vision

- [ ] Image preprocessing.
- [ ] Vision encoder support.
- [ ] Multimodal model integration.
- [ ] Screenshot understanding.
- [ ] UI debugging evaluation.
- [ ] Image and text conversation support.

## Phase 7 � Alien Tools

- [ ] Project inspection.
- [ ] File reading and editing.
- [ ] Terminal execution.
- [ ] Build and test execution.
- [ ] Permission system.
- [ ] Tool-use evaluation.

## Phase 8 � Independent Alien model development

- [ ] Improve scratch-trained Transformer.
- [ ] Develop coding-specific training.
- [ ] Investigate multimodal architecture.
- [ ] Investigate distillation.
- [ ] Investigate GRPO.
- [ ] Compare independently trained models against adapted foundation models.

## Phase 9 � Optimization and release

- [ ] Improve inference speed.
- [ ] Reduce VRAM consumption.
- [ ] Improve quantization.
- [ ] Improve CPU fallback.
- [ ] Validate Windows, Linux, and macOS.
- [ ] Prepare model releases and documentation.

## Hardware Target

**NVIDIA GeForce GTX 1060 6GB**

- Pascal architecture.
- 6 GB dedicated VRAM.
- CUDA compute capability 6.1 (`sm_61`).
- No Tensor Cores.
- Primary hardware requirements:
- Run locally without cloud inference.
- Prioritize GPU acceleration.
- Support CPU fallback.
- Support 4-bit quantization.
- Manage VRAM carefully.
- Support configurable context lengths.
- Avoid requiring newer NVIDIA GPU features.
- Investigate compatibility with older Pascal-generation GPUs.
- Primary hardware requirements: Run locally without cloud inference; Prioritize GPU acceleration; Support CPU fallback; Support 4-bit quantization; Manage VRAM carefully; Support configurable context lengths; Avoid requiring newer NVIDIA GPU features; Investigate compatibility with older Pascal-generation GPUs.

Initial model-size candidates: 3B parameters, 4B parameters (investigation targets, not guaranteed VRAM-fit specifications). Benchmark actual memory usage, generation speed, and image-processing performance before committing to a model. Do not assume CUDA 13 compatibility. Investigate Pascal-compatible alternatives, including Vulkan.

## Unified Vision and Coding

Alien should use a unified vision-language model for its initial product direction. The model must support text and image input within the same conversation. Important use cases: Users submit screenshots of applications; Alien identifies visual problems; Alien explains the likely cause; Alien inspects relevant project source code using tools; Alien proposes or implements corrections; Alien builds and tests the application; Alien reports the outcome. Vision is not merely an optional image-captioning feature. Design the runtime and model interfaces around multimodal input from the beginning.

Investigate image preprocessing, image token handling, vision encoders, multimodal projection, and model-specific architecture requirements. Do not assume all models implement vision in the same way.

## Foundation Model Evaluation

Evaluate existing open-weight models. Initial candidates: Qwen3.5-4B, Gemma 4 E4B. Verify the current official model specifications and repository information before selecting either. Evaluate: Coding ability, Image understanding, Model architecture, Context length, Quantization options, Inference speed, VRAM consumption, Fine-tuning compatibility, Model license, Redistribution requirements, Rust inference compatibility, GTX 1060 Pascal compatibility. Do not select a foundation model solely because its parameter count appears to fit in 6 GB. Document the evaluation and explain the final recommendation. Do not assume model weights can be redistributed under Alien's MIT license. Foundation-model licenses must be respected independently.

## Inference Backend Architecture

Alien must have its own independent runtime. Investigate the following backend direction:

### Primary candidate: wgpu + Vulkan

Requirements:
- Pure Rust application and runtime code.
- Vulkan GPU compute.
- WGSL compute shaders where appropriate.
- GPU-accelerated matrix operations.
- CPU fallback.
- Cross-platform architecture.
- Support for quantized inference.

Investigate Candle as an alternative or supplementary implementation, but audit its dependency and CUDA requirements. Do not blindly introduce either dependency. Before selecting a backend:
1. Inspect its current architecture.
2. Verify GTX 1060 compatibility.
3. Check whether it requires CUDA, C/C++, or external native libraries.
3. Check licensing.
4. Review performance implications.
5. Check whether it can support the selected foundation model's architecture and vision encoder.

A llama.cpp-based implementation may be used as a performance reference only. It must not become a dependency of the official Pure Rust Alien runtime.

Keep GPU and CPU execution behind an abstraction so backend implementations can evolve independently.

## Alien Runtime and CLI

Preserve the existing CLI and expand it where appropriate. The intended user experience is inspired by Ollama:

```powershell
alienllm run alien:4b
alienllm pull alien:4b
alienllm list
alienllm show alien:4b
alienllm serve
alienllm ps
alienllm stop alien:4b
alienllm rm alien:4b
alienllm version
```

These are proposed commands. Inspect the existing CLI before changing command definitions. Develop: Model registry, Model downloader, Model storage, Model manifests, Quantized model support, Model architecture metadata, Runtime backend selection, CPU/GPU selection, Context configuration, Image input support, Local API server. Use an Alien-specific model format and runtime architecture where appropriate. Do not assume every external model can be converted without architecture-specific implementation. Keep model loading, model execution, tokenizer handling, and multimodal preprocessing modular.

## Fine-Tuning and Training Direction

The initial product path should investigate:

### Supervised fine-tuning

Use programming-specific datasets to improve: Code generation, Code explanation, Debugging, Refactoring, Software architecture, Instruction following.

### Distillation

Investigate using larger teacher models to improve smaller local models.

### Reinforcement learning

Investigate GRPO and other reward-based training techniques later. Potential reward signals: Code compiles, Tests pass, Correctness, Task completion, Tool-use accuracy, Instruction adherence. Do not implement reinforcement learning prematurely. First establish reliable datasets, validation, and evaluation infrastructure. Preserve the existing dataset splitting milestone. The current `llm-dataset` implementation and Transformer training work should remain useful for the scratch-trained development track.

## Updated Project Architecture

Organize the project around independent responsibilities. Inspect the existing workspace and preserve useful existing crates.

Potential responsibilities include:
- `llm-tokenizer` � tokenization.
- `llm-model` � existing Transformer and scratch-trained model implementations.
- `llm-dataset` � dataset loading, splitting, and processing.
- `llm-eval` � model evaluation.
- `llm-inference` � inference interfaces and generation.
- `llm-runtime` � model loading and execution orchestration.
- `llm-backend-cpu` � CPU inference.
- `llm-backend-wgpu` � GPU inference using wgpu/Vulkan.
- `llm-vision` � image preprocessing and multimodal input.
- `llm-training` � training and fine-tuning infrastructure.
- `llm-cli` � command-line interface.

These are architectural suggestions, not mandatory crate names. Reuse existing crates and avoid unnecessary restructuring.

## Updated Roadmap

See the milestone table above (Phases 1�9 map to the numbered milestones; N1�N6 post-RC items remain as tracked next steps).

## Documentation Updates

Update the existing documentation to explain:
- The new hybrid development strategy.
- The two model-development tracks.
- The GTX 1060 6GB hardware target.
- The unified vision requirement.
- The foundation-model evaluation process.
- The Pure Rust runtime direction.
- The GPU backend investigation.
- Quantization and memory considerations.
- Fine-tuning and distillation.
- The updated roadmap.
- Foundation-model licensing requirements.

Update the repository wiki Markdown source under the existing `wiki/` directory if one exists. Do not confuse the repository's `wiki/` source directory with GitHub's separately hosted Wiki. Keep the documentation consistent across the README, architecture documents, roadmap, and wiki.

## Restrictions

- Preserve Pure Rust for Alien's own implementation.
- Do not introduce Python, C, or C++ as Alien's own implementation or training pipeline.
- Do not introduce an external ML runtime as a permanent dependency without explicit architectural justification.
- Do not remove the existing scratch-trained model.
- Do not replace the existing Transformer unnecessarily.
- Do not assume CUDA 13 works on Pascal.
- Do not promise that a 4B model will fit in 6 GB until measured.
- Do not introduce placeholder functionality presented as implemented.
- Do not claim a foundation model is MIT-licensed unless its actual license permits that.
- Do not commit or push changes unless explicitly requested.

## Completion Report

After updating the repository, report:
1. Files changed.
2. Existing architecture preserved.
3. Updated development direction.
4. Hardware compatibility findings.
5. Foundation models documented.
6. Backend recommendations and unresolved compatibility questions.
7. Updated roadmap.
8. Documentation changes.
9. Tests performed.
10. Remaining work.

This task is a planning and architecture update, not implementation of the entire new runtime. Do not claim that Alien can already run vision-language foundation models on the GTX 1060.

The objective is to establish a technically realistic direction for building a fast, locally running coding assistant with unified image understanding.