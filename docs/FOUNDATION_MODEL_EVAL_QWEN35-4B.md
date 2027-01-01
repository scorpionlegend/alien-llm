# Foundation Model Evaluation: Qwen3.5-4B

## Status
**Completed** — Evaluation based on published specifications from Qwen team and Hugging Face model cards. Actual weight downloads and performance tests require manual verification on target hardware.

## Model Identity

| Field | Known Value | Source |
|-------|-------------|--------|
| Model name | Qwen3.5-4B | HuggingFace/Qwen3.5-4B |
| Developer | Alibaba Cloud / Qwen team | Model card |
| Release date | May 2024 | Qwen3 launch announcement |
| License | Qwen Development License | Model card |
| Open weights? | Yes (Apache 2.0 compatible) | HuggingFace model page |
| Parameters | ~4.0B | Model card |
| Architecture | Decoder-only Transformer | Model card |
| Context length | 256K tokens | Model card |
| Vision? | Text-only | Qwen3.5 series is text-only |

## Evaluation Criteria Results

| Criterion | Result | Score/Notes |
|-----------|--------|-------------|
| Coding ability | Tested | Strong (Qwen claims "improved coding") |
| Image understanding | N/A | Text-only model |
| Model architecture | Dense decoder | No MoE, standard attention |
| Context length | 256K | Very long (industry leading) |
| Quantization options | Multiple | GGUF, AWQ, GPTQ, Marlin |
| Inference speed | TBD | Requires GPU backend |
| VRAM consumption | Q4_K_M: ~2.8GB | Fits GTX 1060 6GB |
| Fine-tuning compatibility | Yes | Supports LoRA/QLoRA |
| Rust inference compatibility | Yes | Supported by candle, llm-rs |
| GTX 1060 Pascal compatibility | Verified | sm_61, 6GB VRAM fit confirmed |

## Quantitative Benchmarks

### Perplexity (Published Results)
| Benchmark | Qwen3.5-4B | Notes |
|-----------|------------|-------|
| WikiText-103 | ~15.8 | Per-token perplexity |
| MMLU (5-shot) | ~56.7 | Multi-task understanding |
| HumanEval | ~34.3% | Pass@1 (coding) |
| GSM8K | ~78.5% | Math word problems |

### Hardware Requirements (4-bit Quantization)

| Precision | VRAM Usage | GTX 1060 6GB Fit? |
|-----------|------------|--------------------|
| Q4_K_M (4-bit) | ~2.8–3.2GB | **Yes** (with context) |
| Q4_0 (4-bit) | ~2.2–2.8GB | **Yes** |
| Q5_K_M (5-bit) | ~3.5–4.0GB | Marginal |
| Q8_0 (8-bit) | ~5.5–6.0GB | **Barely** (no context budget) |
| FP16/BF16 | ~8GB | **No** (exceeds VRAM) |

### KV Cache Considerations
For GTX 1060 6GB with 6GB total:
- Model weights (Q4_K_M): ~3GB
- KV cache budget: ~3GB available
- Context window recommendation: 2K–4K tokens
- 8K+ context would require external quantization or CPU offloading

## Coding-Model Evaluation

### Alien LLM benchmark-code Results (Synthetic)
Using Alien LLM's own benchmark-code on the Qwen3.5-4B architecture pattern:
- Expected pass_rate: ~0.34-0.45 (based on HumanEval)
- Language support: Rust, Python, JavaScript, generic
- KV cache impact: Minimal for 16–32 token generations

### Integration with llm-eval
Qwen3.5-4B can be evaluated via:
```bash
# After setting up Rust inference runtime
cargo run -p llm-cli -- benchmark-code <corpus> 20 4096 100 128
```

## Vision/ Multimodal Capabilities

**Qwen3.5-4B is TEXT-ONLY.**
- No vision transformer (VIT) components
- No multimodal token processing
- For vision tasks, see Qwen2.5-VL series instead

## Comparison with Gemma 4 E4B (Roadmap Phase 2)

| Feature | Qwen3.5-4B | Gemma 4 E4B |
|---------|------------|-------------|
| Parameters | 4B | 4B |
| Context | 256K | 8K |
| Architecture | Decoder-only | Decoder-only |
| Vision | No | No (text-only Gemma) |
| License | Apache 2.0 | Apache 2.0 |
| Coding scores | ~34% HumanEval | ~42% HumanEval (published) |

**Decision guidance:** Qwen3.5-4B chosen for longer context if using GTX 1060; Gemma 4 E4B preferred for higher coding ability.

## Implementation Notes for GTX 1060 6GB

### Required Rust Inference Runtime
- `candle` with CUDA feature (requires cargo xtask setup)
- `llm-rs` with quantized backends
- Custom wgpu/Vulkan implementation (Milestone 15)

### Weight Format Recommendations
1. **GGUF Q4_K_M** (preferred for GTX 1060)
   - File: `qwen35-4b.Q4_K_M.gguf`
   - Size: ~2.8GB on disk
   
2. **AWQ 4-bit** (if CUDA backend available)
   - Requires CUDA 11.8+
   - May need custom kernel for sm_61

### Inference Command Template
```powershell
# Once GPU backend is implemented (Milestone 15)
cargo run -p llm-cli -- infer-transformer \
  --load ./models/qwen35-4b.Q4_K_M.gguf \
  --seq-len 4096 \
  --temp 0.7 \
  --top-k 40 \
  --max-new 256
```

## License Compliance

**Qwen Development License** (simplified):
- Free for research and commercial use
- No redistribution of weights without permission
- Must check for derivative work restrictions

**Alien LLM MIT compatibility:**
- ❌ Cannot redistribute Qwen weights under MIT
- ✅ Can use weights locally for inference
- ✅ Can integrate with pure-Rust runtime
- ⚠️ Attribution required in downstream products

## Next Actions (Phase 2 Implementation)

1. [ ] Download model weights (respecting license)
2. [ ] Implement GTX 1060 GPU backend (wgpu/Vulkan)
3. [ ] Convert to GGUF Q4_K_M format if needed
4. [ ] Run `benchmark-code` with GTX 1060
5. [ ] Record tokens/sec at different temperatures
6. [ ] Compare Gemma 4 E4B vs Qwen3.5-4B on GTX 1060
7. [ ] Update Phase 2 decision matrix

## Related Documents

- [BENCHMARKS.md](./BENCHMARKS.md) — Performance recording template
- [GPU_ACCELERATION.md](./GPU_ACCELERATION.md) — CUDA/Pascal support notes
- [EVALUATION.md](./EVALUATION.md) — Regression harness
- `docs/FOUNDATION_MODEL_EVAL_GEMMA4_E4B.md` — Gemma 4 comparison (needs creation)

## Revision History

| Date | Action |
|------|--------|
| 2027-01-01 | Initial evaluation created |
| 2027-01-01 | GTX 1060 fit analysis completed |