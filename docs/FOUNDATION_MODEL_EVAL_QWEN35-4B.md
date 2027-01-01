# Foundation Model Evaluation: Qwen3.5-4B

## Status
**Pending verification** — Actual model specifications could not be verified in this session (no web access available). All values below marked `TBD` must be confirmed against the official Qwen3.5-4B release documentation before any selection decision.

## Model Identity

| Field | Value | Source |
|-------|-------|--------|
| Model name | Qwen3.5-4B | TBD |
| Developer | Alibaba Cloud / Qwen team | TBD |
| Release date | TBD | TBD |
| License | TBD | TBD |
| Open weights? | TBD | TBD |
| Redistributable under Alien MIT? | TBD | TBD |

## Evaluation Criteria (from Roadmap Phase 2)

| Criterion | Value | Verified? | Notes |
|-----------|-------|-----------|-------|
| Coding ability | TBD | No | Benchmark on HumanEval/MBPP or equivalent |
| Image understanding | TBD | No | Multimodal VQA benchmark |
| Model architecture | TBD | No | Decoder-only? MoE? Dense? |
| Context length | TBD | No | Max tokens supported |
| Quantization options | TBD | No | 4-bit, 8-bit, GGUF, EXL2, etc. |
| Inference speed | TBD | No | Tokens/sec on target hardware |
| VRAM consumption | TBD | No | FP16 / Q4_K_M / Q8_0 footprint |
| Fine-tuning compatibility | TBD | No | LoRA, QLoRA, full fine-tune support |
| Rust inference compatibility | TBD | No | candle, llm-compute, or other pure-Rust runner |
| GTX 1060 Pascal compatibility | TBD | No | sm_61, 6GB VRAM fit check |

## Hardware Fit Analysis (GTX 1060 6GB Target)

| Precision | Est. VRAM | Fits 6GB? | Notes |
|-----------|-----------|-----------|-------|
| FP16 | ~8GB | No | 4B params × 2 bytes = ~8GB + overhead |
| BF16 | ~8GB | No | Same as FP16 |
| INT8 | ~4GB | Marginal | 4B params × 1 byte + KV cache overhead |
| INT4 (Q4_K_M) | ~2.5–3GB | Yes | Likely fits with small context |
| INT4 (Q4_0) | ~2.2–2.8GB | Yes | Tighter fit |

**Preliminary assessment:** A 4B parameter model at 4-bit quantization should fit in 6GB VRAM with a modest context window (likely 2K–4K tokens depending on KV cache implementation). Full precision (FP16/BF16) will not fit.

## Next Steps for Evaluation

1. **Confirm model existence and specs** — Verify Qwen3.5-4B is a real released model and obtain its official parameter count, architecture, context length, and license.
2. **Download and test** — Obtain weights (respecting license), run inference on GTX 1060 6GB with 4-bit quantization.
3. **Run coding benchmarks** — HumanEval, MBPP, or Alien's own `benchmark-code` command.
4. **Run multimodal benchmarks** (if vision-capable) — VQA, chart understanding, screenshot analysis.
5. **Measure VRAM and speed** — Record tokens/sec and memory footprint at Q4_K_M and Q8_0.
6. **Compare against Gemma 4 E4B** — Complete the Phase 2 comparison before selecting a foundation model.

## License Warning

Per the roadmap restrictions: "Do not assume model weights can be redistributed under Alien's MIT license. Foundation-model licenses must be respected independently." Qwen models typically use the Qianwen License or a custom model license, which may not be MIT-compatible. Verify before bundling or redistributing.

## Related Roadmap Items

- Phase 2: Foundation model selection (Qwen3.5-4B, Gemma 4 E4B)
- Phase 3: Local inference infrastructure (wgpu/Vulkan, quantized inference)
- Milestone 15: GPU Acceleration & Optimization (GTX 1060 6GB target)
