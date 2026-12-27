# Inference (llm-inference)

## Overview

`llm-inference` provides pure-Rust generation utilities:

- Greedy decoding
- Top-k sampling
- Top-p (nucleus) sampling
- Temperature control
- Token window truncation
- Batch generation

## API

- `SamplingStrategy` — `Greedy | TopK { k } | TopP { p }`
- `GenerationConfig` — `max_new_tokens`, `temperature`, `strategy`, `window_size`, `seed`
- `sample_next(logits, config, rng)` — select next token
- `truncate_window(tokens, window_size)` — keep last N tokens
- `generate(prompt, config, next_logits_fn)` — autoregressive generation
- `batch_generate(prompts, config, next_logits_fn)` — generate for multiple prompts

## Notes

- Sampling uses a small deterministic xorshift RNG (seeded) for reproducibility.
- Temperature scales logits before softmax.
- Top-k keeps the k highest-probability tokens; top-p keeps the smallest prefix with cumulative prob >= p.
- Window truncation limits context passed to the model callback.
