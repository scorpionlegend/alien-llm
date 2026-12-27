# Model Architecture (Milestone 8)

## Current Reference Model

`llm-model` provides `AlienModel`, a small pure-Rust trainable next-token language model used for the first end-to-end training/generation milestone.

### Architecture

- Token embedding lookup (per input token)
- Linear output projection to vocabulary logits
- Softmax + cross-entropy next-token objective
- AdamW optimizer (from `llm-training`)

Parameter layout:
- `embed[vocab_size * dim]`
- `out[vocab_size * dim]`
- `bias[vocab_size]`

This is intentionally minimal but fully trainable from scratch in pure Rust.

## Training

- Tokenizer: `llm-tokenizer` BPE (trained from corpus)
- Objective: next-token prediction
- Optimizer: AdamW (decoupled weight decay) + simple LR schedule
- Checkpointing: text `.ckpt` via `llm-training`

## Generation

- Greedy next-token generation from a prompt
- API: `generate_text(model, tokenizer, prompt, max_new_tokens)`

## Milestone 8 Validation Notes

Validated by `cargo test -p llm-model`:
- Trains on a small repeated code corpus (Rust function snippets)
- Loss decreases from initial to final logged step
- No NaN/Inf in parameters
- Generates text from a prompt (50+ new tokens)
- Checkpoint save/load/resume works

This milestone establishes the first working train+generate loop. Larger Transformer-based model training will build on `llm-transformer` + autograd in subsequent milestones.
