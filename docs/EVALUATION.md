# Evaluation & Regression Harness (llm-eval)

## Features

- **Perplexity/accuracy**: `evaluate_next_token(model, pairs)` returns avg loss, perplexity, accuracy.
- **Code generation eval**: `evaluate_code_generation(...)` checks prompt outputs for expected keywords.
- **Tool-call format validation**: `validate_tool_call_format()` validates structured tool call schema/args.
- **Generation stability regression**: `generation_stability_check()` verifies deterministic same-seed output.

## Usage

```bash
cargo test -p llm-eval
```

This crate is intended as a lightweight regression harness for model/inference/tooling behavior.
