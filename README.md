# Alien LLM

A Pure Rust Large Language Model implementation — coding, multimodal understanding, and tool use — trained from scratch, no Python/C/C++ dependencies.

## Status

Foundation stage (`v0.0.1`). Workspace compiles; all crates are placeholders.

## Structure

Cargo workspace under `alien-llm/` with 16 crates: `llm-core`, `llm-tensor`, `llm-autograd`, `llm-compute`, `llm-tokenizer`, `llm-model`, `llm-transformer`, `llm-training`, `llm-dataset`, `llm-inference`, `llm-format`, `llm-vision`, `llm-multimodal`, `llm-tools`, `llm-agent`, `llm-cli`.

## Build

```sh
cargo build
cargo run -p llm-cli
```

## License

MIT. See `LICENSE`.