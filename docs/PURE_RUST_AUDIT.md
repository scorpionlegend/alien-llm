# Pure Rust Dependency Audit

Date: 2026-12-27

## Policy

- No C/C++ dependencies
- No Python bindings/wrappers
- No external ML frameworks
- Pure Rust workspace

## Audit Result (PASS)

Audited via `cargo metadata --no-deps` for workspace members.

### Workspace member dependencies

All workspace crates use only path dependencies to other workspace crates, or no dependencies at all.

- `llm-core`: none
- `llm-tensor`: none
- `llm-autograd`: llm-tensor
- `llm-compute`: llm-tensor
- `llm-tokenizer`: none
- `llm-model`: llm-tokenizer, llm-training
- `llm-training`: none
- `llm-transformer`: llm-tensor, llm-autograd
- `llm-dataset`: none
- `llm-inference`: none
- `llm-format`: none
- `llm-vision`: none
- `llm-multimodal`: llm-vision
- `llm-tools`: none
- `llm-agent`: none
- `llm-cli`: none

### External dependencies

- **None** (no crates.io/external dependencies in member graphs).

### Notes

- `cargo tree -i cc` did not match any packages.
- Unused workspace dependency declarations were removed from root `Cargo.toml` to keep the audit unambiguous.
- Future dependencies must be audited for pure-Rust compatibility before addition.
