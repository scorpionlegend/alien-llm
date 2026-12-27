# Dataset Pipeline (llm-dataset)

## Features

- **Load**: `Dataset::load_text_file`, `Dataset::load_from_dir` (recursive, extension filter)
- **Stream**: `Dataset::stream_lines` for line-iterator streaming
- **Shuffle**: deterministic seeded `shuffle(...)` (xorshift64*)
- **Token packing**: `pack_tokens(tokens, seq_len)` fixed-length sequences
- **Sliding windows**: `sliding_windows(tokens, window, stride)`
- **Batching**: `batch_sequences(items, batch_size)`
- **Artifacts**: `TokenDataset::save/load` (plain text, one sequence per line)
- **Training pairs**: `next_token_pairs(sequences)`

## Format

Token dataset artifact is a plain-text file:
- one sequence per line
- space-separated token ids

This is pure Rust, portable, and easy to inspect.
