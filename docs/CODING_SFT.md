# Coding Capabilities & Instruction Tuning (Milestone 10)

## Overview

This milestone adds a baseline pure-Rust SFT (supervised fine-tuning) pipeline for coding instruction data.

Implemented in `llm-training`:
- `InstructionExample` / `SftDataset` for instruction-tuning dataset preparation
- Prompt/response formatting (`### Instruction / ### Input / ### Response`)
- Token-pair construction for SFT (`build_next_token_pairs`, response-only option)
- `sft_train_loop` for supervised next-token training
- Multi-language code prompt templates (Python, JavaScript, Rust)
- Simple generation evaluator (`evaluate_generation`)

## Dataset Format

Each example contains:
- `instruction`
- `input` (optional)
- `output`

Formatted into a single training text. SFT can train on response tokens only.

## Evaluation (baseline)

Heuristic checks:
- non-empty output
- contains code markers (`fn`, `def`, `function`, `{`, ```)

This is a baseline harness; model-quality evaluation should expand with task-specific tests.

## Notes

The current reference model is small (pure Rust CPU). This milestone provides the SFT/eval plumbing and a multi-language baseline; larger model quality improves with later training/inference/model milestones.
