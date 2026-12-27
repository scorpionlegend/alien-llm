# Training (llm-training)

## Overview

`llm-training` provides a pure-Rust training loop for Alien LLM models:

- **AdamW optimizer** (decoupled weight decay)
- **Next-token prediction** training objective (cross-entropy)
- **Checkpoint save/load** and training resumption
- **Loss tracking/logging**
- Simple **learning-rate schedule** helper

## AdamW

`AdamW` maintains per-parameter first/second moment estimates (`m`, `v`) and a step counter.

```rust
use llm_training::AdamW;

let mut params = vec![0.0f32; 10];
let grads = vec![0.1f32; 10];
let mut opt = AdamW::new(params.len(), 1e-3, 0.9, 0.999, 1e-8, 0.01);
opt.step(&mut params, &grads);
```

Hyperparameters:
- `lr`: learning rate
- `beta1`, `beta2`: moment decay rates
- `eps`: numerical stability
- `weight_decay`: decoupled weight decay

## Next-token prediction

The crate includes a small reference linear LM (`TinyLinearLM`) and helpers for building next-token datasets from token IDs:

- `make_next_token_dataset(token_ids, vocab_size)` creates `(one_hot(input), target)` pairs.
- `cross_entropy` + `softmax` compute the next-token loss.
- `train_loop` runs batched training steps and logs loss.

## Checkpoint format

Checkpoints are saved as a simple human-readable text file (`.ckpt`) with key/value fields:

- `step`, `loss`, `lr`, `beta1`, `beta2`, `eps`, `weight_decay`, `t`
- `m=` comma-separated first moments
- `v=` comma-separated second moments
- `params=` comma-separated model parameters

This format is pure Rust/std, portable, and easy to inspect.

### Save / load / resume

```rust
use llm_training::{Checkpoint, AdamW};
use std::path::Path;

let ck = Checkpoint::from_state(step, loss, &opt, &params);
ck.save(Path::new("model.ckpt")).unwrap();

let loaded = Checkpoint::load(Path::new("model.ckpt")).unwrap();
let (opt2, params2) = loaded.into_optimizer_and_params();
// resume training with opt2/params2
```

## Loss tracking

`TrainingLog` stores per-step losses and prints progress to stdout.

## Recommended hyperparameters (starting point)

- `lr`: 3e-4 (AdamW default), 1e-2 to 1e-1 for tiny linear toy models
- `beta1`: 0.9
- `beta2`: 0.999
- `eps`: 1e-8
- `weight_decay`: 0.0 to 0.1

Use `linear_lr_schedule` for simple step decay.
