# Dataset Splitting

## API (`llm-dataset`)

`Dataset::split(&self, config: &SplitConfig) -> Result<DatasetSplit, SplitError>`

- `SplitConfig`: `train_ratio`, `val_ratio`, `test_ratio`, `seed` (default 0.8/0.1/0.1, seed 42)
- `DatasetSplit`: `train/validation/test` datasets, counts, duplicate stats, actual ratios, seed

## Duplicate detection

- Comparison key: normalize line endings (`\r\n`/`\r` -> `\n`), trim trailing whitespace per line, trim outer whitespace.
- Original passage text is preserved.
- Policy: keep the first occurrence of each unique passage (deterministic source order), remove redundant copies.
- Identical normalized passages cannot cross split boundaries.

## Determinism

- Split uses deterministic shuffle (`xorshift64*`) with explicit seed.
- Same dataset + config + seed => identical splits.
- `load_from_dir` sorts samples by source path for stable input order.

## CLI

```powershell
cargo run -p llm-cli -- split .\corpus --train 0.8 --val 0.1 --test 0.1 --seed 42
```

Output includes total/unique/duplicate counts, split counts, actual ratios, seed.

## Limitations

- Very small datasets may not be able to satisfy non-empty splits for all configured ratios.
- Ratios must sum to 1.0 (tolerance 1e-4).
- Splits are by passage/sample unit (file contents as loaded), not by token/window.
- Train/eval commands do not yet consume split outputs automatically (next step).