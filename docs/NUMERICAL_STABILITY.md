# Numerical Stability & Reproducibility

## Practices Used

- **Softmax stability:** softmax implementations subtract max logit before exp.
- **Epsilon/clamping:** cross-entropy clamps probabilities (`1e-9`) to avoid `ln(0)`.
- **Finite checks:** model includes `has_nan_or_inf()` checks in tests.
- **Deterministic initialization:** reference models use deterministic weight init (no RNG).
- **Deterministic sampling option:** inference sampling uses seeded xorshift RNG (`GenerationConfig.seed`).
- **Deterministic tests:** unit tests use fixed inputs/seeds and assert exact/bounded outcomes.

## Reproducibility Notes

- Same code + same inputs + same seed => same sampling outputs.
- Floating-point results may vary slightly across platforms/compilers/CPU targets; tests use tolerances where appropriate.
- Benchmarks must be reported with documented hardware/OS/command (see `docs/BENCHMARKS.md`).

## Remaining Work

- Add broader numeric fuzz/property tests.
- Add deterministic mode flags across training/inference pipelines.
- Record hardware-specific benchmark baselines on target platforms.
