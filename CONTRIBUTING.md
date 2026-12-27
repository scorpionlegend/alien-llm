# Contributing to Alien LLM

Thanks for contributing to Alien LLM.

## Principles

- **Pure Rust only**: no C/C++ dependencies, no Python wrappers, no external ML frameworks.
- **Cross-platform**: changes should work on Windows, Linux, and macOS.
- **Reproducibility**: prefer deterministic tests and document benchmark hardware/commands.
- **Docs + code**: update docs/roadmap status when behavior or milestone state changes.

## Development

```bash
# Format (if rustfmt installed)
cargo fmt --all

# Run tests
cargo test --workspace
```

## Pull Requests

- Keep PRs focused and small when possible.
- Add/update tests for behavior changes.
- Document user-visible changes in `CHANGELOG.md` when appropriate.
- Do not mark roadmap milestones complete unless the implementation/tests/docs support it.

## Reporting Issues

- Use GitHub Issues for bugs/features.
- Include OS, Rust version, command run, and logs/output.
- For security issues, follow `SECURITY.md` (do not open a public issue).
