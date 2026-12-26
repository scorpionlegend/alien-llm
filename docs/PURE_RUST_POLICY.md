# Pure Rust Policy

## Policy Statement

**Alien LLM** is committed to being a Pure Rust Large Language Model implementation. This policy document defines what "Pure Rust" means for this project, how dependencies are audited, and the exceptions (if any) that may be granted.

## Core Requirements

### 1. No C/C++ Source Code
- The project must not include C or C++ source code
- No compilation of C/C++ code as part of the build process
- No inline assembly (asm!) except for absolutely critical, documented, and rare cases
- No external tools that compile C/C++ during build

### 2. No Python for Core Functionality
- Model training must not use Python
- Model inference must not use Python
- Core ML functionality must not depend on Python interpreters or pipelines
- Python may be used only as: a test harness, a documentation build tool, or a temporary wrapper (not for core ML)

### 3. No External ML Frameworks
- No PyTorch, TensorFlow, JAX, or similar frameworks
- No external inference runtimes (ONNX Runtime, TensorRT, etc.)
- No frameworks that link to C/C++ backends as their primary mode
- Rust ML crates are permitted if they are themselves Pure Rust

### 4. Permitted Rust Dependencies
Rust dependencies are allowed when they meet these criteria:
- The dependency's source code is entirely Rust (no C/C++ compilation)
- The dependency does not link to prohibited C/C++ libraries at runtime
- The dependency is widely used in the Rust ecosystem or has a clear Pure Rust alternative
- The dependency's licensing is compatible with MIT

### 5. Dependency Auditing Process
All new dependencies must pass the following audit:

#### Step 1: Source Code Review
- Review the dependency's Cargo.toml and source files
- Verify no `#[cfg(feature = "...")]` flags enable C/C++ compilation
- Check for `extern "C"` usage — acceptable if purely FFI to documented Rust-safe FFI
- Verify no `#[link]` or `external` linker dependencies that pull in C libraries

#### Step 2: Build Verification
- `cargo tree --installed` shows no unexpected C/C++ dependencies
- `cargo metadata` shows no native library dependencies unless documented
- Package builds on all three target platforms (Windows, Linux, macOS)

#### Step 3: Runtime Audit
- `ldd` (Linux) / `otool -L` (macOS) / `depends` (Windows) on the binary
- No prohibited C/C++ runtime libraries linked
- Any required system libraries are documented and acceptable

#### Step 4: Final Decision
- If all steps pass: dependency is approved
- If any step fails: dependency is rejected or alternative sought
- Documentation of the audit decision is recorded

## Prohibited Dependency Patterns

### ❌ Direct C/C++ Linking
```rust
// These patterns are prohibited:
extern "C" { fn some_c_function(); }  // Without rigorous audit
#[link(name = "some_c_lib")]         // Linking to C libraries
```

### ❌ C/C++ Build Dependencies
```toml
# These are prohibited in Cargo.toml:
dependencies = {
    "some-crate": "1.0",  // If crate compiles C/C++ code
}
```

### ❌ Python Wrappers
```toml
# These are prohibited:
dependencies = {
    "pyo3": "0.20",       // Python bindings
    "torchaudio": "0.8.", // PyTorch dependencies
    "tensorflow": "2.15.", // TensorFlow dependencies
}
```

## Acceptable Rust Dependencies (Examples)

### ✅ Standard Library Crates
- `ndarray` — Pure Rust numerical arrays (if no CBLAS linking)
- `nalgebra` — Pure Rust linear algebra
- `rand` — Random number generation
- `serde` + `serde_json` — Serialization
- `thiserror` — Error handling
- `anyhow` — Error handling
- `tracing` / `log` — Logging
- `clap` — CLI argument parsing
- `rustfft` — FFT if Pure Rust implementation
- `image` — Image processing (Pure Rust variants)

### ✅ Well-Audited ML-Adjacent Crates
- `tch-rs` — **CAUTION**: This is PyTorch Rust bindings — must be individually audited and likely rejected unless Pure Rust reimplementation
- `burn` — **REVIEW REQUIRED**: Check if Pure Rust or has C/C++ dependencies
- `candle` — **REVIEW REQUIRED**: Check licensing and dependency chain
- `nn-rs` — **PREFERRED**: If Pure Rust MLP/NN implementation

### ✅ Image and Text Processing
- `image` crate with `imageproc` — If Pure Rust implementations
- `flate2` — Compression (Pure Rust)
- `miniz_oxide` — Zlib alternative (Pure Rust)
- `bincode` / `postcard` — Binary serialization
- `tokenizers` — **REVIEW REQUIRED**: Check if this is Rust tokenizers (HuggingFace) or has C dependencies

## Forbidden Dependency Categories

### ❌ Anything Linked to BLAS/LAPACK
- OpenBLAS, MKL, Accelerate (macOS), etc.
- These introduce C/Fortran dependencies
- Pure Rust alternatives (nalgebra, ndarray with fallback) should be used instead

### ❌ CUDA/Runtime Dependencies
- CUDA toolkit dependencies
- cuDNN, NCCL, etc.
- GPU acceleration is a future goal, not a current dependency

### ❌ PyO3, PyO3, rust-pybind
- Python bindings of any kind for core functionality
- Even "safe" Python bindings introduce Python dependency

### ❌ TensorFlow Rust Bindings
- `tensorflow` crate — contains C/C++ dependencies
- `tf-sys` — Low-level, C-dependent

## Audit Checklist

When evaluating a new dependency, complete this checklist:

- [ ] Cargo.toml reviewed for version and source
- [ ] Source code inspected for C/C++ compilation
- [ ] `cargo tree` shows no hidden C/C++ deps
- [ ] Build succeeds on all three platforms
- [ ] Runtime library inspection (ldd/otool/depends) shows no prohibited libs
- [ ] License is compatible with MIT
- [ ] Maintainance status is healthy (active repo, responsive maintainers)
- [ ] Alternative Pure Rust crate exists (even if less featured)
- [ ] Audit decision documented in project records

## Dispute Resolution

If there is disagreement about whether a dependency is Pure Rust compatible:

1. **Technical Review:** Two maintainers independently audit the dependency
2. **Source Examination:** Full review of the dependency's build.rs, build files, and source
3. **Community Consultation:** If still unresolved, consult the Rust ML community
4. **Conservative Default:** If uncertainty remains, the dependency is rejected

## Policy History

| Version | Date | Change | Author |
|---------|------|--------|--------|
| v0.1.0 | 2026-12-26 | Initial policy creation | Project initiation |

## Exceptions

No exceptions to the Pure Rust policy have been granted as of the policy date. All dependencies must pass the auditing process. Future exceptions require a supermajority vote of core maintainers and full documentation of the rationale.

*This policy is enforceable blocks any PR that introduces a non-approved dependency. Exceptions require written approval from all core maintainers and are recorded in CHANGELOG.md.*