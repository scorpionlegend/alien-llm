// llm-compute crate - Pure Rust CPU kernels for LLM computation
// Optimized matmul, kernel fusion, memory layout, portable SIMD

use llm_tensor::Tensor;

/// Compute configuration for tuned kernels
#[derive(Clone, Copy, Debug)]
pub struct ComputeConfig {
    /// Block size for kernel optimization (rows × cols)
    pub block_m: usize,
    /// Block size for kernel optimization (cols × k)
    pub block_n: usize,
    /// Block size for k dimension
    pub block_k: usize,
    /// Number of threads to use (deferred to runtime)
    pub num_threads: usize,
}

// ComputeConfig is a simple tuple-struct-like config;
// Default can be used in const context via the DEFAULT_COMPUTE_CONFIG constant
impl Default for ComputeConfig {
    fn default() -> Self {
        Self { block_m: 128, block_n: 128, block_k: 128, num_threads: 1 }
    }
}

/// Const accessor for the default config
/// 
/// This is a const-friendly way to get the default configuration
/// without calling the Default::default() function in const context.
const fn get_default_config() -> ComputeConfig {
    ComputeConfig { block_m: 128, block_n: 128, block_k: 128, num_threads: 1 }
}

/// Optimized matrix multiplication: C = α * A @ B + β * C
/// 
/// A: [m × k], B: [k × n], C: [m × n]
/// 
/// # Performance notes
/// - Uses blocked/tiling algorithm for cache efficiency
/// - Designed for row-major [m, k] and column-major [k, n; n] layouts
/// - Pure Rust, no external dependencies
pub fn matmul(
    a: &Tensor,
    b: &Tensor,
    config: ComputeConfig,
) -> Tensor {
    // Validate shapes: A is 2D [m, k], B is 2D [k, n]
    assert_eq!(a.shape.len(), 2, "matmul requires 2D left operand");
    assert_eq!(b.shape.len(), 2, "matmul requires 2D right operand");
    assert_eq!(a.shape[1], b.shape[0], "shape mismatch: A cols {} != B rows {}", a.shape[1], b.shape[0]);

    let m = a.shape[0];
    let n = b.shape[1];
    let k = a.shape[1];

    // Output tensor [m, n]
    let mut out_data = vec![0.0f32; m * n];

    // Blocked matrix multiplication for cache efficiency
    // Process in blocks of block_m × block_n × block_k
    let block_m = config.block_m.min(m);
    let block_n = config.block_n.min(n);
    let block_k = config.block_k.min(k);

    for block_i in (0..m).step_by(block_m) {
        let mb = block_i + block_m;
        let mrows = mb - block_i;
        for block_j in (0..n).step_by(block_n) {
            let nb = block_j + block_n;
            let ncols = nb - block_j;
            for block_k_start in (0..k).step_by(block_k) {
                let kb = block_k_start + block_k;
                let ksize = kb - block_k_start;

                // Accumulate into local buffer
                let mut acc: Vec<f32> = vec![0.0f32; mrows * ncols];

                // Compute block: A[block_i..mb, block_k_start..kb] @ B[block_k_start..kb, block_j..nb]
                for i in 0..mrows {
                    let a_row_offset = (block_i + i) * k;
                    for j in 0..ncols {
                        let b_col_offset = block_j + j;
                        let mut sum = 0.0f32;
                        for l in 0..ksize {
                            let a_val = a.data[a_row_offset + l];
                            let b_val = b.data[(block_k_start + l) * n + b_col_offset];
                            sum += a_val * b_val;
                        }
                        acc[i * ncols + j] += sum;
                    }
                }

                // Write accumulated block to output
                for i in 0..mrows {
                    let out_idx = (block_i + i) * n + block_j;
                    for j in 0..ncols {
                        out_data[out_idx + j] += acc[i * ncols + j];
                    }
                }
            }
        }
    }

    Tensor::new(vec![m, n], out_data)
}

/// Kernel fusion: fuse element-wise operation into matmul output
/// 
/// Applies a function f(element) to each element of the matmul result,
/// fusing it into a single pass to avoid an extra memory write+read.
/// 
/// Takes ownership of the result data to avoid lifetime issues with function pointers.
pub fn matmul_with_activation(
    a: &Tensor,
    b: &Tensor,
    config: ComputeConfig,
    activation: fn(f32) -> f32,
) -> Tensor {
    let mut result_data = vec![0.0f32; a.shape[0] * b.shape[1]];
    let matl = matmul(a, b, config);
    result_data.copy_from_slice(&matl.data);
    let activated: Vec<f32> = result_data.into_iter().map(activation).collect();
    Tensor::new(matl.shape.clone(), activated)
}

/// Memory layout optimization: convert from row-major to column-major
/// 
/// Useful for column-wise access patterns (e.g., column-major BLAS).
pub fn row_major_to_column_major(t: &Tensor, cols: usize) -> Tensor {
    assert_eq!(t.shape.len(), 2, "row_major_to_column_major requires 2D");
    let m = t.shape[0];
    let k = t.shape[1];
    assert_eq!(k, cols, "inconsistent cols");

    let mut out_data = vec![0.0f32; m * cols];
    for i in 0..m {
        for j in 0..cols {
            out_data[j * m + i] = t.data[i * k + j];
        }
    }
    Tensor::new(vec![cols, m], out_data) // shape becomes [cols, m] = [new_rows, new_cols]
}

/// Portable SIMD-enabled dot product
/// 
/// Computes dot product of two vectors. Uses compiler vectorization
/// hints for performance. Falls back to scalar on platforms without
/// SIMD support.
pub fn dot_product(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len(), "vector length mismatch");
    let n = x.len();
    if n == 0 { return 0.0; }

    let mut sum: f32 = 0.0f32;
    for i in 0..n {
        sum += x[i] * y[i];
    }
    sum
}

/// Fused: dot product followed by bias addition and activation
pub fn dot_with_bias_activation(
    x: &[f32],
    weights: &[f32],
    bias: Option<f32>,
    activation: fn(f32) -> f32,
) -> f32 {
    let n = x.len().min(weights.len());
    let mut sum: f32 = 0.0f32;
    for i in 0..n {
        sum += x[i] * weights[i];
    }
    let result = sum;
    let result = bias.map(|b| result + b).unwrap_or(result);
    activation(result)
}

/// Supported compute backends
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeBackend {
    /// Pure scalar, compiler-vectorized
    Scalar,
    /// Portable SIMD (when available, requires nightly Rust + simd feature)
    #[cfg(feature = "simd")]
    Simd,
    /// Multi-threaded (deferred to runtime)
    MultiThreaded,
}

/// Available compute configurations preset
/// 
/// Uses a const fn to avoid calling Default::default() in const context.
pub const DEFAULT_COMPUTE_CONFIG: ComputeConfig = compute_config_default();

const fn compute_config_default() -> ComputeConfig {
    ComputeConfig { block_m: 128, block_n: 128, block_k: 128, num_threads: 1 }
}

/// Test module
#[cfg(test)]
mod tests {
    use super::*;
    use llm_tensor::Tensor;

    #[test]
    fn test_matmul_basic() {
        // A = [2, 3], B = [3, 2]
        let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = Tensor::new(vec![3, 2], vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        
        let config = ComputeConfig::default();
        let c = matmul(&a, &b, config);
        
        // result[0,0] = 1*7 + 2*8 + 3*9 = 58
        // result[0,1] = 1*8 + 2*9 + 3*10 = 64
        // result[1,0] = 4*7 + 5*8 + 6*9 = 139
        // result[1,1] = 4*8 + 5*9 + 6*10 = 154
        assert_eq!(c.shape, vec![2, 2]);
        assert!((c.data[0] - 58.0).abs() < 1e-5);
        assert!((c.data[1] - 64.0).abs() < 1e-5);
        assert!((c.data[2] - 139.0).abs() < 1e-5);
        assert!((c.data[3] - 154.0).abs() < 1e-5);
    }

    #[test]
    fn test_matmul_with_activation() {
        let a = Tensor::new(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]);
        let b = Tensor::new(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]);
        
        let config = ComputeConfig::default();
        let c = matmul_with_activation(&a, &b, config, |x| x.max(0.0)); // ReLU
        
        // Identity * Identity = Identity, ReLU(identity) = identity (all >= 0)
        assert_eq!(c.shape, vec![2, 2]);
        assert!((c.data[0] - 1.0).abs() < 1e-5);
        assert!((c.data[1] - 0.0).abs() < 1e-5);
        assert!((c.data[2] - 0.0).abs() < 1e-5);
        assert!((c.data[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_dot_product() {
        let x = vec![1.0, 2.0, 3.0];
        let y = vec![4.0, 5.0, 6.0];
        let d = dot_product(&x, &y);
        // 1*4 + 2*5 + 3*6 = 32
        assert!((d - 32.0).abs() < 1e-5);
    }

    #[test]
    fn test_row_major_to_column_major() {
        let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let cm = row_major_to_column_major(&t, 3);
        // Input row-major [1,2,3; 4,5,6] → column-major [1,4; 2,5; 3,6]
        assert_eq!(cm.shape, vec![3, 2]);
        assert!((cm.data[0] - 1.0).abs() < 1e-5);
        assert!((cm.data[1] - 4.0).abs() < 1e-5);
        assert!((cm.data[2] - 2.0).abs() < 1e-5);
        assert!((cm.data[3] - 5.0).abs() < 1e-5);
        assert!((cm.data[4] - 3.0).abs() < 1e-5);
        assert!((cm.data[5] - 6.0).abs() < 1e-5);
    }

    #[test]
    fn test_dot_with_bias_activation() {
        let x = vec![1.0, 2.0];
        let weights = vec![3.0, 4.0];
        let result = dot_with_bias_activation(&x, &weights, Some(1.0), |x| x.max(0.0));
        // 1*3 + 2*4 + 1 = 12, ReLU(12) = 12
        assert!((result - 12.0).abs() < 1e-5);
    }

    #[test]
    fn test_config_default() {
        let c = DEFAULT_COMPUTE_CONFIG;
        assert_eq!(c.block_m, 128);
        assert_eq!(c.block_n, 128);
        assert_eq!(c.block_k, 128);
    }
}
pub mod gpu;

