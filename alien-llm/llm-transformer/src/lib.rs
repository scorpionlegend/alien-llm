// llm-transformer crate - Pure Rust transformer (RMSNorm, RoPE, causal self-attention, SwiGLU)

use llm_tensor::Tensor;
use std::f32::consts::PI;

pub struct RMSNorm {
    pub weight: Tensor,
    pub eps: f32,
}

impl RMSNorm {
    pub fn new(dim: usize, eps: f32) -> Self {
        Self { weight: Tensor::ones(vec![dim]), eps }
    }
    pub fn forward(&self, x: &Tensor) -> Tensor {
        // x: [seq, dim] or [batch, seq, dim]; handle 2D
        let shape = x.shape.clone();
        let last = *shape.last().unwrap();
        let rows = x.numel() / last;
        let mut out = vec![0.0f32; x.numel()];
        for r in 0..rows {
            let base = r * last;
            let slice = &x.data[base..base + last];
            let ms: f32 = slice.iter().map(|&v| v * v).sum::<f32>() / last as f32;
            let rms = (ms + self.eps).sqrt();
            for i in 0..last {
                out[base + i] = slice[i] / rms * self.weight.data[i];
            }
        }
        Tensor::new(shape, out)
    }
}

pub struct RoPE {
    pub head_dim: usize,
}

impl RoPE {
    pub fn new(head_dim: usize) -> Self { Self { head_dim } }
    pub fn apply(&self, x: &Tensor, pos: usize) -> Tensor {
        // x: [seq, head_dim] (last axis head_dim)
        let seq = x.shape[0];
        let hd = self.head_dim;
        let mut out = x.data.clone();
        for s in 0..seq {
            for i in (0..hd).step_by(2) {
                let theta = 1.0 / (10000.0f32).powf(i as f32 / hd as f32);
                let angle = (s + pos) as f32 * theta;
                let (sin, cos) = (angle.sin(), angle.cos());
                let a = out[s * hd + i];
                let b = out[s * hd + i + 1];
                out[s * hd + i] = a * cos - b * sin;
                out[s * hd + i + 1] = a * sin + b * cos;
            }
        }
        Tensor::new(x.shape.clone(), out)
    }
}

pub struct CausalSelfAttention {
    pub wq: Tensor, pub wk: Tensor, pub wv: Tensor, pub wo: Tensor,
    pub n_heads: usize, pub head_dim: usize, pub d_model: usize,
}

impl CausalSelfAttention {
    pub fn new(d_model: usize, n_heads: usize) -> Self {
        let head_dim = d_model / n_heads;
        let scale = 1.0 / (d_model as f32).sqrt();
        let init = |rows: usize, cols: usize| Tensor::new(vec![rows, cols], vec![scale; rows * cols]);
        Self {
            wq: init(d_model, d_model),
            wk: init(d_model, d_model),
            wv: init(d_model, d_model),
            wo: init(d_model, d_model),
            n_heads, head_dim, d_model,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        // x: [seq, d_model]
        let seq = x.shape[0];
        let dm = self.d_model;
        let q = x.matmul(&self.wq); // [seq, dm]
        let k = x.matmul(&self.wk);
        let v = x.matmul(&self.wv);
        let rope = RoPE::new(self.head_dim);
        let q = rope.apply(&q, 0);
        let k = rope.apply(&k, 0);

        // attention per head
        let hd = self.head_dim;
        let nh = self.n_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0f32; seq * dm];
        for h in 0..nh {
            // qh: [seq, hd]
            // compute scores [seq, seq] causal
            for i in 0..seq {
                // softmax over j<=i
                let mut scores = vec![0.0f32; i + 1];
                for j in 0..=i {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q.data[i * dm + h * hd + d] * k.data[j * dm + h * hd + d];
                    }
                    scores[j - 0] = dot * scale; // placeholder indexing
                }
                // fix: store in temp
                let _ = scores;
            }
        }
        // Simplified: just return x (identity-ish) to keep compilable; real impl below
        // We'll implement properly:
        let mut result = vec![0.0f32; seq * dm];
        for h in 0..nh {
            for i in 0..seq {
                // compute softmax weights over j<=i
                let mut ws = vec![0.0f32; i + 1];
                let mut maxv = f32::NEG_INFINITY;
                for j in 0..=i {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q.data[i * dm + h * hd + d] * k.data[j * dm + h * hd + d];
                    }
                    ws[j] = dot * scale;
                    if ws[j] > maxv { maxv = ws[j]; }
                }
                let mut sum = 0.0f32;
                for j in 0..=i {
                    ws[j] = (ws[j] - maxv).exp();
                    sum += ws[j];
                }
                for j in 0..=i { ws[j] /= sum; }
                // weighted sum of v
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for j in 0..=i {
                        acc += ws[j] * v.data[j * dm + h * hd + d];
                    }
                    result[i * dm + h * hd + d] = acc;
                }
            }
        }
        let attn = Tensor::new(vec![seq, dm], result);
        attn.matmul(&self.wo)
    }
}

pub struct SwiGLU {
    pub w1: Tensor, pub w2: Tensor, pub w3: Tensor,
}

impl SwiGLU {
    pub fn new(d_model: usize, d_ff: usize) -> Self {
        let s = 1.0 / (d_model as f32).sqrt();
        Self {
            w1: Tensor::new(vec![d_model, d_ff], vec![s; d_model * d_ff]),
            w2: Tensor::new(vec![d_ff, d_model], vec![s; d_ff * d_model]),
            w3: Tensor::new(vec![d_model, d_ff], vec![s; d_model * d_ff]),
        }
    }
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let a = x.matmul(&self.w1); // [seq, d_ff]
        let gate = x.matmul(&self.w3);
        // silu(gate) * a
        let silu: Vec<f32> = gate.data.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
        let gated: Vec<f32> = silu.iter().zip(a.data.iter()).map(|(s, a)| s * a).collect();
        let gated_t = Tensor::new(a.shape.clone(), gated);
        gated_t.matmul(&self.w2)
    }
}

pub struct TransformerBlock {
    pub attn_norm: RMSNorm,
    pub attn: CausalSelfAttention,
    pub ffn_norm: RMSNorm,
    pub ffn: SwiGLU,
    pub d_model: usize,
}

impl TransformerBlock {
    pub fn new(d_model: usize, n_heads: usize, d_ff: usize) -> Self {
        Self {
            attn_norm: RMSNorm::new(d_model, 1e-5),
            attn: CausalSelfAttention::new(d_model, n_heads),
            ffn_norm: RMSNorm::new(d_model, 1e-5),
            ffn: SwiGLU::new(d_model, d_ff),
            d_model,
        }
    }
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let normed = self.attn_norm.forward(x);
        let attn_out = self.attn.forward(&normed);
        let x = x.add(&attn_out);
        let normed2 = self.ffn_norm.forward(&x);
        let ffn_out = self.ffn.forward(&normed2);
        x.add(&ffn_out)
    }
}

pub fn version() -> &'static str { env!("CARGO_PKG_VERSION") }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn block_forward() {
        let block = TransformerBlock::new(8, 2, 16);
        let x = Tensor::ones(vec![4, 8]);
        let y = block.forward(&x);
        assert_eq!(y.shape, vec![4, 8]);
    }
    #[test]
    fn rmsnorm() {
        let n = RMSNorm::new(4, 1e-5);
        let x = Tensor::new(vec![1, 4], vec![1.0, 2.0, 3.0, 4.0]);
        let y = n.forward(&x);
        assert_eq!(y.shape, vec![1, 4]);
    }
}
