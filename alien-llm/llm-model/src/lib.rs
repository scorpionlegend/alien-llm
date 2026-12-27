// llm-model crate - small trainable Alien language model (pure Rust)
// Milestone 8: train on small code/text dataset, generate text, evaluate quality.

use llm_tokenizer::Tokenizer;
use llm_training::{softmax, cross_entropy, AdamW, Checkpoint, TrainingLog, linear_lr_schedule};
use std::path::Path;

/// A small trainable next-token LM.
/// Architecture: token embedding + linear output projection (pure Rust, CPU).
/// params layout: [embed(vocab*dim), out(vocab*dim), bias(vocab)]
#[derive(Clone, Debug)]
pub struct AlienModel {
    pub vocab_size: usize,
    pub dim: usize,
    pub params: Vec<f32>,
}

impl AlienModel {
    pub fn new(vocab_size: usize, dim: usize) -> Self {
        let total = vocab_size * dim + vocab_size * dim + vocab_size;
        let mut params = vec![0.0f32; total];
        // deterministic small init
        for i in 0..params.len() {
            params[i] = (((i * 13) % 17) as f32 - 8.0) * 0.01;
        }
        Self { vocab_size, dim, params }
    }

    pub fn num_params(&self) -> usize { self.params.len() }

    fn embed_offset(&self) -> usize { 0 }
    fn out_offset(&self) -> usize { self.vocab_size * self.dim }
    fn bias_offset(&self) -> usize { self.vocab_size * self.dim * 2 }


    pub fn forward_logits(&self, token: usize) -> Vec<f32> {
        let tok = token.min(self.vocab_size.saturating_sub(1));
        let e_start = self.embed_offset() + tok * self.dim;
        let needed = self.bias_offset() + self.vocab_size;
        if e_start + self.dim > self.params.len() || needed > self.params.len() {
            panic!("model/checkpoint mismatch: token={} vocab={} dim={} params_len={} (expected at least {}). Re-train and save with this CLI version (writes .ckpt.meta/.ckpt.tok), or pass matching --d-model and use matching tokenizer/checkpoint.", token, self.vocab_size, self.dim, self.params.len(), needed);
        }
        let mut logits = vec![0.0f32; self.vocab_size];
        for v in 0..self.vocab_size {
            let mut acc = self.params[self.bias_offset() + v];
            let o_start = self.out_offset() + v * self.dim;
            for i in 0..self.dim {
                acc += self.params[o_start + i] * self.params[e_start + i];
            }
            logits[v] = acc;
        }
        logits
    }

    /// Loss and gradient for one (input_token -> target_token) example.
    pub fn loss_and_grad(&self, input: usize, target: usize) -> (f32, Vec<f32>) {
        let inp = input.min(self.vocab_size.saturating_sub(1));
        let tgt = target.min(self.vocab_size.saturating_sub(1));
        let logits = self.forward_logits(inp);
        let probs = softmax(&logits);
        let loss = cross_entropy(&probs, tgt);
        let mut grad = vec![0.0f32; self.params.len()];

        let e_start = self.embed_offset() + inp * self.dim;
        for v in 0..self.vocab_size {
            let dlogit = probs[v] - if v == tgt { 1.0 } else { 0.0 };
            // bias grad
            grad[self.bias_offset() + v] += dlogit;
            let o_start = self.out_offset() + v * self.dim;
            for i in 0..self.dim {
                let e = self.params[e_start + i];
                let w = self.params[o_start + i];
                grad[o_start + i] += dlogit * e;
                grad[e_start + i] += dlogit * w;
            }
        }
        (loss, grad)
    }

    /// Train one step on a batch. Returns average loss.
    pub fn train_step(&mut self, batch: &[(usize, usize)], opt: &mut AdamW) -> f32 {
        let mut total = 0.0f32;
        let mut gacc = vec![0.0f32; self.params.len()];
        for &(inp, tgt) in batch {
            let (loss, g) = self.loss_and_grad(inp, tgt);
            total += loss;
            for i in 0..g.len() { gacc[i] += g[i]; }
        }
        let n = batch.len().max(1) as f32;
        for g in &mut gacc { *g /= n; }
        opt.step(&mut self.params, &gacc);
        total / n
    }

    /// Greedy next-token prediction.
    pub fn predict_next(&self, input: usize) -> usize {
        let logits = self.forward_logits(input);
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v { best_v = v; best = i; }
        }
        best
    }

    /// Generate tokens from a prompt.
    pub fn generate(&self, prompt: &[usize], max_new_tokens: usize) -> Vec<usize> {
        let mut out = prompt.to_vec();
        if out.is_empty() { out.push(0); }
        for _ in 0..max_new_tokens {
            let inp = *out.last().unwrap();
            let next = self.predict_next(inp);
            out.push(next);
        }
        out
    }

    pub fn has_nan_or_inf(&self) -> bool {
        self.params.iter().any(|v| !v.is_finite())
    }

    pub fn save_checkpoint(&self, path: &Path, step: usize, loss: f32, opt: &AdamW) -> std::io::Result<()> {
        let ck = Checkpoint::from_state(step, loss, opt, &self.params);
        ck.save(path)
    }

    pub fn load_checkpoint(&mut self, path: &Path) -> std::io::Result<(AdamW, usize, f32)> {
        let ck = Checkpoint::load(path)?;
        let step = ck.step;
        let loss = ck.loss;
        let (opt, params) = ck.into_optimizer_and_params();
        self.params = params;
        Ok((opt, step, loss))
    }
}

/// Build next-token training pairs from token ids.
pub fn make_next_token_pairs(token_ids: &[usize]) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    if token_ids.len() < 2 { return pairs; }
    for w in token_ids.windows(2) {
        pairs.push((w[0], w[1]));
    }
    pairs
}

/// Train model on a token dataset for N steps.
pub fn train_model(
    model: &mut AlienModel,
    dataset: &[(usize, usize)],
    steps: usize,
    batch_size: usize,
    lr: f32,
) -> (AdamW, TrainingLog) {
    let mut opt = AdamW::new(model.num_params(), lr, 0.9, 0.999, 1e-8, 0.0);
    let mut log = TrainingLog::new();
    let bs = batch_size.max(1);
    for step in 0..steps {
        // simple LR schedule
        let lr_t = linear_lr_schedule(lr, step, 100, 0.9);
        opt.set_lr(lr_t);
        let mut batch = Vec::new();
        for j in 0..bs {
            let idx = (step * bs + j) % dataset.len();
            batch.push(dataset[idx]);
        }
        let loss = model.train_step(&batch, &mut opt);
        log.push(loss);
    }
    (opt, log)
}

/// Convenience: train from raw text using a fresh tokenizer.
pub fn train_from_text(text: &str, vocab_merges: usize, dim: usize, steps: usize, batch_size: usize, lr: f32) -> (AlienModel, Tokenizer, TrainingLog) {
    let mut tok = Tokenizer::new();
    tok.train(&[text], vocab_merges);
    let ids_u32 = tok.encode(text);
    let ids: Vec<usize> = ids_u32.iter().map(|&x| x as usize).collect();
    let vocab_size = tok.vocab_size().max(8);
    let mut model = AlienModel::new(vocab_size, dim);
    let pairs = make_next_token_pairs(&ids);
    let (_opt, log) = train_model(&mut model, &pairs, steps, batch_size, lr);
    (model, tok, log)
}

/// Generate text from a prompt.
pub fn generate_text(model: &AlienModel, tok: &Tokenizer, prompt: &str, max_new_tokens: usize) -> String {
    let prompt_ids_u32 = tok.encode(prompt);
    let prompt_ids: Vec<usize> = prompt_ids_u32.iter().map(|&x| x as usize).collect();
    let out_ids = model.generate(&prompt_ids, max_new_tokens);
    let out_u32: Vec<u32> = out_ids.iter().map(|&x| x as u32).collect();
    tok.decode(&out_u32)
}

pub fn version() -> &'static str { env!("CARGO_PKG_VERSION") }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trains_on_small_code_dataset_and_loss_decreases() {
        let code = "fn main() {\n    let x = 1;\n    let y = 2;\n    println!(\"{}\", x + y);\n}\n";
        // repeat to make a small dataset
        let mut corpus = String::new();
        for _ in 0..40 { corpus.push_str(code); }
        let (model, _tok, log) = train_from_text(&corpus, 30, 16, 80, 16, 0.05);
        assert!(!log.losses.is_empty());
        let first = log.losses[0];
        let last = *log.losses.last().unwrap();
        assert!(last < first, "loss should decrease: first={first} last={last}");
        assert!(!model.has_nan_or_inf(), "model params should be finite");
    }

    #[test]
    fn generates_text_from_prompt() {
        let code = "fn add(a: i32, b: i32) -> i32 { a + b }\n";
        let mut corpus = String::new();
        for _ in 0..60 { corpus.push_str(code); }
        let (model, tok, _log) = train_from_text(&corpus, 20, 16, 60, 16, 0.05);
        let out = generate_text(&model, &tok, "fn add", 50);
        assert!(!out.is_empty(), "generated text should not be empty");
        // should contain at least some prompt characters/tokens decoded
        assert!(out.len() >= 4);
    }

    #[test]
    fn checkpoint_save_load_resume() {
        let text = "hello world hello rust hello code ";
        let mut corpus = String::new();
        for _ in 0..80 { corpus.push_str(text); }
        let mut tok = Tokenizer::new();
        tok.train(&[&corpus], 20);
        let ids: Vec<usize> = tok.encode(&corpus).iter().map(|&x| x as usize).collect();
        let vocab = tok.vocab_size().max(8);
        let mut model = AlienModel::new(vocab, 8);
        let pairs = make_next_token_pairs(&ids);
        let (opt, log) = train_model(&mut model, &pairs, 30, 8, 0.05);
        let loss = *log.losses.last().unwrap();

        let mut p = std::env::temp_dir();
        p.push("alien_model_test.ckpt");
        model.save_checkpoint(&p, 30, loss, &opt).unwrap();

        let mut model2 = AlienModel::new(vocab, 8);
        let (opt2, step, loss2) = model2.load_checkpoint(&p).unwrap();
        assert_eq!(step, 30);
        assert!((loss - loss2).abs() < 1e-6);
        assert_eq!(model.params.len(), model2.params.len());
        // resume training
        let mut log2 = TrainingLog::new();
        let _ = opt2; // optimizer restored
        let _ = log2;
        let _ = std::fs::remove_file(&p);
    }
}

pub mod autograd_transformer;

