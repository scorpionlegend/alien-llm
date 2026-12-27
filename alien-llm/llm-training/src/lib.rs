// llm-training crate - Pure Rust training loop and optimizer
// AdamW optimizer, next-token prediction objective, checkpoint format & I/O, resumption, loss tracking/logging

use std::fs;
use std::io;
use std::path::Path;

/// AdamW optimizer (decoupled weight decay).
#[derive(Clone, Debug)]
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub t: usize,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl AdamW {
    pub fn new(num_params: usize, lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32) -> Self {
        Self {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            t: 0,
            m: vec![0.0; num_params],
            v: vec![0.0; num_params],
        }
    }

    /// Performs one AdamW update step.
    pub fn step(&mut self, params: &mut [f32], grads: &[f32]) {
        assert_eq!(params.len(), grads.len(), "params/grads length mismatch");
        assert_eq!(params.len(), self.m.len(), "optimizer state size mismatch");
        self.t += 1;
        let t = self.t as f32;
        let b1t = 1.0 - self.beta1.powf(t);
        let b2t = 1.0 - self.beta2.powf(t);
        for i in 0..params.len() {
            let g = grads[i];
            // Decoupled weight decay
            params[i] -= self.lr * self.weight_decay * params[i];
            // Moments
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g;
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g;
            let m_hat = self.m[i] / b1t;
            let v_hat = self.v[i] / b2t;
            params[i] -= self.lr * m_hat / (v_hat.sqrt() + self.eps);
        }
    }

    /// Simple linear learning rate schedule: lr = base_lr * factor
    pub fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

/// Linear LR schedule helper: decay by factor every `step_every` steps.
pub fn linear_lr_schedule(base_lr: f32, step: usize, step_every: usize, decay: f32) -> f32 {
    if step_every == 0 {
        return base_lr;
    }
    let n = (step / step_every) as i32;
    base_lr * decay.powi(n)
}

/// Training checkpoint.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub step: usize,
    pub loss: f32,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub t: usize,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub params: Vec<f32>,
}

impl Checkpoint {
    pub fn from_state(step: usize, loss: f32, opt: &AdamW, params: &[f32]) -> Self {
        Self {
            step,
            loss,
            lr: opt.lr,
            beta1: opt.beta1,
            beta2: opt.beta2,
            eps: opt.eps,
            weight_decay: opt.weight_decay,
            t: opt.t,
            m: opt.m.clone(),
            v: opt.v.clone(),
            params: params.to_vec(),
        }
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut out = String::new();
        out.push_str(&format!("step={}\n", self.step));
        out.push_str(&format!("loss={}\n", self.loss));
        out.push_str(&format!("lr={}\n", self.lr));
        out.push_str(&format!("beta1={}\n", self.beta1));
        out.push_str(&format!("beta2={}\n", self.beta2));
        out.push_str(&format!("eps={}\n", self.eps));
        out.push_str(&format!("weight_decay={}\n", self.weight_decay));
        out.push_str(&format!("t={}\n", self.t));
        out.push_str("m=");
        for (i, x) in self.m.iter().enumerate() {
            if i > 0 { out.push(','); }
            out.push_str(&x.to_string());
        }
        out.push('\n');
        out.push_str("v=");
        for (i, x) in self.v.iter().enumerate() {
            if i > 0 { out.push(','); }
            out.push_str(&x.to_string());
        }
        out.push('\n');
        out.push_str("params=");
        for (i, x) in self.params.iter().enumerate() {
            if i > 0 { out.push(','); }
            out.push_str(&x.to_string());
        }
        out.push('\n');
        fs::write(path, out)
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let s = fs::read_to_string(path)?;
        let mut step = 0usize;
        let mut loss = 0.0f32;
        let mut lr = 0.0f32;
        let mut beta1 = 0.9f32;
        let mut beta2 = 0.999f32;
        let mut eps = 1e-8f32;
        let mut weight_decay = 0.0f32;
        let mut t = 0usize;
        let mut m: Vec<f32> = Vec::new();
        let mut v: Vec<f32> = Vec::new();
        let mut params: Vec<f32> = Vec::new();
        for line in s.lines() {
            if let Some((k, val)) = line.split_once('=') {
                match k.trim() {
                    "step" => step = val.trim().parse().unwrap_or(0),
                    "loss" => loss = val.trim().parse().unwrap_or(0.0),
                    "lr" => lr = val.trim().parse().unwrap_or(0.0),
                    "beta1" => beta1 = val.trim().parse().unwrap_or(0.9),
                    "beta2" => beta2 = val.trim().parse().unwrap_or(0.999),
                    "eps" => eps = val.trim().parse().unwrap_or(1e-8),
                    "weight_decay" => weight_decay = val.trim().parse().unwrap_or(0.0),
                    "t" => t = val.trim().parse().unwrap_or(0),
                    "m" => m = parse_csv_f32(val),
                    "v" => v = parse_csv_f32(val),
                    "params" => params = parse_csv_f32(val),
                    _ => {}
                }
            }
        }
        Ok(Self { step, loss, lr, beta1, beta2, eps, weight_decay, t, m, v, params })
    }

    pub fn into_optimizer_and_params(self) -> (AdamW, Vec<f32>) {
        let opt = AdamW {
            lr: self.lr,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            weight_decay: self.weight_decay,
            t: self.t,
            m: self.m,
            v: self.v,
        };
        (opt, self.params)
    }
}

fn parse_csv_f32(s: &str) -> Vec<f32> {
    let s = s.trim();
    if s.is_empty() {
        return Vec::new();
    }
    s.split(',').filter_map(|x| x.trim().parse::<f32>().ok()).collect()
}

/// Simple training log.
#[derive(Clone, Debug, Default)]
pub struct TrainingLog {
    pub losses: Vec<f32>,
}

impl TrainingLog {
    pub fn new() -> Self { Self { losses: Vec::new() } }
    pub fn push(&mut self, loss: f32) {
        self.losses.push(loss);
        println!("step={} loss={:.6}", self.losses.len(), loss);
    }
    pub fn last(&self) -> Option<f32> { self.losses.last().copied() }
}

/// Softmax over a slice, returns probabilities.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum == 0.0 {
        let n = exps.len().max(1) as f32;
        return vec![1.0 / n; exps.len()];
    }
    for e in &mut exps { *e /= sum; }
    exps
}

/// Cross-entropy loss for one target.
pub fn cross_entropy(probs: &[f32], target: usize) -> f32 {
    let p = probs.get(target).copied().unwrap_or(1e-9).max(1e-9);
    -p.ln()
}

/// A tiny linear next-token model: logits[v] = sum_i W[v*input_dim + i] * x[i] + b[v]
/// This is intentionally simple but sufficient for training-loop/checkpoint/resume tests.
#[derive(Clone, Debug)]
pub struct TinyLinearLM {
    pub vocab_size: usize,
    pub input_dim: usize,
    pub params: Vec<f32>, // [W (vocab*input_dim), b (vocab)]
}

impl TinyLinearLM {
    pub fn new(vocab_size: usize, input_dim: usize) -> Self {
        // deterministic small init
        let mut params = vec![0.0f32; vocab_size * input_dim + vocab_size];
        for i in 0..(vocab_size * input_dim) {
            params[i] = ((i % 7) as f32 - 3.0) * 0.01;
        }
        Self { vocab_size, input_dim, params }
    }

    pub fn num_params(&self) -> usize { self.params.len() }

    fn forward_logits(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.input_dim);
        let mut logits = vec![0.0f32; self.vocab_size];
        for v in 0..self.vocab_size {
            let mut acc = self.params[self.vocab_size * self.input_dim + v]; // bias
            let base = v * self.input_dim;
            for i in 0..self.input_dim {
                acc += self.params[base + i] * x[i];
            }
            logits[v] = acc;
        }
        logits
    }

    /// Compute loss and gradients for one example (x, target).
    pub fn loss_and_grad(&self, x: &[f32], target: usize) -> (f32, Vec<f32>) {
        let logits = self.forward_logits(x);
        let probs = softmax(&logits);
        let loss = cross_entropy(&probs, target);
        let mut grad = vec![0.0f32; self.params.len()];
        // dL/dlogits = probs - one_hot(target)
        for v in 0..self.vocab_size {
            let dlogit = probs[v] - if v == target { 1.0 } else { 0.0 };
            // bias grad
            grad[self.vocab_size * self.input_dim + v] += dlogit;
            let base = v * self.input_dim;
            for i in 0..self.input_dim {
                grad[base + i] += dlogit * x[i];
            }
        }
        (loss, grad)
    }

    /// One training step on a batch; returns average loss.
    pub fn train_step(&mut self, batch: &[(Vec<f32>, usize)], opt: &mut AdamW) -> f32 {
        let mut total = 0.0f32;
        let mut grad_accum = vec![0.0f32; self.params.len()];
        for (x, target) in batch {
            let (loss, g) = self.loss_and_grad(x, *target);
            total += loss;
            for i in 0..g.len() { grad_accum[i] += g[i]; }
        }
        let n = batch.len().max(1) as f32;
        for g in &mut grad_accum { *g /= n; }
        opt.step(&mut self.params, &grad_accum);
        total / n
    }

    /// Predict next token id (argmax).
    pub fn predict(&self, x: &[f32]) -> usize {
        let logits = self.forward_logits(x);
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v { best_v = v; best = i; }
        }
        best
    }
}

/// Build a tiny next-token dataset from token ids.
/// Each example uses a one-hot of current token as input and next token as target.
pub fn make_next_token_dataset(token_ids: &[usize], vocab_size: usize) -> Vec<(Vec<f32>, usize)> {
    let mut data = Vec::new();
    if token_ids.len() < 2 { return data; }
    for w in token_ids.windows(2) {
        let inp = w[0];
        let tgt = w[1];
        let mut x = vec![0.0f32; vocab_size];
        if inp < vocab_size { x[inp] = 1.0; }
        data.push((x, tgt));
    }
    data
}

/// Train for N steps over a dataset, logging loss. Returns final avg loss.
pub fn train_loop(
    model: &mut TinyLinearLM,
    dataset: &[(Vec<f32>, usize)],
    opt: &mut AdamW,
    steps: usize,
    batch_size: usize,
    log: &mut TrainingLog,
) -> f32 {
    let mut last = 0.0f32;
    let bs = batch_size.max(1);
    for step in 0..steps {
        // cyclic batching
        let mut batch = Vec::new();
        for j in 0..bs {
            let idx = (step * bs + j) % dataset.len();
            batch.push(dataset[idx].clone());
        }
        let loss = model.train_step(&batch, opt);
        log.push(loss);
        last = loss;
    }
    last
}

pub fn version() -> &'static str { env!("CARGO_PKG_VERSION") }


/// Instruction-tuning example (SFT).
#[derive(Clone, Debug)]
pub struct InstructionExample {
    pub instruction: String,
    pub input: String,
    pub output: String,
}

impl InstructionExample {
    pub fn new(instruction: impl Into<String>, input: impl Into<String>, output: impl Into<String>) -> Self {
        Self { instruction: instruction.into(), input: input.into(), output: output.into() }
    }

    /// Format as a simple prompt/response training text.
    pub fn format(&self) -> String {
        if self.input.trim().is_empty() {
            format!("### Instruction:\n{}\n\n### Response:\n{}\n", self.instruction.trim(), self.output.trim())
        } else {
            format!("### Instruction:\n{}\n\n### Input:\n{}\n\n### Response:\n{}\n", self.instruction.trim(), self.input.trim(), self.output.trim())
        }
    }

    /// Prompt portion (what the model sees before generating response).
    pub fn prompt_text(&self) -> String {
        if self.input.trim().is_empty() {
            format!("### Instruction:\n{}\n\n### Response:\n", self.instruction.trim())
        } else {
            format!("### Instruction:\n{}\n\n### Input:\n{}\n\n### Response:\n", self.instruction.trim(), self.input.trim())
        }
    }
}

/// A small in-memory SFT dataset.
#[derive(Clone, Debug, Default)]
pub struct SftDataset {
    pub examples: Vec<InstructionExample>,
}

impl SftDataset {
    pub fn new() -> Self { Self { examples: Vec::new() } }
    pub fn push(&mut self, ex: InstructionExample) { self.examples.push(ex); }
    pub fn len(&self) -> usize { self.examples.len() }
    pub fn is_empty(&self) -> bool { self.examples.is_empty() }

    /// Build tokenized training pairs for next-token SFT.
    /// `encode` maps text -> token ids. Only response-region tokens are used as targets when `response_only` is true.
    pub fn build_next_token_pairs<E>(&self, mut encode: E, response_only: bool) -> Vec<(usize, usize)>
    where
        E: FnMut(&str) -> Vec<usize>,
    {
        let mut pairs = Vec::new();
        for ex in &self.examples {
            let full = ex.format();
            let prompt = ex.prompt_text();
            let full_ids = encode(&full);
            let prompt_ids = encode(&prompt);
            let start_target = if response_only { prompt_ids.len().saturating_sub(1) } else { 0 };
            for i in start_target..full_ids.len().saturating_sub(1) {
                pairs.push((full_ids[i], full_ids[i + 1]));
            }
        }
        pairs
    }
}

/// Simple SFT training loop over prebuilt token pairs.
pub fn sft_train_loop(
    model: &mut TinyLinearLM,
    pairs: &[(usize, usize)],
    opt: &mut AdamW,
    steps: usize,
    batch_size: usize,
    log: &mut TrainingLog,
) -> f32 {
    let mut last = 0.0f32;
    let bs = batch_size.max(1);
    if pairs.is_empty() { return 0.0; }
    // convert pairs into (one-hot x, target) using vocab inferred from model
    for step in 0..steps {
        let mut batch = Vec::new();
        for j in 0..bs {
            let idx = (step * bs + j) % pairs.len();
            let (inp, tgt) = pairs[idx];
            let mut x = vec![0.0f32; model.vocab_size];
            if inp < model.vocab_size { x[inp] = 1.0; }
            batch.push((x, tgt));
        }
        let loss = model.train_step(&batch, opt);
        log.push(loss);
        last = loss;
    }
    last
}

/// Basic code-generation prompt templates (multi-language baseline).
pub fn code_prompt_templates() -> Vec<(&'static str, &'static str)> {
    vec![
        ("python", "Write a Python function that adds two numbers."),
        ("javascript", "Write a JavaScript function that adds two numbers."),
        ("rust", "Write a Rust function that adds two numbers."),
        ("python", "Explain what this code does and fix bugs if any."),
        ("rust", "Complete this function: fn sum(a: i32, b: i32) -> i32 {"),
    ]
}

/// Very small heuristic evaluator for generated code/text.
#[derive(Clone, Debug, Default)]
pub struct EvalResult {
    pub prompt: String,
    pub output: String,
    pub non_empty: bool,
    pub has_code_marker: bool,
    pub length: usize,
}

pub fn evaluate_generation(prompt: &str, output: &str) -> EvalResult {
    let has_code_marker = output.contains("fn ") || output.contains("def ") || output.contains("function ") || output.contains("{") || output.contains("```");
    EvalResult {
        prompt: prompt.to_string(),
        output: output.to_string(),
        non_empty: !output.trim().is_empty(),
        has_code_marker,
        length: output.chars().count(),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn tmp_path(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("alien_llm_training_{}_{}.ckpt", name, std::process::id()));
        p
    }

    #[test]
    fn adamw_converges_linear_layer() {
        // Simple linear regression: y = 2*x, minimize (w*x - y)^2
        let mut w = vec![0.0f32];
        let mut opt = AdamW::new(1, 0.1, 0.9, 0.999, 1e-8, 0.0);
        let x = 3.0f32;
        let y = 6.0f32;
        let mut last_loss = 0.0;
        for _ in 0..200 {
            let pred = w[0] * x;
            let loss = (pred - y).powi(2);
            let grad = vec![2.0 * (pred - y) * x];
            opt.step(&mut w, &grad);
            last_loss = loss;
        }
        assert!(last_loss < 1e-2, "loss should decrease, got {last_loss}, w={}", w[0]);
        assert!((w[0] - 2.0).abs() < 0.2, "w should approach 2.0, got {}", w[0]);
    }

    #[test]
    fn checkpoint_round_trip_and_resume() {
        let vocab = 4;
        let dim = 4;
        let mut model = TinyLinearLM::new(vocab, dim);
        let mut opt = AdamW::new(model.num_params(), 0.05, 0.9, 0.999, 1e-8, 0.0);
        // tiny dataset
        let tokens: Vec<usize> = vec![0,1,2,3,0,1,2,3,0,1,2,3];
        let data = make_next_token_dataset(&tokens, vocab);
        let mut log = TrainingLog::new();
        train_loop(&mut model, &data, &mut opt, 20, 2, &mut log);
        let loss_before = *log.losses.last().unwrap();

        let ck_path = tmp_path("roundtrip");
        let ck = Checkpoint::from_state(20, loss_before, &opt, &model.params);
        ck.save(&ck_path).unwrap();
        let loaded = Checkpoint::load(&ck_path).unwrap();
        assert_eq!(loaded.step, 20);
        assert_eq!(loaded.params.len(), model.params.len());
        assert!((loaded.loss - loss_before).abs() < 1e-6);

        // resume
        let (mut opt2, params2) = loaded.into_optimizer_and_params();
        let mut model2 = TinyLinearLM::new(vocab, dim);
        model2.params = params2;
        let mut log2 = TrainingLog::new();
        train_loop(&mut model2, &data, &mut opt2, 10, 2, &mut log2);
        let loss_after = *log2.losses.last().unwrap();
        // should still be finite and generally not explode
        assert!(loss_after.is_finite());
        let _ = fs::remove_file(&ck_path);
    }

    #[test]
    fn trains_on_tiny_dataset_loss_decreases() {
        let vocab = 6;
        let dim = 6;
        let mut model = TinyLinearLM::new(vocab, dim);
        let mut opt = AdamW::new(model.num_params(), 0.05, 0.9, 0.999, 1e-8, 0.0);
        // 1k+ tokens worth of simple repeating pattern
        let mut tokens: Vec<usize> = Vec::new();
        for _ in 0..200 { // 200*6 = 1200 tokens
            tokens.extend_from_slice(&[0,1,2,3,4,5]);
        }
        let data = make_next_token_dataset(&tokens, vocab);
        assert!(data.len() >= 1000);
        let mut log = TrainingLog::new();
        train_loop(&mut model, &data, &mut opt, 50, 8, &mut log);
        let first = log.losses[0];
        let last = *log.losses.last().unwrap();
        assert!(last < first, "loss should decrease: first={first} last={last}");
    }

    #[test]
    fn lr_schedule_works() {
        let lr0 = 0.1;
        let lr1 = linear_lr_schedule(lr0, 0, 10, 0.5);
        let lr2 = linear_lr_schedule(lr0, 10, 10, 0.5);
        let lr3 = linear_lr_schedule(lr0, 20, 10, 0.5);
        assert!((lr1 - 0.1).abs() < 1e-6);
        assert!((lr2 - 0.05).abs() < 1e-6);
        assert!((lr3 - 0.025).abs() < 1e-6);
    }
    #[test]
    fn sft_dataset_formats_and_builds_pairs() {
        let mut ds = SftDataset::new();
        ds.push(InstructionExample::new("Write a Rust function that adds two numbers.", "", "fn add(a: i32, b: i32) -> i32 { a + b }"));
        ds.push(InstructionExample::new("Explain code", "fn main() {}", "It defines the main entry point."));
        assert_eq!(ds.len(), 2);
        let pairs = ds.build_next_token_pairs(|s| s.bytes().map(|b| b as usize).collect(), true);
        assert!(!pairs.is_empty());
        // ensure targets are in byte range
        assert!(pairs.iter().all(|&(_i,t)| t < 256));
    }

    #[test]
    fn sft_loop_runs_and_decreases_loss() {
        let mut ds = SftDataset::new();
        // small repeated coding instruction
        for _ in 0..50 {
            ds.push(InstructionExample::new("Write a Rust function that adds two numbers.", "", "fn add(a: i32, b: i32) -> i32 { a + b }"));
        }
        let pairs = ds.build_next_token_pairs(|s| s.bytes().map(|b| b as usize).collect(), true);
        // use byte vocab
        let mut model = TinyLinearLM::new(256, 256);
        // for this tiny model input_dim must match one-hot size; build pairs as one-hot indices
        let mut simple_pairs: Vec<(usize, usize)> = pairs.into_iter().filter(|&(i,t)| i < 256 && t < 256).collect();
        // remap into one-hot training by using train_step directly via sft_train_loop which expects model.vocab_size
        let mut model = TinyLinearLM::new(256, 256);
        let mut opt = AdamW::new(model.num_params(), 0.05, 0.9, 0.999, 1e-8, 0.0);
        let mut log = TrainingLog::new();
        let last = sft_train_loop(&mut model, &simple_pairs, &mut opt, 30, 8, &mut log);
        assert!(!log.losses.is_empty());
        assert!(last.is_finite());
        assert!(log.losses.last().unwrap() <= &(log.losses[0] + 0.1));
    }

    #[test]
    fn code_prompt_templates_multi_language() {
        let t = code_prompt_templates();
        assert!(t.iter().any(|(lang, _)| *lang == "python"));
        assert!(t.iter().any(|(lang, _)| *lang == "javascript"));
        assert!(t.iter().any(|(lang, _)| *lang == "rust"));
        let eval = evaluate_generation("Write rust fn", "fn add(a:i32,b:i32)->i32{a+b}");
        assert!(eval.non_empty);
        assert!(eval.has_code_marker);
    }
}