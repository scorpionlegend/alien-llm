// llm-inference crate - Pure Rust inference/sampling utilities
// Greedy, top-k, top-p (nucleus), temperature, window truncation, batch generation.

#[derive(Clone, Debug)]
pub enum SamplingStrategy {
    Greedy,
    TopK { k: usize },
    TopP { p: f32 },
}

#[derive(Clone, Debug)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub strategy: SamplingStrategy,
    pub window_size: usize,
    pub seed: u64,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 32,
            temperature: 1.0,
            strategy: SamplingStrategy::Greedy,
            window_size: 128,
            seed: 42,
        }
    }
}

/// Small deterministic PRNG (xorshift64*) for sampling.
#[derive(Clone, Debug)]
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        Self { state: if seed == 0 { 0x9E3779B97F4A7C15 } else { seed } }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    pub fn next_f32(&mut self) -> f32 {
        // [0,1)
        let v = (self.next_u64() >> 40) as u32; // 24 bits
        (v as f32) / ((1u32 << 24) as f32)
    }
}

pub fn truncate_window(tokens: &[usize], window_size: usize) -> Vec<usize> {
    if window_size == 0 || tokens.len() <= window_size {
        return tokens.to_vec();
    }
    tokens[tokens.len() - window_size..].to_vec()
}

fn softmax_logits(logits: &[f32], temperature: f32) -> Vec<f32> {
    let temp = if temperature <= 0.0 { 1.0 } else { temperature };
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&x| ((x - max) / temp).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        let n = exps.len().max(1) as f32;
        return vec![1.0 / n; exps.len()];
    }
    for e in &mut exps { *e /= sum; }
    exps
}

fn argmax(values: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v > best_v { best_v = v; best_i = i; }
    }
    best_i
}

fn sample_from_probs(probs: &[f32], rng: &mut XorShift64) -> usize {
    let mut r = rng.next_f32();
    if r >= 1.0 { r = 0.999999; }
    let mut cum = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        cum += p;
        if r < cum {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

fn apply_top_k(probs: &[f32], k: usize) -> Vec<f32> {
    let n = probs.len();
    let kk = k.max(1).min(n);
    let mut idxs: Vec<usize> = (0..n).collect();
    idxs.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = vec![0.0f32; n];
    let mut sum = 0.0f32;
    for &i in idxs.iter().take(kk) {
        out[i] = probs[i];
        sum += probs[i];
    }
    if sum > 0.0 {
        for v in &mut out { *v /= sum; }
    } else {
        let v = 1.0 / kk as f32;
        for &i in idxs.iter().take(kk) { out[i] = v; }
    }
    out
}

fn apply_top_p(probs: &[f32], p: f32) -> Vec<f32> {
    let n = probs.len();
    let mut idxs: Vec<usize> = (0..n).collect();
    idxs.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal));
    let cutoff = p.clamp(0.0, 1.0);
    let mut out = vec![0.0f32; n];
    let mut cum = 0.0f32;
    let mut sum = 0.0f32;
    for &i in &idxs {
        out[i] = probs[i];
        cum += probs[i];
        sum += probs[i];
        if cum >= cutoff {
            break;
        }
    }
    // ensure at least one token
    if sum == 0.0 {
        if let Some(&i) = idxs.first() { out[i] = 1.0; }
        return out;
    }
    for v in &mut out { *v /= sum; }
    out
}

/// Sample next token from logits.
pub fn sample_next(logits: &[f32], config: &GenerationConfig, rng: &mut XorShift64) -> usize {
    if logits.is_empty() { return 0; }
    match config.strategy {
        SamplingStrategy::Greedy => argmax(logits),
        SamplingStrategy::TopK { k } => {
            let probs = softmax_logits(logits, config.temperature);
            let filtered = apply_top_k(&probs, k);
            sample_from_probs(&filtered, rng)
        }
        SamplingStrategy::TopP { p } => {
            let probs = softmax_logits(logits, config.temperature);
            let filtered = apply_top_p(&probs, p);
            sample_from_probs(&filtered, rng)
        }
    }
}

/// Generate tokens using a model callback that returns logits for the current context.
pub fn generate<F>(prompt: &[usize], config: &GenerationConfig, mut next_logits: F) -> Vec<usize>
where
    F: FnMut(&[usize]) -> Vec<f32>,
{
    let mut out = prompt.to_vec();
    if out.is_empty() { out.push(0); }
    let mut rng = XorShift64::new(config.seed);
    for _ in 0..config.max_new_tokens {
        let ctx = truncate_window(&out, config.window_size);
        let logits = next_logits(&ctx);
        let next = sample_next(&logits, config, &mut rng);
        out.push(next);
    }
    out
}

/// Batch generation.
pub fn batch_generate<F>(prompts: &[Vec<usize>], config: &GenerationConfig, mut next_logits: F) -> Vec<Vec<usize>>
where
    F: FnMut(&[usize]) -> Vec<f32>,
{
    let mut results = Vec::new();
    for (i, prompt) in prompts.iter().enumerate() {
        let mut cfg = config.clone();
        // vary seed per batch item for diversity when sampling
        cfg.seed = config.seed.wrapping_add(i as u64);
        results.push(generate(prompt, &cfg, &mut next_logits));
    }
    results
}

pub fn version() -> &'static str { env!("CARGO_PKG_VERSION") }

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_logits(_ctx: &[usize], vocab: usize) -> Vec<f32> {
        // deterministic logits: prefer token 1
        let mut v = vec![0.0f32; vocab];
        if vocab > 1 { v[1] = 5.0; }
        if vocab > 2 { v[2] = 2.0; }
        v
    }

    #[test]
    fn greedy_decoding() {
        let cfg = GenerationConfig {
            max_new_tokens: 8,
            temperature: 1.0,
            strategy: SamplingStrategy::Greedy,
            window_size: 16,
            seed: 1,
        };
        let out = generate(&[0], &cfg, |_ctx| fake_logits(_ctx, 6));
        assert_eq!(out.len(), 1 + 8);
        assert!(out[1..].iter().all(|&t| t == 1));
    }

    #[test]
    fn top_k_sampling_diversity() {
        let cfg = GenerationConfig {
            max_new_tokens: 32,
            temperature: 1.0,
            strategy: SamplingStrategy::TopK { k: 3 },
            window_size: 16,
            seed: 123,
        };
        // logits with 3 close options
        let out = generate(&[0], &cfg, |_ctx| vec![0.0, 1.0, 0.9, 0.8, -5.0]);
        let mut seen = std::collections::BTreeSet::new();
        for &t in &out[1..] { seen.insert(t); }
        assert!(seen.len() >= 2, "top-k should produce some diversity, saw {:?}", seen);
    }

    #[test]
    fn top_p_sampling_diversity() {
        let cfg = GenerationConfig {
            max_new_tokens: 32,
            temperature: 0.9,
            strategy: SamplingStrategy::TopP { p: 0.9 },
            window_size: 16,
            seed: 999,
        };
        let out = generate(&[0], &cfg, |_ctx| vec![0.0, 1.0, 0.9, 0.7, -2.0]);
        let mut seen = std::collections::BTreeSet::new();
        for &t in &out[1..] { seen.insert(t); }
        assert!(seen.len() >= 2, "top-p should produce some diversity, saw {:?}", seen);
    }

    #[test]
    fn token_window_truncation() {
        let tokens = vec![1,2,3,4,5,6];
        let w = truncate_window(&tokens, 3);
        assert_eq!(w, vec![4,5,6]);
        let w2 = truncate_window(&tokens, 10);
        assert_eq!(w2, tokens);
    }

    #[test]
    fn batch_generation() {
        let cfg = GenerationConfig {
            max_new_tokens: 4,
            temperature: 1.0,
            strategy: SamplingStrategy::Greedy,
            window_size: 8,
            seed: 7,
        };
        let prompts = vec![vec![0], vec![2,3]];
        let outs = batch_generate(&prompts, &cfg, |_ctx| fake_logits(_ctx, 6));
        assert_eq!(outs.len(), 2);
        assert_eq!(outs[0].len(), 5);
        assert_eq!(outs[1].len(), 6);
    }
}
