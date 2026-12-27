use std::time::Instant;
use llm_compute::{matmul, ComputeConfig};
use llm_inference::{generate, GenerationConfig, SamplingStrategy};
use llm_model::AlienModel;
use llm_tensor::Tensor;
use llm_tokenizer::Tokenizer;

fn bench_matmul() {
    let m = 128usize; let kdim = 128usize; let n = 128usize;
    let a = Tensor::new(vec![m,kdim], vec![0.1f32; m*kdim]);
    let b = Tensor::new(vec![kdim,n], vec![0.2f32; kdim*n]);
    let cfg = ComputeConfig::default();
    // warmup
    for _ in 0..5 { let _ = matmul(&a,&b,cfg); }
    let iters = 100;
    let t0 = Instant::now();
    for _ in 0..iters { let _ = matmul(&a,&b,cfg); }
    let dt = t0.elapsed().as_secs_f64();
    let ops = (2.0 * m as f64 * kdim as f64 * n as f64) * iters as f64;
    let gflops = ops / dt / 1e9;
    println!("matmul {}x{}x{}: {:.3} ms/iter, {:.3} GFLOP/s ({} iters)", m,kdim,n, (dt*1000.0)/iters as f64, gflops, iters);
}

fn bench_inference() {
    let mut tok = Tokenizer::new();
    let text = "fn add(a: i32, b: i32) -> i32 { a + b }\n";
    let mut corpus = String::new();
    for _ in 0..30 { corpus.push_str(text); }
    tok.train(&[&corpus], 20);
    let ids: Vec<usize> = tok.encode(&corpus).iter().map(|&x| x as usize).collect();
    let vocab = tok.vocab_size().max(8);
    let model = AlienModel::new(vocab, 16);
    let prompt = vec![*ids.first().unwrap_or(&0)];
    let cfg = GenerationConfig { max_new_tokens: 64, temperature: 0.8, strategy: SamplingStrategy::TopK{ k: 5 }, window_size: 64, seed: 42 };
    let t0 = Instant::now();
    let out = generate(&prompt, &cfg, |ctx| model.forward_logits(*ctx.last().unwrap_or(&0)));
    let dt = t0.elapsed().as_secs_f64();
    let new_tokens = out.len().saturating_sub(prompt.len());
    println!("inference top-k: {} tokens in {:.3} ms ({:.2} tokens/sec)", new_tokens, dt*1000.0, new_tokens as f64 / dt.max(1e-9));
}

fn main() {
    println!("Alien LLM benchmarks (pure Rust)");
    println!("os={}", std::env::consts::OS);
    println!("arch={}", std::env::consts::ARCH);
    bench_matmul();
    bench_inference();
}
