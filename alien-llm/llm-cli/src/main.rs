use std::env;
use std::path::Path;
use llm_dataset::{Dataset, SplitConfig};
use llm_tokenizer::Tokenizer;
use llm_model::{AlienModel, make_next_token_pairs, train_model};
use llm_model::autograd_transformer::{TrainableTransformer, train_transformer_lm};
use llm_training::AdamW;
use llm_inference::{generate as infer_generate, GenerationConfig, SamplingStrategy};
use llm_eval;

fn usage() {
    eprintln!("Alien LLM v{}", env!("CARGO_PKG_VERSION"));
    eprintln!("Usage:");
    eprintln!("  alien-llm tokenize <text>");
    eprintln!("  alien-llm train <text-file> [steps] [merges] [--save ckpt] [--d-model N] [--lr F] [--split-seed N] [--train F] [--val F] [--test F]");
    eprintln!("  alien-llm infer <text-file> <prompt> [max_new_tokens] [--load ckpt] [--d-model N] [--temp F] [--top-k N]");
    eprintln!("  alien-llm eval <text-file> [merges] [--load ckpt] [--d-model N] [--split-seed N] [--train F] [--val F] [--test F]");
    eprintln!("  alien-llm train-transformer <text-file> [steps] [merges] [--save ckpt] [--d-model N] [--seq-len N] [--split-seed N] [--train F] [--val F] [--test F]");
    eprintln!("  alien-llm infer-transformer <text-file> <prompt> [max_new_tokens] [--load ckpt] [--d-model N]");
    eprintln!("  alien-llm eval-transformer <text-file> [merges] [--load ckpt] [--d-model N] [--seq-len N] [--split-seed N] [--train F] [--val F] [--test F]");
    eprintln!("  alien-llm benchmark-code <text-file> [merges] [dim] [steps] [max_new]");
    eprintln!("  alien-llm chat <text-file> [--load ckpt] [--d-model N] [--temp F] [--top-k N] [--max-new N]");
    eprintln!("  alien-llm chat-transformer <text-file> [--load ckpt] [--d-model N] [--temp F] [--top-k N] [--max-new N]");
    eprintln!("  alien-llm split <path> [--train F] [--val F] [--test F] [--seed N]");
    eprintln!("  alien-llm version");
}

fn get_flag(args: &[String], name: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name && i + 1 < args.len() {
            return Some(args[i + 1].clone());
        }
        i += 1;
    }
    None
}

fn get_flag_usize(args: &[String], name: &str, default: usize) -> usize {
    get_flag(args, name).and_then(|s| s.parse().ok()).unwrap_or(default)
}
fn get_flag_f32(args: &[String], name: &str, default: f32) -> f32 {
    get_flag(args, name).and_then(|s| s.parse().ok()).unwrap_or(default)
}
fn get_flag_u64(args: &[String], name: &str, default: u64) -> u64 {
    get_flag(args, name).and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn positional(args: &[String]) -> Vec<String> {
    // skip program and command, skip flag pairs
    let flags = ["--save","--load","--d-model","--lr","--top-k","--temp","--steps","--merges","--max-new","--seq-len","--train","--val","--test","--seed","--split-seed"];
    let mut out = Vec::new();
    let mut i = 2; // after cmd
    while i < args.len() {
        if flags.contains(&args[i].as_str()) {
            i += 2;
            continue;
        }
        out.push(args[i].clone());
        i += 1;
    }
    out
}

fn load_text(path: &str) -> String {
    let p = Path::new(path);
    let ds = if p.is_dir() {
        Dataset::load_from_dir(p, &["txt", "md", "rs", "py", "js", "ts", "toml", "json"]).expect("failed to load dataset directory")
    } else {
        Dataset::load_text_file(p).expect("failed to load dataset")
    };
    ds.samples.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join("\n")
}

fn tok_sidecar(ckpt: &str) -> String { format!("{}.tok", ckpt) }
fn meta_sidecar(ckpt: &str) -> String { format!("{}.meta", ckpt) }

fn save_meta(ckpt: &str, vocab: usize, d_model: usize) {
    let _ = std::fs::write(meta_sidecar(ckpt), format!("vocab={}\nd_model={}\n", vocab, d_model));
}
fn load_meta(ckpt: &str) -> Option<(usize, usize)> {
    let s = std::fs::read_to_string(meta_sidecar(ckpt)).ok()?;
    let mut vocab = None; let mut d = None;
    for line in s.lines() {
        if let Some(v) = line.strip_prefix("vocab=") { vocab = v.parse().ok(); }
        if let Some(v) = line.strip_prefix("d_model=") { d = v.parse().ok(); }
    }
    Some((vocab?, d?))
}

fn infer_alien_vocab_from_ckpt(ckpt: &str, d_model: usize) -> Option<usize> {
    // AlienModel param layout: embed(vocab*d) + proj(d*vocab) = 2*vocab*d
    let s = std::fs::read_to_string(ckpt).ok()?;
    // count params lines/values roughly by counting floats; but easier: parse "params" line count.
    // Checkpoint format is handled by llm_training; we can look for a line starting with "n_params\t" or count.
    for line in s.lines() {
        if let Some(v) = line.strip_prefix("n_params\t").or_else(|| line.strip_prefix("n_params=")) {
            let n: usize = v.trim().parse().ok()?;
            if d_model > 0 && n % (2*d_model) == 0 { return Some(n / (2*d_model)); }
        }
    }
    None
}

/// Evaluate a TrainableTransformer on a Dataset split (no parameter updates).
fn eval_split_transformer(model: &TrainableTransformer, tok: &Tokenizer, ds: &Dataset, seq_len: usize) {
    let text = ds.samples.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join("\n");
    let ids: Vec<usize> = tok.encode(&text).iter().map(|&x| x as usize).collect();
    let _vocab = model.vocab_size;
    let ctx = seq_len.max(2);

    if ids.len() <= ctx + 1 {
        println!("samples=0 tokens_evaluated=0 avg_loss=0.000000 perplexity=0.000000 accuracy=0.0000");
        return;
    }

    let mut total_loss = 0.0f32;
    let mut total_tokens: usize = 0;
    let mut correct: usize = 0;
    let mut samples: usize = 0;
    let max_start = ids.len() - (ctx + 1);
    let max_samples = 100usize.min(max_start + 1);

    for sidx in 0..max_samples {
        let start = (sidx * 13) % (max_start + 1);
        let window = &ids[start..start + ctx + 1];
        let inp = &window[..ctx];
        let tgt = &window[1..ctx + 1];
        let (logits, _) = model.forward(inp);
        let vs = model.vocab_size;
        for t in 0..inp.len() {
            let row = &logits[t * vs..(t + 1) * vs];
            let mut maxv = f32::NEG_INFINITY;
            for &v in row {
                if v > maxv {
                    maxv = v;
                }
            }
            let mut sumexp = 0.0f32;
            for &v in row {
                sumexp += (v - maxv).exp();
            }
            let target = tgt[t].min(vs - 1);
            let logp = (row[target] - maxv) - sumexp.ln();
            total_loss += -logp;
            total_tokens += 1;
            let mut best = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > bv {
                    bv = v;
                    best = i;
                }
            }
            if best == target {
                correct += 1;
            }
        }
        samples += 1;
    }

    let avg_loss = if total_tokens > 0 {
        total_loss / total_tokens as f32
    } else {
        0.0
    };
    let ppl = avg_loss.exp();
    println!("samples={}", samples);
    println!("tokens_evaluated={}", total_tokens);
    println!("avg_loss={:.6}", avg_loss);
    println!("perplexity={:.6}", ppl);
    println!("accuracy={:.4}", if total_tokens > 0 {
        correct as f32 / total_tokens as f32
    } else {
        0.0
    });
}

/// Evaluate an AlienModel on a Dataset split (no parameter updates).
fn eval_split_alien(model: &AlienModel, tok: &Tokenizer, ds: &Dataset, d_model: usize) {
    let _ = d_model; // model already constructed with correct dim
    let text = ds.samples.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join("\n");
    let ids: Vec<usize> = tok.encode(&text).iter().map(|&x| x as usize).collect();
    let _vocab = tok.vocab_size().max(8);
    let pairs = make_next_token_pairs(&ids);

    let mut total_loss = 0.0f32;
    let mut total_samples: usize = 0;
    let mut correct: usize = 0;
    for &(inp, tgt) in pairs.iter().take(500) {
        let logits = model.forward_logits(inp);
        let vs = logits.len();
        let mut maxv = f32::NEG_INFINITY;
        for &v in &logits {
            if v > maxv {
                maxv = v;
            }
        }
        let mut sumexp = 0.0f32;
        for &v in &logits {
            sumexp += (v - maxv).exp();
        }
        let target = tgt.min(vs - 1);
        let logp = (logits[target] - maxv) - sumexp.ln();
        total_loss += -logp;
        total_samples += 1;
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > bv {
                bv = v;
                best = i;
            }
        }
        if best == target {
            correct += 1;
        }
    }
    let avg_loss = if total_samples > 0 {
        total_loss / total_samples as f32
    } else {
        0.0
    };
    let ppl = avg_loss.exp();
    println!("samples={}", total_samples);
    println!("avg_loss={:.6}", avg_loss);
    println!("perplexity={:.6}", ppl);
    println!("accuracy={:.4}", if total_samples > 0 {
        correct as f32 / total_samples as f32
    } else {
        0.0
    });
}

/// Train a tokenizer on a Dataset split (train split only, to avoid data leakage).
fn tokenizer_for_split(ds: &Dataset, merges: usize) -> Tokenizer {
    let text = ds.samples.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join("\n");
    let mut tok = Tokenizer::new();
    tok.train(&[&text], merges);
    tok
}

/// Encode a Dataset split into token ids.
fn ids_for_split(ds: &Dataset, tok: &Tokenizer) -> Vec<usize> {
    let text = ds.samples.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join("\n");
    tok.encode(&text).iter().map(|&x| x as usize).collect()
}

fn load_or_train_tokenizer(ckpt: Option<&str>, text: &str, merges: usize) -> Tokenizer {
    if let Some(p) = ckpt {
        let tp = tok_sidecar(p);
        if Path::new(&tp).exists() {
            if let Ok(tok) = Tokenizer::load(Path::new(&tp)) {
                eprintln!("loaded_tokenizer={}", tp);
                return tok;
            }
        }
    }
    let mut tok = Tokenizer::new();
    tok.train(&[text], merges);
    tok
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("help");
    match cmd {
        "version" | "--version" | "-v" => {
            println!("alien-llm {}", env!("CARGO_PKG_VERSION"));
        }
        "tokenize" => {
            let text = args.get(2).map(|s| s.as_str()).unwrap_or("hello world");
            let mut tok = Tokenizer::new();
            tok.train(&[text], 20);
            let ids = tok.encode(text);
            let decoded = tok.decode(&ids);
            println!("text: {}", text);
            println!("ids: {:?}", ids);
            println!("decoded: {}", decoded);
        }
        "train" => {
            let pos = positional(&args);
            let path = pos.get(0).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let steps: usize = get_flag_usize(&args, "--steps", pos.get(1).and_then(|s| s.parse().ok()).unwrap_or(100));
            let merges: usize = get_flag_usize(&args, "--merges", pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(20));
            let save_path = get_flag(&args, "--save");
            let seed = get_flag_u64(&args, "--split-seed", 42);
            let train_ratio = get_flag_f32(&args, "--train", 0.8);
            let val_ratio = get_flag_f32(&args, "--val", 0.1);
            let test_ratio = get_flag_f32(&args, "--test", 0.1);
            let d_model = get_flag_usize(&args, "--d-model", 16);
            let lr = get_flag_f32(&args, "--lr", 0.05);

            let p = Path::new(&path);
            let ds = if p.is_dir() {
                Dataset::load_from_dir(p, &["txt", "md", "rs", "py", "js", "ts", "toml", "json"]).expect("failed to load dataset directory")
            } else {
                Dataset::load_text_file(p).expect("failed to load dataset")
            };
            let cfg = SplitConfig { train_ratio, val_ratio, test_ratio, seed };
            let split = match ds.split(&cfg) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("split error: {}", e);
                    std::process::exit(2);
                }
            };
            println!("split: train={} validation={} test={} seed={}", split.train.len(), split.validation.len(), split.test.len(), split.seed);

            // Train tokenizer on train split only
            let tok = tokenizer_for_split(&split.train, merges);
            let vocab = tok.vocab_size().max(8);
            let train_ids = ids_for_split(&split.train, &tok);
            let pairs = make_next_token_pairs(&train_ids);

            let mut model = AlienModel::new(vocab, d_model);
            let (opt, log) = train_model(&mut model, &pairs, steps, 16, lr);
            let loss_last = log.losses.last().copied().unwrap_or(0.0);
            println!("trained: steps={} vocab={} train_pairs={}", steps, vocab, pairs.len());
            println!("loss_first={:.6}", log.losses.first().copied().unwrap_or(0.0));
            println!("loss_last={:.6}", loss_last);

            println!("\n--- Validation ---");
            eval_split_alien(&model, &tok, &split.validation, d_model);

            println!("\n--- Test ---");
            eval_split_alien(&model, &tok, &split.test, d_model);

            if let Some(p) = save_path {
                model.save_checkpoint(Path::new(&p), steps, loss_last, &opt).expect("failed to save checkpoint");
                let tp = tok_sidecar(&p);
                tok.save(Path::new(&tp)).expect("failed to save tokenizer");
                save_meta(&p, vocab, d_model);
                println!("saved_checkpoint={}", p);
                println!("saved_tokenizer={}", tp);
                println!("saved_meta={}", meta_sidecar(&p));
            }
        }
        "infer" => {
            let pos = positional(&args);
            let path = pos.get(0).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let prompt = pos.get(1).cloned().unwrap_or_else(|| "fn".into());
            let max_new: usize = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(32);
            let load_path = get_flag(&args, "--load");
            let mut d_model = get_flag_usize(&args, "--d-model", 16);
            let mut vocab_override: Option<usize> = None;
            if let Some(ref p) = load_path {
                if let Some((v,d)) = load_meta(p) { vocab_override = Some(v); d_model = d; }
                else if let Some(v) = infer_alien_vocab_from_ckpt(p, d_model) { vocab_override = Some(v); eprintln!("inferred_vocab_from_checkpoint={}", v); }
            }
            let text = load_text(&path);
            let tok = load_or_train_tokenizer(load_path.as_deref(), &text, 20);
            let ids: Vec<usize> = tok.encode(&text).iter().map(|&x| x as usize).collect();
            let _pairs = make_next_token_pairs(&ids);
            let vocab = vocab_override.unwrap_or_else(|| tok.vocab_size().max(8));
            let mut model = AlienModel::new(vocab, d_model);
            if let Some(p) = load_path {
                let (_opt, step, loss) = model.load_checkpoint(Path::new(&p)).expect("failed to load checkpoint");
                println!("loaded_checkpoint={} step={} loss={:.6}", p, step, loss);
            } else {
                let _ = train_model(&mut model, &_pairs, 80, 16, 0.05);
            }
            let temp = get_flag_f32(&args, "--temp", 1.0);
            let top_k = get_flag_usize(&args, "--top-k", 0);
            let prompt_ids: Vec<usize> = tok.encode(&prompt).iter().map(|&x| x as usize).collect();
            let strategy = if top_k > 0 { SamplingStrategy::TopK { k: top_k } } else { SamplingStrategy::Greedy };
            let cfg = GenerationConfig { max_new_tokens: max_new, temperature: temp, strategy, window_size: 64, seed: 42 };
            let out_ids = infer_generate(&prompt_ids, &cfg, |ctx| model.forward_logits(*ctx.last().unwrap_or(&0)));
            let out: String = tok.decode(&out_ids.iter().map(|&x| x as u32).collect::<Vec<_>>());
            println!("{}", out);
        }
        "eval" => {
            let pos = positional(&args);
            let path = pos.get(0).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let merges: usize = pos.get(1).and_then(|s| s.parse().ok()).unwrap_or(20);
            let load_path = get_flag(&args, "--load");
            let seed = get_flag_u64(&args, "--split-seed", 42);
            let train_ratio = get_flag_f32(&args, "--train", 0.8);
            let val_ratio = get_flag_f32(&args, "--val", 0.1);
            let test_ratio = get_flag_f32(&args, "--test", 0.1);
            let d_model = get_flag_usize(&args, "--d-model", 16);

            let p = Path::new(&path);
            let ds = if p.is_dir() {
                Dataset::load_from_dir(p, &["txt", "md", "rs", "py", "js", "ts", "toml", "json"]).expect("failed to load dataset directory")
            } else {
                Dataset::load_text_file(p).expect("failed to load dataset")
            };
            let cfg = SplitConfig { train_ratio, val_ratio, test_ratio, seed };
            let split = match ds.split(&cfg) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("split error: {}", e);
                    std::process::exit(2);
                }
            };
            println!("split: train={} validation={} test={} seed={}", split.train.len(), split.validation.len(), split.test.len(), split.seed);

            let mut d_model_actual = d_model;
            let mut vocab_override: Option<usize> = None;
            if let Some(ref p) = load_path {
                if let Some((v, d)) = load_meta(p) {
                    vocab_override = Some(v);
                    d_model_actual = d;
                } else if let Some(v) = infer_alien_vocab_from_ckpt(p, d_model_actual) {
                    vocab_override = Some(v);
                    eprintln!("inferred_vocab_from_checkpoint={}", v);
                }
            }

            let tok = if let Some(ref p) = load_path {
                let tp = tok_sidecar(p);
                if Path::new(&tp).exists() {
                    if let Ok(t) = Tokenizer::load(Path::new(&tp)) {
                        eprintln!("loaded_tokenizer={}", tp);
                        t
                    } else {
                        tokenizer_for_split(&split.train, merges)
                    }
                } else {
                    tokenizer_for_split(&split.train, merges)
                }
            } else {
                tokenizer_for_split(&split.train, merges)
            };

            let vocab = vocab_override.unwrap_or_else(|| tok.vocab_size().max(8));
            let mut model = AlienModel::new(vocab, d_model_actual);

            if let Some(p) = load_path {
                let (_opt, step, loss) = model.load_checkpoint(Path::new(&p)).expect("failed to load checkpoint");
                println!("loaded_checkpoint={} step={} loss={:.6}", p, step, loss);
            } else {
                let train_ids = ids_for_split(&split.train, &tok);
                let pairs = make_next_token_pairs(&train_ids);
                let _ = train_model(&mut model, &pairs, 60, 16, 0.05);
            }

            println!("\n--- Validation ---");
            eval_split_alien(&model, &tok, &split.validation, d_model_actual);

            println!("\n--- Test ---");
            eval_split_alien(&model, &tok, &split.test, d_model_actual);
        }
        "train-transformer" => {
            let pos = positional(&args);
            let path = pos.get(0).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let steps: usize = pos.get(1).and_then(|s| s.parse().ok()).unwrap_or(100);
            let merges: usize = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);
            let save_path = get_flag(&args, "--save");
            let seed = get_flag_u64(&args, "--split-seed", 42);
            let train_ratio = get_flag_f32(&args, "--train", 0.8);
            let val_ratio = get_flag_f32(&args, "--val", 0.1);
            let test_ratio = get_flag_f32(&args, "--test", 0.1);
            let d_model = get_flag_usize(&args, "--d-model", 32);
            let seq_len = get_flag_usize(&args, "--seq-len", 64);

            let p = Path::new(&path);
            let ds = if p.is_dir() {
                Dataset::load_from_dir(p, &["txt", "md", "rs", "py", "js", "ts", "toml", "json"]).expect("failed to load dataset directory")
            } else {
                Dataset::load_text_file(p).expect("failed to load dataset")
            };
            let cfg = SplitConfig { train_ratio, val_ratio, test_ratio, seed };
            let split = match ds.split(&cfg) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("split error: {}", e);
                    std::process::exit(2);
                }
            };
            println!("split: train={} validation={} test={} seed={}", split.train.len(), split.validation.len(), split.test.len(), split.seed);

            // Train tokenizer on train split only (avoid data leakage)
            let tok = tokenizer_for_split(&split.train, merges);
            let vocab = tok.vocab_size().max(8);
            let train_ids = ids_for_split(&split.train, &tok);

            let mut model = TrainableTransformer::new(vocab, d_model);
            let log = train_transformer_lm(&mut model, &train_ids, seq_len, steps, 0.01, 1.0);
            let loss_last = log.losses.last().copied().unwrap_or(0.0);
            println!("trained_transformer: steps={} vocab={} train_tokens={} seq_len={}", steps, vocab, train_ids.len(), seq_len);
            println!("loss_first={:.6}", log.losses.first().copied().unwrap_or(0.0));
            println!("loss_last={:.6}", loss_last);

            println!("\n--- Validation ---");
            eval_split_transformer(&model, &tok, &split.validation, seq_len);

            println!("\n--- Test ---");
            eval_split_transformer(&model, &tok, &split.test, seq_len);

            if let Some(p) = save_path {
                // save params via checkpoint (optimizer state minimal)
                let opt = AdamW::new(model.param_count(), 0.01, 0.9, 0.999, 1e-8, 0.01);
                model.save_checkpoint(Path::new(&p), steps, loss_last, &opt).expect("failed to save checkpoint");
                let tp = tok_sidecar(&p);
                tok.save(Path::new(&tp)).expect("failed to save tokenizer");
                save_meta(&p, vocab, d_model);
                println!("saved_checkpoint={}", p);
                println!("saved_tokenizer={}", tp);
                println!("saved_meta={}", meta_sidecar(&p));
            }
        }
        "benchmark-code" => {
            let pos = positional(&args);
            let path = pos.get(0).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let merges: usize = pos.get(1).and_then(|s| s.parse().ok()).unwrap_or(20);
            let dim: usize = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);
            let steps: usize = pos.get(3).and_then(|s| s.parse().ok()).unwrap_or(60);
            let max_new: usize = pos.get(4).and_then(|s| s.parse().ok()).unwrap_or(20);

            let p = Path::new(&path);
            let text = if p.is_dir() {
                let ds = Dataset::load_from_dir(p, &["txt", "md", "rs", "py", "js", "ts", "toml", "json"]).expect("failed to load dataset directory");
                ds.samples.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join("\n")
            } else {
                std::fs::read_to_string(p).expect("failed to read text file")
            };

            let summary = llm_eval::run_code_benchmark(&text, merges, dim, steps, max_new);

            println!("coding-model evaluation benchmark");
            println!("total_cases={}", summary.total_cases);
            println!("passed_cases={}", summary.passed_cases);
            println!("failed_cases={}", summary.failed_cases);
            println!("pass_rate={:.4}", summary.pass_rate);
            println!("avg_keyword_match={:.4}", summary.avg_keyword_match);
            println!("forbidden_violations={}", summary.forbidden_violations);
            println!();
            for r in &summary.cases {
                println!(
                    "  [{}] {} ({}) matched={}/{} passed={}",
                    if r.passed { "PASS" } else { "FAIL" },
                    r.name,
                    r.language,
                    r.matched,
                    r.total,
                    r.passed
                );
                if !r.output.is_empty() {
                    println!("      output: {}", r.output.trim_end().chars().take(80).collect::<String>());
                }
            }
        }
        "infer-transformer" => {
            let pos = positional(&args);
            let path = pos.get(0).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let prompt = pos.get(1).cloned().unwrap_or_else(|| "fn".into());
            let max_new: usize = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(32);
            let load_path = get_flag(&args, "--load");
            let text = load_text(&path);
            let tok = load_or_train_tokenizer(load_path.as_deref(), &text, 20);
            let ids: Vec<usize> = tok.encode(&text).iter().map(|&x| x as usize).collect();
            let _pairs = make_next_token_pairs(&ids);
            let vocab = tok.vocab_size().max(8);
            let d_model = get_flag_usize(&args, "--d-model", 32);
            let mut model = TrainableTransformer::new(vocab, d_model);
            if let Some(p) = load_path {
                let (_opt, step, loss) = model.load_checkpoint(Path::new(&p)).expect("failed to load checkpoint");
                println!("loaded_checkpoint={} step={} loss={:.6}", p, step, loss);
            } else {
                let seq_len = get_flag_usize(&args, "--seq-len", 64);
                let _ = train_transformer_lm(&mut model, &ids, seq_len, 80, 0.01, 1.0);
            }
            let temp = get_flag_f32(&args, "--temp", 1.0);
            let top_k = get_flag_usize(&args, "--top-k", 0);
            let prompt_ids: Vec<usize> = tok.encode(&prompt).iter().map(|&x| x as usize).collect();
            let strategy = if top_k > 0 { SamplingStrategy::TopK { k: top_k } } else { SamplingStrategy::Greedy };
            let cfg = GenerationConfig { max_new_tokens: max_new, temperature: temp, strategy, window_size: 64, seed: 42 };
            let out_ids = infer_generate(&prompt_ids, &cfg, |ctx| {
                let (logits, _) = model.forward(ctx);
                let vs = model.vocab_size;
                logits[(logits.len()-vs)..].to_vec()
            });
            let out: String = tok.decode(&out_ids.iter().map(|&x| x as u32).collect::<Vec<_>>());
            println!("{}", out);
        }
        "eval-transformer" => {
            let pos = positional(&args);
            let path = pos.get(0).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let merges: usize = pos.get(1).and_then(|s| s.parse().ok()).unwrap_or(20);
            let load_path = get_flag(&args, "--load");
            let seed = get_flag_u64(&args, "--split-seed", 42);
            let train_ratio = get_flag_f32(&args, "--train", 0.8);
            let val_ratio = get_flag_f32(&args, "--val", 0.1);
            let test_ratio = get_flag_f32(&args, "--test", 0.1);
            let seq_len = get_flag_usize(&args, "--seq-len", 64);
            let d_model = get_flag_usize(&args, "--d-model", 32);

            let p = Path::new(&path);
            let ds = if p.is_dir() {
                Dataset::load_from_dir(p, &["txt", "md", "rs", "py", "js", "ts", "toml", "json"]).expect("failed to load dataset directory")
            } else {
                Dataset::load_text_file(p).expect("failed to load dataset")
            };
            let cfg = SplitConfig { train_ratio, val_ratio, test_ratio, seed };
            let split = match ds.split(&cfg) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("split error: {}", e);
                    std::process::exit(2);
                }
            };
            println!("split: train={} validation={} test={} seed={}", split.train.len(), split.validation.len(), split.test.len(), split.seed);

            let mut d_model_actual = d_model;
            let mut vocab_override: Option<usize> = None;
            if let Some(ref p) = load_path {
                if let Some((v, d)) = load_meta(p) {
                    vocab_override = Some(v);
                    d_model_actual = d;
                }
            }

            let tok = if let Some(ref p) = load_path {
                let tp = tok_sidecar(p);
                if Path::new(&tp).exists() {
                    if let Ok(t) = Tokenizer::load(Path::new(&tp)) {
                        eprintln!("loaded_tokenizer={}", tp);
                        t
                    } else {
                        tokenizer_for_split(&split.train, merges)
                    }
                } else {
                    tokenizer_for_split(&split.train, merges)
                }
            } else {
                tokenizer_for_split(&split.train, merges)
            };

            let vocab = vocab_override.unwrap_or_else(|| tok.vocab_size().max(8));
            let mut model = TrainableTransformer::new(vocab, d_model_actual);

            if let Some(ref p) = load_path {
                let (_opt, step, loss) = model.load_checkpoint(Path::new(p)).expect("failed to load checkpoint");
                println!("loaded_checkpoint={} step={} loss={:.6}", p, step, loss);
            } else {
                let train_ids = ids_for_split(&split.train, &tok);
                let _ = train_transformer_lm(&mut model, &train_ids, seq_len, 60, 0.01, 1.0);
            }

            println!("\n--- Validation ---");
            eval_split_transformer(&model, &tok, &split.validation, seq_len);

            println!("\n--- Test ---");
            eval_split_transformer(&model, &tok, &split.test, seq_len);
        }
        "chat" => {
            let pos = positional(&args);
            let path = pos.get(0).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let load_path = get_flag(&args, "--load");
            let mut d_model = get_flag_usize(&args, "--d-model", 16);
            let temp = get_flag_f32(&args, "--temp", 0.8);
            let top_k = get_flag_usize(&args, "--top-k", 40);
            let max_new = get_flag_usize(&args, "--max-new", 64);
            let mut vocab_override: Option<usize> = None;
            if let Some(ref p) = load_path {
                if let Some((v,d)) = load_meta(p) { vocab_override = Some(v); d_model = d; }
                else if let Some(v) = infer_alien_vocab_from_ckpt(p, d_model) { vocab_override = Some(v); eprintln!("inferred_vocab_from_checkpoint={}", v); }
            }
            let text = load_text(&path);
            let tok = load_or_train_tokenizer(load_path.as_deref(), &text, 20);
            let ids: Vec<usize> = tok.encode(&text).iter().map(|&x| x as usize).collect();
            let _pairs = make_next_token_pairs(&ids);
            let vocab = vocab_override.unwrap_or_else(|| tok.vocab_size().max(8));
            let mut model = AlienModel::new(vocab, d_model);
            if let Some(p) = load_path.clone() {
                let (_opt, step, loss) = model.load_checkpoint(Path::new(&p)).expect("failed to load checkpoint");
                println!("loaded_checkpoint={} step={} loss={:.6}", p, step, loss);
            } else {
                let _ = train_model(&mut model, &_pairs, 80, 16, 0.05);
            }
            println!("Chat mode (type /exit to quit)");
            use std::io::{self, Write};
            loop {
                print!("> ");
                io::stdout().flush().ok();
                let mut line = String::new();
                if io::stdin().read_line(&mut line).is_err() { break; }
                let prompt = line.trim_end().to_string();
                if prompt.is_empty() { continue; }
                if prompt == "/exit" || prompt == "/quit" { break; }
                let prompt_ids: Vec<usize> = tok.encode(&prompt).iter().map(|&x| x as usize).collect();
                let strategy = if top_k > 0 { SamplingStrategy::TopK { k: top_k } } else { SamplingStrategy::Greedy };
                let cfg = GenerationConfig { max_new_tokens: max_new, temperature: temp, strategy, window_size: 64, seed: 42 };
                let out_ids = infer_generate(&prompt_ids, &cfg, |ctx| model.forward_logits(*ctx.last().unwrap_or(&0)));
                let out: String = tok.decode(&out_ids.iter().map(|&x| x as u32).collect::<Vec<_>>());
                println!("{}", out);
            }
        }
        "debug-generate" => {
            let pos = positional(&args);
            let path = pos.get(0).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let prompt = pos.get(1).cloned().unwrap_or_else(|| "The".into());
            let max_new: usize = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);
            let load_path = get_flag(&args, "--load");
            let mut d_model = get_flag_usize(&args, "--d-model", 32);
            let mut vocab_override: Option<usize> = None;
            if let Some(ref p) = load_path { if let Some((v,d)) = load_meta(p) { vocab_override = Some(v); d_model = d; } }
            let text = load_text(&path);
            let tok = load_or_train_tokenizer(load_path.as_deref(), &text, 20);
            let _ids: Vec<usize> = tok.encode(&text).iter().map(|&x| x as usize).collect();
            let vocab = vocab_override.unwrap_or_else(|| tok.vocab_size().max(8));
            let mut model = TrainableTransformer::new(vocab, d_model);
            if let Some(p) = load_path.clone() {
                let (_opt, step, loss) = model.load_checkpoint(Path::new(&p)).expect("failed to load checkpoint");
                println!("loaded_checkpoint={} step={} loss={:.6}", p, step, loss);
            }
            let mut ctx_ids: Vec<usize> = tok.encode(&prompt).iter().map(|&x| x as usize).collect();
            println!("prompt_ids={:?}", ctx_ids);
            for step in 0..max_new {
                let window = if ctx_ids.len() > 64 { ctx_ids[ctx_ids.len()-64..].to_vec() } else { ctx_ids.clone() };
                let (logits, _) = model.forward(&window);
                let vs = model.vocab_size;
                let row = &logits[(logits.len()-vs)..];
                let mut indexed: Vec<(usize,f32)> = row.iter().copied().enumerate().collect();
                indexed.sort_by(|a,b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let best = indexed[0].0;
                let decoded = tok.decode(&[best as u32]);
                let alts: Vec<String> = indexed.iter().take(5).map(|(i,v)| format!("{}:{}:{:.3}", i, tok.decode(&[*i as u32]).replace('\n',"\\n"), v)).collect();
                println!("step={} pick={} '{}' logit={:.3} alts=[{}]", step, best, decoded.replace('\n',"\\n"), indexed[0].1, alts.join(", "));
                ctx_ids.push(best);
            }
            let out = tok.decode(&ctx_ids.iter().map(|&x| x as u32).collect::<Vec<_>>());
            println!("FULL={}", out);
        }
        "chat-transformer" => {
            let pos = positional(&args);
            let path = pos.get(0).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let load_path = get_flag(&args, "--load");
            let d_model = get_flag_usize(&args, "--d-model", 32);
            let temp = get_flag_f32(&args, "--temp", 0.8);
            let top_k = get_flag_usize(&args, "--top-k", 40);
            let max_new = get_flag_usize(&args, "--max-new", 64);
            let text = load_text(&path);
            let tok = load_or_train_tokenizer(load_path.as_deref(), &text, 20);
            let ids: Vec<usize> = tok.encode(&text).iter().map(|&x| x as usize).collect();
            let _pairs = make_next_token_pairs(&ids);
            let vocab = tok.vocab_size().max(8);
            let mut model = TrainableTransformer::new(vocab, d_model);
            if let Some(p) = load_path.clone() {
                let (_opt, step, loss) = model.load_checkpoint(Path::new(&p)).expect("failed to load checkpoint");
                println!("loaded_checkpoint={} step={} loss={:.6}", p, step, loss);
            } else {
                let seq_len = get_flag_usize(&args, "--seq-len", 64);
                let _ = train_transformer_lm(&mut model, &ids, seq_len, 80, 0.01, 1.0);
            }
            println!("Chat mode (transformer). Type /exit to quit");
            use std::io::{self, Write};
            loop {
                print!("> ");
                io::stdout().flush().ok();
                let mut line = String::new();
                if io::stdin().read_line(&mut line).is_err() { break; }
                let prompt = line.trim_end().to_string();
                if prompt.is_empty() { continue; }
                if prompt == "/exit" || prompt == "/quit" { break; }
                let prompt_ids: Vec<usize> = tok.encode(&prompt).iter().map(|&x| x as usize).collect();
                let strategy = if top_k > 0 { SamplingStrategy::TopK { k: top_k } } else { SamplingStrategy::Greedy };
                let cfg = GenerationConfig { max_new_tokens: max_new, temperature: temp, strategy, window_size: 64, seed: 42 };
                let out_ids = infer_generate(&prompt_ids, &cfg, |ctx| {
                    let (logits, _) = model.forward(ctx);
                    let vs = model.vocab_size;
                    logits[(logits.len()-vs)..].to_vec()
                });
                let out: String = tok.decode(&out_ids.iter().map(|&x| x as u32).collect::<Vec<_>>());
                println!("{}", out);
            }
        }
        "split" => {
            let pos = positional(&args);
            let path = pos.get(0).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let seed = get_flag_u64(&args, "--seed", 42);
            let train_ratio = get_flag_f32(&args, "--train", 0.8);
            let val_ratio = get_flag_f32(&args, "--val", 0.1);
            let test_ratio = get_flag_f32(&args, "--test", 0.1);
            let p = Path::new(&path);
            let ds = if p.is_dir() {
                Dataset::load_from_dir(p, &["txt", "md", "rs", "py", "js", "ts", "toml", "json"]).expect("failed to load dataset directory")
            } else {
                Dataset::load_text_file(p).expect("failed to load dataset")
            };
            let cfg = SplitConfig { train_ratio, val_ratio, test_ratio, seed };
            match ds.split(&cfg) {
                Ok(split) => {
                    println!("total_passages={}", split.total_passages);
                    println!("unique_passages={}", split.unique_passages);
                    println!("duplicates_removed={}", split.duplicate_passages_removed);
                    println!("train_count={}", split.train.len());
                    println!("validation_count={}", split.validation.len());
                    println!("test_count={}", split.test.len());
                    println!("train_ratio={:.4}", split.train_ratio);
                    println!("validation_ratio={:.4}", split.val_ratio);
                    println!("test_ratio={:.4}", split.test_ratio);
                    println!("seed={}", split.seed);
                }
                Err(e) => {
                    eprintln!("split error: {}", e);
                    std::process::exit(2);
                }
            }
        }
        "help" | "--help" | "-h" => usage(),
        _ => { usage(); std::process::exit(2); }
    }
}
