use std::env;
use std::path::Path;
use llm_dataset::Dataset;
use llm_tokenizer::Tokenizer;
use llm_model::{AlienModel, make_next_token_pairs, train_model, generate_text};
use llm_model::autograd_transformer::{TrainableTransformer, train_transformer_lm};
use llm_eval::evaluate_next_token;
use llm_training::AdamW;

fn usage() {
    eprintln!("Alien LLM v{}", env!("CARGO_PKG_VERSION"));
    eprintln!("Usage:");
    eprintln!("  alien-llm tokenize <text>");
    eprintln!("  alien-llm train <text-file> [steps] [merges] [--save checkpoint.ckpt]");
    eprintln!("  alien-llm infer <text-file> <prompt> [max_new_tokens] [--load checkpoint.ckpt]");
    eprintln!("  alien-llm eval <text-file> [merges] [--load checkpoint.ckpt]");
    eprintln!("  alien-llm train-transformer <text-file> [steps] [merges] [--save checkpoint.ckpt]");
    eprintln!("  alien-llm infer-transformer <text-file> <prompt> [max_new_tokens] [--load checkpoint.ckpt]");
    eprintln!("  alien-llm eval-transformer <text-file> [merges] [--load checkpoint.ckpt]");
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

fn positional(args: &[String]) -> Vec<String> {
    // skip program and command, skip flag pairs
    let mut out = Vec::new();
    let mut i = 2; // after cmd
    while i < args.len() {
        if args[i] == "--save" || args[i] == "--load" {
            i += 2;
            continue;
        }
        out.push(args[i].clone());
        i += 1;
    }
    out
}

fn load_text(path: &str) -> String {
    let ds = Dataset::load_text_file(Path::new(path)).expect("failed to load dataset");
    ds.samples.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join("\n")
}

fn tok_sidecar(ckpt: &str) -> String { format!("{}.tok", ckpt) }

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

fn build_tokenizer_and_pairs(text: &str, merges: usize) -> (Tokenizer, Vec<(usize, usize)>, usize) {
    let mut tok = Tokenizer::new();
    tok.train(&[text], merges);
    let ids: Vec<usize> = tok.encode(text).iter().map(|&x| x as usize).collect();
    let pairs = make_next_token_pairs(&ids);
    let vocab = tok.vocab_size().max(8);
    (tok, pairs, vocab)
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
            let steps: usize = pos.get(1).and_then(|s| s.parse().ok()).unwrap_or(100);
            let merges: usize = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);
            let save_path = get_flag(&args, "--save");
            let text = load_text(&path);
            let (tok, pairs, vocab) = build_tokenizer_and_pairs(&text, merges);
            let mut model = AlienModel::new(vocab, 16);
            let (opt, log) = train_model(&mut model, &pairs, steps, 16, 0.05);
            let loss_last = log.losses.last().copied().unwrap_or(0.0);
            println!("trained: steps={} vocab={} pairs={}", steps, vocab, pairs.len());
            println!("loss_first={:.6}", log.losses.first().copied().unwrap_or(0.0));
            println!("loss_last={:.6}", loss_last);
            if let Some(p) = save_path {
                model.save_checkpoint(Path::new(&p), steps, loss_last, &opt).expect("failed to save checkpoint");
                let tp = tok_sidecar(&p);
                tok.save(Path::new(&tp)).expect("failed to save tokenizer");
                println!("saved_checkpoint={}", p);
                println!("saved_tokenizer={}", tp);
            }
        }
        "infer" => {
            let pos = positional(&args);
            let path = pos.get(0).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let prompt = pos.get(1).cloned().unwrap_or_else(|| "fn".into());
            let max_new: usize = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(32);
            let load_path = get_flag(&args, "--load");
            let text = load_text(&path);
            let tok = load_or_train_tokenizer(load_path.as_deref(), &text, 20);
            let ids: Vec<usize> = tok.encode(&text).iter().map(|&x| x as usize).collect();
            let pairs = make_next_token_pairs(&ids);
            let vocab = tok.vocab_size().max(8);
            let mut model = AlienModel::new(vocab, 16);
            if let Some(p) = load_path {
                let (_opt, step, loss) = model.load_checkpoint(Path::new(&p)).expect("failed to load checkpoint");
                println!("loaded_checkpoint={} step={} loss={:.6}", p, step, loss);
            } else {
                let _ = train_model(&mut model, &pairs, 80, 16, 0.05);
            }
            let out = generate_text(&model, &tok, &prompt, max_new);
            println!("{}", out);
        }
        "eval" => {
            let pos = positional(&args);
            let path = pos.get(0).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let merges: usize = pos.get(1).and_then(|s| s.parse().ok()).unwrap_or(20);
            let load_path = get_flag(&args, "--load");
            let text = load_text(&path);
            let tok = load_or_train_tokenizer(load_path.as_deref(), &text, merges);
            let ids: Vec<usize> = tok.encode(&text).iter().map(|&x| x as usize).collect();
            let pairs = make_next_token_pairs(&ids);
            let vocab = tok.vocab_size().max(8);
            let mut model = AlienModel::new(vocab, 16);
            if let Some(p) = load_path {
                let (_opt, step, loss) = model.load_checkpoint(Path::new(&p)).expect("failed to load checkpoint");
                println!("loaded_checkpoint={} step={} loss={:.6}", p, step, loss);
            } else {
                let _ = train_model(&mut model, &pairs, 60, 16, 0.05);
            }
            let metrics = evaluate_next_token(&model, &pairs[..pairs.len().min(500)]);
            println!("samples={}", metrics.samples);
            println!("avg_loss={:.6}", metrics.avg_loss);
            println!("perplexity={:.6}", metrics.perplexity);
            println!("accuracy={:.4}", metrics.accuracy);
        }
        "train-transformer" => {
            let pos = positional(&args);
            let path = pos.get(0).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let steps: usize = pos.get(1).and_then(|s| s.parse().ok()).unwrap_or(100);
            let merges: usize = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);
            let save_path = get_flag(&args, "--save");
            let text = load_text(&path);
            let (tok, pairs, vocab) = build_tokenizer_and_pairs(&text, merges);
            let mut model = TrainableTransformer::new(vocab, 32);
            let log = train_transformer_lm(&mut model, &pairs, steps, 0.01, 1.0);
            let loss_last = log.losses.last().copied().unwrap_or(0.0);
            println!("trained_transformer: steps={} vocab={} pairs={}", steps, vocab, pairs.len());
            println!("loss_first={:.6}", log.losses.first().copied().unwrap_or(0.0));
            println!("loss_last={:.6}", loss_last);
            if let Some(p) = save_path {
                // save params via checkpoint (optimizer state minimal)
                let opt = AdamW::new(model.param_count(), 0.01, 0.9, 0.999, 1e-8, 0.01);
                model.save_checkpoint(Path::new(&p), steps, loss_last, &opt).expect("failed to save checkpoint");
                let tp = tok_sidecar(&p);
                tok.save(Path::new(&tp)).expect("failed to save tokenizer");
                println!("saved_checkpoint={}", p);
                println!("saved_tokenizer={}", tp);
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
            let pairs = make_next_token_pairs(&ids);
            let vocab = tok.vocab_size().max(8);
            let mut model = TrainableTransformer::new(vocab, 32);
            if let Some(p) = load_path {
                let (_opt, step, loss) = model.load_checkpoint(Path::new(&p)).expect("failed to load checkpoint");
                println!("loaded_checkpoint={} step={} loss={:.6}", p, step, loss);
            } else {
                let _ = train_transformer_lm(&mut model, &pairs, 80, 0.01, 1.0);
            }
            let prompt_ids: Vec<usize> = tok.encode(&prompt).iter().map(|&x| x as usize).collect();
            let out_ids = model.generate(&prompt_ids, max_new);
            let out: String = tok.decode(&out_ids.iter().map(|&x| x as u32).collect::<Vec<_>>());
            println!("{}", out);
        }
        "eval-transformer" => {
            let pos = positional(&args);
            let path = pos.get(0).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let merges: usize = pos.get(1).and_then(|s| s.parse().ok()).unwrap_or(20);
            let load_path = get_flag(&args, "--load");
            let text = load_text(&path);
            let tok = load_or_train_tokenizer(load_path.as_deref(), &text, merges);
            let ids: Vec<usize> = tok.encode(&text).iter().map(|&x| x as usize).collect();
            let pairs = make_next_token_pairs(&ids);
            let vocab = tok.vocab_size().max(8);
            let mut model = TrainableTransformer::new(vocab, 32);
            if let Some(p) = load_path {
                let (_opt, step, loss) = model.load_checkpoint(Path::new(&p)).expect("failed to load checkpoint");
                println!("loaded_checkpoint={} step={} loss={:.6}", p, step, loss);
            } else {
                let _ = train_transformer_lm(&mut model, &pairs, 60, 0.01, 1.0);
            }
            // simple eval: average loss on subset
            let mut total = 0.0f32; let mut n = 0usize; let mut correct = 0usize;
            let mut opt = AdamW::new(model.param_count(), 0.0, 0.9, 0.999, 1e-8, 0.0);
            for &(inp,tgt) in pairs.iter().take(200) {
                // compute loss without updating by using a copy-like approach: run forward manually via train_step on clone? no clone.
                // approximate: use forward logits through generate path not available; skip update by setting lr 0
                let loss = model.train_step(&[inp], tgt, &mut opt, 1.0); // lr 0 means no update
                // accuracy: predict
                let (logits, _) = model.forward(&[inp]);
                let vocab_s = model.vocab_size;
                let row = &logits[(logits.len()-vocab_s)..];
                let mut best=0usize; let mut bv=f32::NEG_INFINITY; for (i,&v) in row.iter().enumerate(){ if v>bv{bv=v;best=i;} }
                if best==tgt { correct+=1; }
                total += loss; n+=1;
            }
            let avg_loss = if n>0 { total/n as f32 } else {0.0};
            println!("samples={}", n);
            println!("avg_loss={:.6}", avg_loss);
            println!("perplexity={:.6}", avg_loss.exp());
            println!("accuracy={:.4}", if n>0 { correct as f32 / n as f32 } else {0.0});
        }
        "help" | "--help" | "-h" => usage(),
        _ => { usage(); std::process::exit(2); }
    }
}
