use std::env;
use std::fs;
use std::path::Path;
use llm_tokenizer::Tokenizer;
use llm_model::{AlienModel, make_next_token_pairs, train_model, generate_text};
use llm_eval::evaluate_next_token;

fn usage() {
    eprintln!("Alien LLM v{}", env!("CARGO_PKG_VERSION"));
    eprintln!("Usage:");
    eprintln!("  alien-llm tokenize <text>");
    eprintln!("  alien-llm train <text-file> [steps] [merges] [--save checkpoint.ckpt]");
    eprintln!("  alien-llm infer <text-file> <prompt> [max_new_tokens] [--load checkpoint.ckpt]");
    eprintln!("  alien-llm eval <text-file> [merges] [--load checkpoint.ckpt]");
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
            let text = fs::read_to_string(&path).expect("failed to read text file");
            let (_tok, pairs, vocab) = build_tokenizer_and_pairs(&text, merges);
            let mut model = AlienModel::new(vocab, 16);
            let (opt, log) = train_model(&mut model, &pairs, steps, 16, 0.05);
            let loss_last = log.losses.last().copied().unwrap_or(0.0);
            println!("trained: steps={} vocab={} pairs={}", steps, vocab, pairs.len());
            println!("loss_first={:.6}", log.losses.first().copied().unwrap_or(0.0));
            println!("loss_last={:.6}", loss_last);
            if let Some(p) = save_path {
                model.save_checkpoint(Path::new(&p), steps, loss_last, &opt).expect("failed to save checkpoint");
                println!("saved_checkpoint={}", p);
            }
        }
        "infer" => {
            let pos = positional(&args);
            let path = pos.get(0).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let prompt = pos.get(1).cloned().unwrap_or_else(|| "fn".into());
            let max_new: usize = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(32);
            let load_path = get_flag(&args, "--load");
            let text = fs::read_to_string(&path).expect("failed to read text file");
            let (tok, pairs, vocab) = build_tokenizer_and_pairs(&text, 20);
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
            let text = fs::read_to_string(&path).expect("failed to read text file");
            let (_tok, pairs, vocab) = build_tokenizer_and_pairs(&text, merges);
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
        "help" | "--help" | "-h" => usage(),
        _ => { usage(); std::process::exit(2); }
    }
}
