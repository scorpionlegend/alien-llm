use std::env;
use std::fs;
use llm_tokenizer::Tokenizer;
use llm_model::{AlienModel, make_next_token_pairs, train_model, generate_text};
use llm_eval::{evaluate_next_token};

fn usage() {
    eprintln!("Alien LLM v{}", env!("CARGO_PKG_VERSION"));
    eprintln!("Usage:");
    eprintln!("  alien-llm tokenize <text>");
    eprintln!("  alien-llm train <text-file> [steps] [merges]");
    eprintln!("  alien-llm infer <text-file> <prompt> [max_new_tokens]");
    eprintln!("  alien-llm eval <text-file> [merges]");
    eprintln!("  alien-llm version");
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
            let path = args.get(2).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let steps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(100);
            let merges: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(20);
            let text = fs::read_to_string(&path).expect("failed to read text file");
            let mut tok = Tokenizer::new();
            tok.train(&[&text], merges);
            let ids: Vec<usize> = tok.encode(&text).iter().map(|&x| x as usize).collect();
            let pairs = make_next_token_pairs(&ids);
            let vocab = tok.vocab_size().max(8);
            let mut model = AlienModel::new(vocab, 16);
            let (_opt, log) = train_model(&mut model, &pairs, steps, 16, 0.05);
            println!("trained: steps={} vocab={} pairs={}", steps, vocab, pairs.len());
            println!("loss_first={:.6}", log.losses.first().copied().unwrap_or(0.0));
            println!("loss_last={:.6}", log.losses.last().copied().unwrap_or(0.0));
        }
        "infer" => {
            let path = args.get(2).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let prompt = args.get(3).cloned().unwrap_or_else(|| "fn".into());
            let max_new: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(32);
            let text = fs::read_to_string(&path).expect("failed to read text file");
            let mut tok = Tokenizer::new();
            tok.train(&[&text], 20);
            let ids: Vec<usize> = tok.encode(&text).iter().map(|&x| x as usize).collect();
            let pairs = make_next_token_pairs(&ids);
            let vocab = tok.vocab_size().max(8);
            let mut model = AlienModel::new(vocab, 16);
            let _ = train_model(&mut model, &pairs, 80, 16, 0.05);
            let out = generate_text(&model, &tok, &prompt, max_new);
            println!("{}", out);
        }
        "eval" => {
            let path = args.get(2).cloned().unwrap_or_else(|| { usage(); std::process::exit(2); });
            let merges: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);
            let text = fs::read_to_string(&path).expect("failed to read text file");
            let mut tok = Tokenizer::new();
            tok.train(&[&text], merges);
            let ids: Vec<usize> = tok.encode(&text).iter().map(|&x| x as usize).collect();
            let pairs = make_next_token_pairs(&ids);
            let vocab = tok.vocab_size().max(8);
            let mut model = AlienModel::new(vocab, 16);
            let _ = train_model(&mut model, &pairs, 60, 16, 0.05);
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
