// llm-eval crate - evaluation & regression harness (N3)

use llm_inference::{generate, GenerationConfig, SamplingStrategy};
use llm_model::AlienModel;
use llm_tokenizer::Tokenizer;
use llm_tools::{ArgDef, ArgKind, PermissionPolicy, ToolCall, ToolDef, ToolRegistry, ToolValue};

#[derive(Clone, Debug, Default)]
pub struct EvalMetrics {
    pub avg_loss: f32,
    pub perplexity: f32,
    pub accuracy: f32,
    pub samples: usize,
}

pub fn perplexity_from_loss(loss: f32) -> f32 {
    loss.exp()
}

/// Evaluate a simple next-token model on (input,target) pairs.
pub fn evaluate_next_token(model: &AlienModel, pairs: &[(usize, usize)]) -> EvalMetrics {
    if pairs.is_empty() { return EvalMetrics::default(); }
    let mut total_loss = 0.0f32;
    let mut correct = 0usize;
    for &(inp, tgt) in pairs {
        let logits = model.forward_logits(inp);
        // softmax cross entropy
        let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|x| (x-max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|x| x / sum.max(1e-9)).collect();
        let p = probs.get(tgt.min(probs.len()-1)).copied().unwrap_or(1e-9).max(1e-9);
        total_loss += -p.ln();
        let pred = model.predict_next(inp);
        if pred == tgt { correct += 1; }
    }
    let avg_loss = total_loss / pairs.len() as f32;
    EvalMetrics {
        avg_loss,
        perplexity: perplexity_from_loss(avg_loss),
        accuracy: correct as f32 / pairs.len() as f32,
        samples: pairs.len(),
    }
}

#[derive(Clone, Debug)]
pub struct CodeEvalCase {
    pub name: String,
    pub prompt: String,
    pub expected_keywords: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct CodeEvalResult {
    pub name: String,
    pub passed: bool,
    pub output: String,
    pub matched: usize,
    pub total: usize,
}

pub fn default_code_eval_cases() -> Vec<CodeEvalCase> {
    vec![
        CodeEvalCase { name: "rust_add".into(), prompt: "fn add".into(), expected_keywords: vec!["fn".into(), "add".into()] },
        CodeEvalCase { name: "rust_main".into(), prompt: "fn main".into(), expected_keywords: vec!["fn".into(), "main".into()] },
    ]
}

/// Simple code generation eval: checks generated output contains expected keywords.
pub fn evaluate_code_generation(model: &AlienModel, tok: &Tokenizer, cases: &[CodeEvalCase], max_new_tokens: usize) -> Vec<CodeEvalResult> {
    let mut results = Vec::new();
    for case in cases {
        let prompt_ids: Vec<usize> = tok.encode(&case.prompt).iter().map(|&x| x as usize).collect();
        let out_ids = model.generate(&prompt_ids, max_new_tokens);
        let out = tok.decode(&out_ids.iter().map(|&x| x as u32).collect::<Vec<_>>());
        let lower = out.to_lowercase();
        let matched = case.expected_keywords.iter().filter(|k| lower.contains(&k.to_lowercase())).count();
        results.push(CodeEvalResult {
            name: case.name.clone(),
            passed: matched == case.expected_keywords.len(),
            output: out,
            matched,
            total: case.expected_keywords.len(),
        });
    }
    results
}

/// Tool-call format regression: ensure tool calls can be constructed/validated/serialized as protocol.
pub fn validate_tool_call_format() -> Result<(), String> {
    let mut reg = ToolRegistry::new();
    reg.register(ToolDef::new("read_file", "Read a file", vec![
        ArgDef::new("path", "File path", ArgKind::String, true),
    ]));
    let call = ToolCall::new("read_file").with_arg("path", ToolValue::String("src/main.rs".into())).with_id("c1");
    let def = reg.get("read_file").ok_or("missing tool def")?;
    def.validate_call(&call).map_err(|e| e.to_string())?;
    // round-trip style checks
    if call.name != "read_file" { return Err("name mismatch".into()); }
    if call.call_id.as_deref() != Some("c1") { return Err("id mismatch".into()); }
    let v = call.arguments.get("path").ok_or("missing arg")?;
    if v.as_str() != Some("src/main.rs") { return Err("arg mismatch".into()); }
    let _policy = PermissionPolicy::new(llm_tools::Permission::Allow);
    Ok(())
}

/// Generation stability regression: same seed/config should produce same output.
pub fn generation_stability_check() -> bool {
    let cfg = GenerationConfig {
        max_new_tokens: 16,
        temperature: 0.8,
        strategy: SamplingStrategy::TopK { k: 3 },
        window_size: 32,
        seed: 12345,
    };
    let logits_fn = |_ctx: &[usize]| vec![0.1f32, 2.0, 1.5, 0.5, -1.0];
    let a = generate(&[1], &cfg, logits_fn);
    let b = generate(&[1], &cfg, logits_fn);
    a == b
}

pub fn version() -> &'static str { env!("CARGO_PKG_VERSION") }

#[cfg(test)]
mod tests {
    use super::*;
    use llm_model::train_from_text;
    use llm_model::make_next_token_pairs;

    #[test]
    fn perplexity_and_accuracy_eval() {
        let code = "fn add(a: i32, b: i32) -> i32 { a + b }\n";
        let mut corpus = String::new();
        for _ in 0..60 { corpus.push_str(code); }
        let (model, tok, _log) = train_from_text(&corpus, 20, 16, 60, 16, 0.05);
        let ids: Vec<usize> = tok.encode(&corpus).iter().map(|&x| x as usize).collect();
        let pairs = make_next_token_pairs(&ids);
        let metrics = evaluate_next_token(&model, &pairs[..pairs.len().min(200)]);
        assert!(metrics.samples > 0);
        assert!(metrics.avg_loss.is_finite());
        assert!(metrics.perplexity.is_finite());
        assert!(metrics.accuracy >= 0.0 && metrics.accuracy <= 1.0);
    }

    #[test]
    fn code_eval_and_tool_format_and_stability() {
        let code = "fn add(a: i32, b: i32) -> i32 { a + b }\n";
        let mut corpus = String::new();
        for _ in 0..60 { corpus.push_str(code); }
        let (model, tok, _log) = train_from_text(&corpus, 20, 16, 60, 16, 0.05);
        let cases = default_code_eval_cases();
        let results = evaluate_code_generation(&model, &tok, &cases, 20);
        assert_eq!(results.len(), cases.len());
        assert!(results.iter().all(|r| !r.output.is_empty()));

        validate_tool_call_format().unwrap();
        assert!(generation_stability_check());
    }
}
