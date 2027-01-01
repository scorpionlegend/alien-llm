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

// ---------------------------------------------------------------------------
// Coding-model evaluation benchmarks
// ---------------------------------------------------------------------------

/// A single code generation evaluation case.
#[derive(Clone, Debug)]
pub struct CodeEvalCase {
    pub name: String,
    pub language: String,
    pub prompt: String,
    pub expected_keywords: Vec<String>,
    pub forbidden_keywords: Vec<String>,
}

/// Result of a single code eval case.
#[derive(Clone, Debug, Default)]
pub struct CodeEvalResult {
    pub name: String,
    pub language: String,
    pub passed: bool,
    pub output: String,
    pub matched: usize,
    pub total: usize,
    pub forbidden_found: usize,
}

/// Aggregated results across all code eval cases.
#[derive(Clone, Debug, Default)]
pub struct CodeBenchmarkSummary {
    pub total_cases: usize,
    pub passed_cases: usize,
    pub failed_cases: usize,
    pub pass_rate: f32,
    pub avg_keyword_match: f32,
    pub forbidden_violations: usize,
    pub cases: Vec<CodeEvalResult>,
}

/// Default code evaluation cases covering multiple languages and patterns.
pub fn default_code_eval_cases() -> Vec<CodeEvalCase> {
    vec![
        // Rust
        CodeEvalCase {
            name: "rust_add".into(),
            language: "rust".into(),
            prompt: "fn add".into(),
            expected_keywords: vec!["fn".into(), "add".into()],
            forbidden_keywords: Vec::new(),
        },
        CodeEvalCase {
            name: "rust_main".into(),
            language: "rust".into(),
            prompt: "fn main".into(),
            expected_keywords: vec!["fn".into(), "main".into()],
            forbidden_keywords: Vec::new(),
        },
        CodeEvalCase {
            name: "rust_struct".into(),
            language: "rust".into(),
            prompt: "struct Point".into(),
            expected_keywords: vec!["struct".into(), "Point".into()],
            forbidden_keywords: Vec::new(),
        },
        CodeEvalCase {
            name: "rust_impl".into(),
            language: "rust".into(),
            prompt: "impl Point".into(),
            expected_keywords: vec!["impl".into(), "Point".into()],
            forbidden_keywords: Vec::new(),
        },
        CodeEvalCase {
            name: "rust_match".into(),
            language: "rust".into(),
            prompt: "match x".into(),
            expected_keywords: vec!["match".into()],
            forbidden_keywords: Vec::new(),
        },
        CodeEvalCase {
            name: "rust_loop".into(),
            language: "rust".into(),
            prompt: "for i in".into(),
            expected_keywords: vec!["for".into()],
            forbidden_keywords: Vec::new(),
        },
        // Python
        CodeEvalCase {
            name: "python_def".into(),
            language: "python".into(),
            prompt: "def add".into(),
            expected_keywords: vec!["def".into(), "add".into()],
            forbidden_keywords: Vec::new(),
        },
        CodeEvalCase {
            name: "python_class".into(),
            language: "python".into(),
            prompt: "class Point".into(),
            expected_keywords: vec!["class".into(), "Point".into()],
            forbidden_keywords: Vec::new(),
        },
        CodeEvalCase {
            name: "python_if".into(),
            language: "python".into(),
            prompt: "if x >".into(),
            expected_keywords: vec!["if".into()],
            forbidden_keywords: Vec::new(),
        },
        CodeEvalCase {
            name: "python_for".into(),
            language: "python".into(),
            prompt: "for i in".into(),
            expected_keywords: vec!["for".into()],
            forbidden_keywords: Vec::new(),
        },
        CodeEvalCase {
            name: "python_list".into(),
            language: "python".into(),
            prompt: "my_list =".into(),
            expected_keywords: vec!["=".into(), "list".into()],
            forbidden_keywords: Vec::new(),
        },
        // JavaScript
        CodeEvalCase {
            name: "js_function".into(),
            language: "javascript".into(),
            prompt: "function add".into(),
            expected_keywords: vec!["function".into(), "add".into()],
            forbidden_keywords: Vec::new(),
        },
        CodeEvalCase {
            name: "js_arrow".into(),
            language: "javascript".into(),
            prompt: "const add =".into(),
            expected_keywords: vec!["const".into(), "add".into()],
            forbidden_keywords: Vec::new(),
        },
        CodeEvalCase {
            name: "js_for".into(),
            language: "javascript".into(),
            prompt: "for (let".into(),
            expected_keywords: vec!["for".into()],
            forbidden_keywords: Vec::new(),
        },
        CodeEvalCase {
            name: "js_if".into(),
            language: "javascript".into(),
            prompt: "if (x".into(),
            expected_keywords: vec!["if".into()],
            forbidden_keywords: Vec::new(),
        },
        // General coding patterns
        CodeEvalCase {
            name: "general_function".into(),
            language: "generic".into(),
            prompt: "def compute".into(),
            expected_keywords: vec!["def".into(), "compute".into()],
            forbidden_keywords: Vec::new(),
        },
        CodeEvalCase {
            name: "general_return".into(),
            language: "generic".into(),
            prompt: "return result".into(),
            expected_keywords: vec!["return".into(), "result".into()],
            forbidden_keywords: Vec::new(),
        },
        CodeEvalCase {
            name: "general_print".into(),
            language: "generic".into(),
            prompt: "print(".into(),
            expected_keywords: vec!["print".into()],
            forbidden_keywords: Vec::new(),
        },
    ]
}

/// Simple code generation eval: checks generated output contains expected keywords.
pub fn evaluate_code_generation(
    model: &AlienModel,
    tok: &Tokenizer,
    cases: &[CodeEvalCase],
    max_new_tokens: usize,
) -> Vec<CodeEvalResult> {
    let mut results = Vec::new();
    for case in cases {
        let prompt_ids: Vec<usize> = tok
            .encode(&case.prompt)
            .iter()
            .map(|&x| x as usize)
            .collect();
        let out_ids = model.generate(&prompt_ids, max_new_tokens);
        let out = tok
            .decode(&out_ids.iter().map(|&x| x as u32).collect::<Vec<_>>());
        let lower = out.to_lowercase();
        let matched = case
            .expected_keywords
            .iter()
            .filter(|k| lower.contains(&k.to_lowercase()))
            .count();
        let forbidden_found = case
            .forbidden_keywords
            .iter()
            .filter(|k| lower.contains(&k.to_lowercase()))
            .count();
        let passed = matched == case.expected_keywords.len() && forbidden_found == 0;
        results.push(CodeEvalResult {
            name: case.name.clone(),
            language: case.language.clone(),
            passed,
            output: out,
            matched,
            total: case.expected_keywords.len(),
            forbidden_found,
        });
    }
    results
}

/// Aggregate code eval results into a summary.
pub fn summarize_code_eval(results: &[CodeEvalResult]) -> CodeBenchmarkSummary {
    let total = results.len();
    let passed = results.iter().filter(|r| r.passed).count();
    let failed = total - passed;
    let pass_rate = if total > 0 { passed as f32 / total as f32 } else { 0.0 };
    let avg_match = if total > 0 {
        results.iter().map(|r| if r.total > 0 { r.matched as f32 / r.total as f32 } else { 0.0 }).sum::<f32>() / total as f32
    } else {
        0.0
    };
    let forbidden_violations = results.iter().map(|r| r.forbidden_found).sum();
    CodeBenchmarkSummary {
        total_cases: total,
        passed_cases: passed,
        failed_cases: failed,
        pass_rate,
        avg_keyword_match: avg_match,
        forbidden_violations,
        cases: results.to_vec(),
    }
}

/// Run a full coding-model evaluation benchmark: trains a small model on a code
/// corpus, then evaluates code generation across all default cases.
pub fn run_code_benchmark(
    code_corpus: &str,
    tokenizer_merges: usize,
    model_dim: usize,
    train_steps: usize,
    max_new_tokens: usize,
) -> CodeBenchmarkSummary {
    use llm_model::train_from_text;

    let mut corpus = String::new();
    for _ in 0..train_steps.max(1) {
        corpus.push_str(code_corpus);
    }

    let (model, tok, _log) = train_from_text(&corpus, tokenizer_merges, model_dim, train_steps.max(1), 16, 0.05);

    let cases = default_code_eval_cases();
    let results = evaluate_code_generation(&model, &tok, &cases, max_new_tokens);
    summarize_code_eval(&results)
}

/// Tool-call format regression: ensure tool calls can be constructed/validated/serialized as protocol.
pub fn validate_tool_call_format() -> Result<(), String> {
    let mut reg = ToolRegistry::new();
    reg.register(ToolDef::new(
        "read_file",
        "Read a file",
        vec![ArgDef::new("path", "File path", ArgKind::String, true)],
    ));
    let call = ToolCall::new("read_file")
        .with_arg("path", ToolValue::String("src/main.rs".into()))
        .with_id("c1");
    let def = reg.get("read_file").ok_or("missing tool def")?;
    def.validate_call(&call).map_err(|e| e.to_string())?;
    // round-trip style checks
    if call.name != "read_file" {
        return Err("name mismatch".into());
    }
    if call.call_id.as_deref() != Some("c1") {
        return Err("id mismatch".into());
    }
    let v = call.arguments.get("path").ok_or("missing arg")?;
    if v.as_str() != Some("src/main.rs") {
        return Err("arg mismatch".into());
    }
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

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_model::train_from_text;
    use llm_model::make_next_token_pairs;

    #[test]
    fn perplexity_and_accuracy_eval() {
        let code = "fn add(a: i32, b: i32) -> i32 { a + b }\n";
        let mut corpus = String::new();
        for _ in 0..60 {
            corpus.push_str(code);
        }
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
        for _ in 0..60 {
            corpus.push_str(code);
        }
        let (model, tok, _log) = train_from_text(&corpus, 20, 16, 60, 16, 0.05);
        let cases = default_code_eval_cases();
        let results = evaluate_code_generation(&model, &tok, &cases, 20);
        assert_eq!(results.len(), cases.len());
        assert!(results.iter().all(|r| !r.output.is_empty()));

        validate_tool_call_format().unwrap();
        assert!(generation_stability_check());
    }

    #[test]
    fn default_code_eval_cases_cover_multiple_languages() {
        let cases = default_code_eval_cases();
        assert!(!cases.is_empty());
        let languages: std::collections::HashSet<&str> = cases
            .iter()
            .map(|c| c.language.as_str())
            .collect();
        assert!(languages.contains("rust"));
        assert!(languages.contains("python"));
        assert!(languages.contains("javascript"));
        assert!(languages.contains("generic"));
    }

    #[test]
    fn code_benchmark_summary_aggregates_correctly() {
        let results = vec![
            CodeEvalResult {
                name: "a".into(),
                language: "rust".into(),
                passed: true,
                output: "fn add".into(),
                matched: 2,
                total: 2,
                forbidden_found: 0,
            },
            CodeEvalResult {
                name: "b".into(),
                language: "python".into(),
                passed: false,
                output: "def x".into(),
                matched: 1,
                total: 2,
                forbidden_found: 0,
            },
        ];
        let summary = summarize_code_eval(&results);
        assert_eq!(summary.total_cases, 2);
        assert_eq!(summary.passed_cases, 1);
        assert_eq!(summary.failed_cases, 1);
        assert!((summary.pass_rate - 0.5).abs() < 1e-6);
    }

    #[test]
    fn run_code_benchmark_produces_summary() {
        let code = "fn add(a: i32, b: i32) -> i32 { a + b }\n";
        let summary = run_code_benchmark(code, 20, 16, 30, 20);
        assert!(summary.total_cases > 0);
        assert!(summary.pass_rate >= 0.0 && summary.pass_rate <= 1.0);
        assert!(summary.avg_keyword_match >= 0.0 && summary.avg_keyword_match <= 1.0);
    }
}
