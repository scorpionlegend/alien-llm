// llm-agent crate - Visual debugging workflow (Milestone 14)
// Multimodal debugging pipeline, source retrieval, code modification suggestions, build/test cycle integration.

use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct SourceFile {
    pub path: PathBuf,
    pub content: String,
}

#[derive(Clone, Debug, Default)]
pub struct ProjectContext {
    pub files: Vec<SourceFile>,
}

impl ProjectContext {
    pub fn new() -> Self { Self { files: Vec::new() } }

    /// Load project source files (simple recursive scan, filtered by extensions).
    pub fn load_from_root(root: &Path, exts: &[&str], max_bytes: usize) -> std::io::Result<Self> {
        let mut ctx = Self::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let entries = match fs::read_dir(&dir) {
                Ok(e) => e,
                Err(_) => continue,
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if name == ".git" || name == "target" || name == "node_modules" { continue; }
                    stack.push(path);
                } else if path.is_file() {
                    let ok_ext = path.extension().and_then(|s| s.to_str()).map(|e| exts.iter().any(|x| x.eq_ignore_ascii_case(e))).unwrap_or(false);
                    if !ok_ext { continue; }
                    if let Ok(meta) = entry.metadata() {
                        if meta.len() as usize > max_bytes { continue; }
                    }
                    if let Ok(content) = fs::read_to_string(&path) {
                        ctx.files.push(SourceFile { path, content });
                    }
                }
            }
        }
        ctx.files.sort_by(|a,b| a.path.cmp(&b.path));
        Ok(ctx)
    }

    /// Retrieve relevant source snippets by keywords.
    pub fn retrieve(&self, query: &str, max_results: usize) -> Vec<SourceSnippet> {
        let keywords: Vec<String> = query
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|s| s.len() >= 3)
            .map(|s| s.to_lowercase())
            .collect();
        let mut scored: Vec<(i32, SourceSnippet)> = Vec::new();
        for f in &self.files {
            let lower = f.content.to_lowercase();
            let mut score = 0i32;
            for kw in &keywords {
                if lower.contains(kw) { score += 2; }
                if f.path.to_string_lossy().to_lowercase().contains(kw) { score += 3; }
            }
            if score > 0 {
                let snippet = best_snippet(&f.content, &keywords, 6);
                scored.push((score, SourceSnippet { path: f.path.clone(), score, snippet }));
            }
        }
        scored.sort_by(|a,b| b.0.cmp(&a.0).then_with(|| a.1.path.cmp(&b.1.path)));
        scored.into_iter().take(max_results).map(|(_,s)| s).collect()
    }
}

#[derive(Clone, Debug)]
pub struct SourceSnippet {
    pub path: PathBuf,
    pub score: i32,
    pub snippet: String,
}

fn best_snippet(content: &str, keywords: &[String], context_lines: usize) -> String {
    let lines: Vec<&str> = content.lines().collect();
    let mut best_idx = 0usize;
    let mut best_score = -1i32;
    for (i, line) in lines.iter().enumerate() {
        let l = line.to_lowercase();
        let mut s = 0i32;
        for kw in keywords { if l.contains(kw) { s += 1; } }
        if s > best_score { best_score = s; best_idx = i; }
    }
    let start = best_idx.saturating_sub(context_lines);
    let end = (best_idx + context_lines + 1).min(lines.len());
    lines[start..end].join("\n")
}

/// Input for a visual debugging session.
#[derive(Clone, Debug)]
pub struct VisualDebugInput {
    pub screenshot_path: Option<PathBuf>,
    pub screenshot_description: String, // OCR/caption/observations (provided by multimodal model or user)
    pub issue_text: String,
    pub build_command: Option<String>,
    pub test_command: Option<String>,
}

#[derive(Clone, Debug)]
pub struct VisualFinding {
    pub kind: String,
    pub detail: String,
    pub confidence: f32,
}

/// Heuristic visual/text analysis (integration point for multimodal model output).
pub fn analyze_visual_issue(input: &VisualDebugInput) -> Vec<VisualFinding> {
    let mut findings = Vec::new();
    let text = format!("{}\n{}", input.screenshot_description, input.issue_text).to_lowercase();

    let patterns = [
        ("compile_error", vec!["error[", "cannot find", "unresolved", "expected", "mismatched"], 0.8f32),
        ("test_failure", vec!["test result: failed", "assertion", "panicked", "failed"], 0.75f32),
        ("runtime_error", vec!["exception", "traceback", "panic", "stack trace", "null"], 0.7f32),
        ("ui_layout", vec!["overlap", "misaligned", "offscreen", "layout", "css"], 0.6f32),
        ("missing_file", vec!["no such file", "not found", "missing"], 0.7f32),
    ];
    for (kind, keys, conf) in patterns {
        let hits: Vec<&str> = keys.iter().copied().filter(|k| text.contains(k)).collect();
        if !hits.is_empty() {
            findings.push(VisualFinding {
                kind: kind.to_string(),
                detail: format!("matched: {}", hits.join(", ")),
                confidence: conf,
            });
        }
    }
    if findings.is_empty() {
        findings.push(VisualFinding {
            kind: "general".to_string(),
            detail: "No specific pattern matched; manual inspection suggested.".to_string(),
            confidence: 0.3,
        });
    }
    findings
}

#[derive(Clone, Debug)]
pub struct CodeSuggestion {
    pub path: PathBuf,
    pub reason: String,
    pub suggested_change: String,
}

/// Generate code modification suggestions from findings + retrieved source.
pub fn suggest_modifications(findings: &[VisualFinding], snippets: &[SourceSnippet], issue_text: &str) -> Vec<CodeSuggestion> {
    let mut suggestions = Vec::new();
    for snip in snippets.iter().take(3) {
        let mut reason_parts = Vec::new();
        for f in findings {
            reason_parts.push(format!("{} ({:.0}%)", f.kind, f.confidence * 100.0));
        }
        let reason = if reason_parts.is_empty() {
            "Relevant to reported issue".to_string()
        } else {
            format!("Relevant to issue ({}).", reason_parts.join(", "))
        };
        let suggested_change = format!(
            "Review `{}` around the matched context. Issue: {}. Suggested action: inspect the snippet, apply minimal fix, then rerun build/tests.",
            snip.path.display(),
            issue_text.trim()
        );
        suggestions.push(CodeSuggestion { path: snip.path.clone(), reason, suggested_change });
    }
    if suggestions.is_empty() {
        suggestions.push(CodeSuggestion {
            path: PathBuf::from("<unknown>"),
            reason: "No source context matched".to_string(),
            suggested_change: "Provide more specific file/symbol names or error text from the screenshot.".to_string(),
        });
    }
    suggestions
}

#[derive(Clone, Debug)]
pub struct CommandResult {
    pub command: String,
    pub success: bool,
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
}

pub trait BuildTestRunner {
    fn run(&mut self, command: &str, workdir: &Path) -> CommandResult;
}

/// Default runner using system shell.
pub struct SystemRunner;

impl BuildTestRunner for SystemRunner {
    fn run(&mut self, command: &str, workdir: &Path) -> CommandResult {
        #[cfg(windows)]
        let output = std::process::Command::new("powershell")
            .arg("-NoProfile").arg("-Command").arg(command)
            .current_dir(workdir)
            .output();
        #[cfg(not(windows))]
        let output = std::process::Command::new("sh")
            .arg("-lc").arg(command)
            .current_dir(workdir)
            .output();

        match output {
            Ok(o) => CommandResult {
                command: command.to_string(),
                success: o.status.success(),
                exit_code: o.status.code().unwrap_or(-1),
                stdout: String::from_utf8_lossy(&o.stdout).to_string(),
                stderr: String::from_utf8_lossy(&o.stderr).to_string(),
            },
            Err(e) => CommandResult {
                command: command.to_string(),
                success: false,
                exit_code: -1,
                stdout: String::new(),
                stderr: e.to_string(),
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct DebugReport {
    pub findings: Vec<VisualFinding>,
    pub retrieved: Vec<SourceSnippet>,
    pub suggestions: Vec<CodeSuggestion>,
    pub build: Option<CommandResult>,
    pub test: Option<CommandResult>,
}

pub struct VisualDebugWorkflow;

impl VisualDebugWorkflow {
    /// Run the end-to-end debugging pipeline.
    pub fn run<R: BuildTestRunner>(
        input: &VisualDebugInput,
        context: &ProjectContext,
        runner: &mut R,
        workdir: &Path,
    ) -> DebugReport {
        let findings = analyze_visual_issue(input);
        let query = format!("{} {}", input.issue_text, input.screenshot_description);
        let retrieved = context.retrieve(&query, 5);
        let suggestions = suggest_modifications(&findings, &retrieved, &input.issue_text);

        let build = input.build_command.as_ref().map(|cmd| runner.run(cmd, workdir));
        let test = input.test_command.as_ref().map(|cmd| runner.run(cmd, workdir));

        DebugReport { findings, retrieved, suggestions, build, test }
    }
}

pub fn version() -> &'static str { env!("CARGO_PKG_VERSION") }

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct MockRunner {
        build_ok: bool,
        test_ok: bool,
    }
    impl BuildTestRunner for MockRunner {
        fn run(&mut self, command: &str, _workdir: &Path) -> CommandResult {
            let is_test = command.to_lowercase().contains("test");
            let ok = if is_test { self.test_ok } else { self.build_ok };
            CommandResult {
                command: command.to_string(),
                success: ok,
                exit_code: if ok { 0 } else { 1 },
                stdout: if ok { "ok".into() } else { String::new() },
                stderr: if ok { String::new() } else { "failed".into() },
            }
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let p = std::env::temp_dir().join(format!("alien_llm_agent_{name}_{nanos}"));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn retrieves_source_and_suggests_fix() {
        let root = temp_dir("ctx");
        let src = root.join("src");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("main.rs"), "fn main() {\n    println!(\"hello\");\n}\n").unwrap();
        fs::write(src.join("lib.rs"), "pub fn add(a: i32, b: i32) -> i32 { a + b }\n").unwrap();
        let ctx = ProjectContext::load_from_root(&root, &["rs"], 1024 * 1024).unwrap();
        let hits = ctx.retrieve("add function", 3);
        assert!(!hits.is_empty());
        assert!(hits.iter().any(|h| h.path.to_string_lossy().contains("lib.rs")));

        let input = VisualDebugInput {
            screenshot_path: None,
            screenshot_description: "Screenshot shows compiler error[E0308]: mismatched types in add function".into(),
            issue_text: "add function returns wrong type".into(),
            build_command: Some("cargo build".into()),
            test_command: Some("cargo test".into()),
        };
        let mut runner = MockRunner { build_ok: true, test_ok: false };
        let report = VisualDebugWorkflow::run(&input, &ctx, &mut runner, &root);
        assert!(!report.findings.is_empty());
        assert!(!report.retrieved.is_empty());
        assert!(!report.suggestions.is_empty());
        assert!(report.build.as_ref().unwrap().success);
        assert!(!report.test.as_ref().unwrap().success);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn analyzes_visual_error_patterns() {
        let input = VisualDebugInput {
            screenshot_path: Some(PathBuf::from("shot.png")),
            screenshot_description: "stack trace shows panic at line 42".into(),
            issue_text: "app crashes".into(),
            build_command: None,
            test_command: None,
        };
        let findings = analyze_visual_issue(&input);
        assert!(findings.iter().any(|f| f.kind == "runtime_error"));
    }
}
