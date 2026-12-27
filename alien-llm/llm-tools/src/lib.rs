// llm-tools crate - Pure Rust tool-calling protocol
// Tool definitions, structured args schema, permission system, execution interface, result reporting.

use std::collections::BTreeMap;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum ArgKind {
    String,
    Number,
    Boolean,
    Object,
    Array,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArgDef {
    pub name: String,
    pub description: String,
    pub kind: ArgKind,
    pub required: bool,
}

impl ArgDef {
    pub fn new(name: impl Into<String>, description: impl Into<String>, kind: ArgKind, required: bool) -> Self {
        Self { name: name.into(), description: description.into(), kind, required }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub args: Vec<ArgDef>,
}

impl ToolDef {
    pub fn new(name: impl Into<String>, description: impl Into<String>, args: Vec<ArgDef>) -> Self {
        Self { name: name.into(), description: description.into(), args }
    }

    pub fn validate_call(&self, call: &ToolCall) -> Result<(), ToolError> {
        if call.name != self.name {
            return Err(ToolError::InvalidCall(format!("tool name mismatch: expected {}, got {}", self.name, call.name)));
        }
        for arg in &self.args {
            if arg.required && !call.arguments.contains_key(&arg.name) {
                return Err(ToolError::InvalidCall(format!("missing required arg '{}'", arg.name)));
            }
            if let Some(val) = call.arguments.get(&arg.name) {
                if !val.matches_kind(&arg.kind) {
                    return Err(ToolError::InvalidCall(format!("arg '{}' has wrong type", arg.name)));
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ToolValue {
    String(String),
    Number(f64),
    Bool(bool),
    Null,
    Object(BTreeMap<String, ToolValue>),
    Array(Vec<ToolValue>),
}

impl ToolValue {
    pub fn matches_kind(&self, kind: &ArgKind) -> bool {
        matches!((self, kind),
            (ToolValue::String(_), ArgKind::String) |
            (ToolValue::Number(_), ArgKind::Number) |
            (ToolValue::Bool(_), ArgKind::Boolean) |
            (ToolValue::Object(_), ArgKind::Object) |
            (ToolValue::Array(_), ArgKind::Array)
        )
    }

    pub fn as_str(&self) -> Option<&str> {
        match self { ToolValue::String(s) => Some(s), _ => None }
    }
}

impl fmt::Display for ToolValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ToolValue::String(s) => write!(f, "\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"")),
            ToolValue::Number(n) => write!(f, "{}", n),
            ToolValue::Bool(b) => write!(f, "{}", b),
            ToolValue::Null => write!(f, "null"),
            ToolValue::Object(map) => {
                write!(f, "{{")?;
                for (i, (k,v)) in map.iter().enumerate() {
                    if i>0 { write!(f, ", ")?; }
                    write!(f, "\"{}\": {}", k, v)?;
                }
                write!(f, "}}")
            }
            ToolValue::Array(arr) => {
                write!(f, "[")?;
                for (i,v) in arr.iter().enumerate() {
                    if i>0 { write!(f, ", ")?; }
                    write!(f, "{}", v)?;
                }
                write!(f, "]")
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: BTreeMap<String, ToolValue>,
    pub call_id: Option<String>,
}

impl ToolCall {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into(), arguments: BTreeMap::new(), call_id: None }
    }
    pub fn with_arg(mut self, key: impl Into<String>, value: ToolValue) -> Self {
        self.arguments.insert(key.into(), value);
        self
    }
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.call_id = Some(id.into());
        self
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolResult {
    pub name: String,
    pub call_id: Option<String>,
    pub ok: bool,
    pub content: String,
    pub error: Option<String>,
}

impl ToolResult {
    pub fn success(name: impl Into<String>, call_id: Option<String>, content: impl Into<String>) -> Self {
        Self { name: name.into(), call_id, ok: true, content: content.into(), error: None }
    }
    pub fn failure(name: impl Into<String>, call_id: Option<String>, error: impl Into<String>) -> Self {
        let err = error.into();
        Self { name: name.into(), call_id, ok: false, content: String::new(), error: Some(err) }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ToolError {
    NotFound(String),
    PermissionDenied(String),
    InvalidCall(String),
    ExecutionFailed(String),
}

impl fmt::Display for ToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ToolError::NotFound(s) => write!(f, "tool not found: {s}"),
            ToolError::PermissionDenied(s) => write!(f, "permission denied: {s}"),
            ToolError::InvalidCall(s) => write!(f, "invalid tool call: {s}"),
            ToolError::ExecutionFailed(s) => write!(f, "tool execution failed: {s}"),
        }
    }
}

impl std::error::Error for ToolError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Permission {
    Allow,
    Deny,
    Ask,
}

#[derive(Clone, Debug)]
pub struct PermissionPolicy {
    default: Permission,
    rules: BTreeMap<String, Permission>,
}

impl PermissionPolicy {
    pub fn new(default: Permission) -> Self {
        Self { default, rules: BTreeMap::new() }
    }
    pub fn allow(mut self, tool: impl Into<String>) -> Self { self.rules.insert(tool.into(), Permission::Allow); self }
    pub fn deny(mut self, tool: impl Into<String>) -> Self { self.rules.insert(tool.into(), Permission::Deny); self }
    pub fn ask(mut self, tool: impl Into<String>) -> Self { self.rules.insert(tool.into(), Permission::Ask); self }
    pub fn check(&self, tool: &str) -> Permission {
        self.rules.get(tool).copied().unwrap_or(self.default)
    }
}

/// Execution interface (separate runtime). Implement this outside the model.
pub trait ToolRuntime {
    fn execute(&mut self, call: &ToolCall) -> Result<String, String>;
}

#[derive(Clone, Debug, Default)]
pub struct ToolRegistry {
    defs: BTreeMap<String, ToolDef>,
}

impl ToolRegistry {
    pub fn new() -> Self { Self { defs: BTreeMap::new() } }
    pub fn register(&mut self, def: ToolDef) { self.defs.insert(def.name.clone(), def); }
    pub fn get(&self, name: &str) -> Option<&ToolDef> { self.defs.get(name) }
    pub fn list(&self) -> Vec<&ToolDef> { self.defs.values().collect() }

    /// Validate, check permissions, and execute a tool call via runtime.
    pub fn dispatch<R: ToolRuntime>(&self, call: &ToolCall, policy: &PermissionPolicy, runtime: &mut R) -> ToolResult {
        let def = match self.defs.get(&call.name) {
            Some(d) => d,
            None => return ToolResult::failure(&call.name, call.call_id.clone(), ToolError::NotFound(call.name.clone()).to_string()),
        };
        if let Err(e) = def.validate_call(call) {
            return ToolResult::failure(&call.name, call.call_id.clone(), e.to_string());
        }
        match policy.check(&call.name) {
            Permission::Allow => {}
            Permission::Deny => return ToolResult::failure(&call.name, call.call_id.clone(), ToolError::PermissionDenied(call.name.clone()).to_string()),
            Permission::Ask => return ToolResult::failure(&call.name, call.call_id.clone(), ToolError::PermissionDenied(format!("{} (requires confirmation)", call.name)).to_string()),
        }
        match runtime.execute(call) {
            Ok(content) => ToolResult::success(&call.name, call.call_id.clone(), content),
            Err(err) => ToolResult::failure(&call.name, call.call_id.clone(), ToolError::ExecutionFailed(err).to_string()),
        }
    }
}

/// A simple structured protocol message for model<->runtime communication.
#[derive(Clone, Debug, PartialEq)]
pub enum ToolProtocolMessage {
    ToolCall(ToolCall),
    ToolResult(ToolResult),
}

pub fn version() -> &'static str { env!("CARGO_PKG_VERSION") }

#[cfg(test)]
mod tests {
    use super::*;

    struct EchoRuntime;
    impl ToolRuntime for EchoRuntime {
        fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
            match call.name.as_str() {
                "echo" => Ok(call.arguments.get("text").and_then(|v| v.as_str()).unwrap_or("").to_string()),
                "fail" => Err("boom".to_string()),
                _ => Err("unknown".to_string()),
            }
        }
    }

    fn sample_registry() -> ToolRegistry {
        let mut reg = ToolRegistry::new();
        reg.register(ToolDef::new("echo", "Echo text", vec![
            ArgDef::new("text", "Text to echo", ArgKind::String, true),
        ]));
        reg.register(ToolDef::new("fail", "Always fails", vec![]));
        reg
    }

    #[test]
    fn tool_call_round_trip_success() {
        let reg = sample_registry();
        let policy = PermissionPolicy::new(Permission::Deny).allow("echo");
        let mut rt = EchoRuntime;
        let call = ToolCall::new("echo").with_arg("text", ToolValue::String("hello".into())).with_id("c1");
        let res = reg.dispatch(&call, &policy, &mut rt);
        assert!(res.ok);
        assert_eq!(res.content, "hello");
        assert_eq!(res.call_id.as_deref(), Some("c1"));
    }

    #[test]
    fn permission_denied() {
        let reg = sample_registry();
        let policy = PermissionPolicy::new(Permission::Deny);
        let mut rt = EchoRuntime;
        let call = ToolCall::new("echo").with_arg("text", ToolValue::String("hi".into()));
        let res = reg.dispatch(&call, &policy, &mut rt);
        assert!(!res.ok);
        assert!(res.error.unwrap().contains("permission denied"));
    }

    #[test]
    fn invalid_call_missing_arg() {
        let reg = sample_registry();
        let policy = PermissionPolicy::new(Permission::Allow);
        let mut rt = EchoRuntime;
        let call = ToolCall::new("echo");
        let res = reg.dispatch(&call, &policy, &mut rt);
        assert!(!res.ok);
        assert!(res.error.unwrap().contains("missing required arg"));
    }

    #[test]
    fn execution_error_reported() {
        let reg = sample_registry();
        let policy = PermissionPolicy::new(Permission::Allow);
        let mut rt = EchoRuntime;
        let call = ToolCall::new("fail");
        let res = reg.dispatch(&call, &policy, &mut rt);
        assert!(!res.ok);
        assert!(res.error.unwrap().contains("execution failed"));
    }
}
