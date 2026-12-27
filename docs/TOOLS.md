# Tools & Structured Tool Calling (llm-tools)

## Overview

`llm-tools` provides a pure-Rust structured tool-calling protocol:

- Tool definitions (name, description, args schema)
- Tool call / tool result protocol messages
- Permission system (allow/deny/ask, per-tool rules)
- Execution interface (separate runtime)
- Validation and error reporting

## Core Types

- `ToolDef` / `ArgDef` / `ArgKind` — schema for tools
- `ToolCall` — model-requested call (`name`, `arguments`, optional `call_id`)
- `ToolResult` — runtime result (`ok`, `content`, `error`)
- `PermissionPolicy` — default + per-tool allow/deny/ask
- `ToolRuntime` trait — implemented by the external runtime (separate from model)
- `ToolRegistry` — registers tools and dispatches calls

## Dispatch Flow

1. Registry looks up tool definition
2. Arguments are validated against schema
3. Permission policy is checked
4. Runtime executes the call
5. Structured `ToolResult` is returned (success or error)

## Security

The model does not execute tools directly. Tool execution is delegated to a runtime behind a permission policy. Destructive or unknown tools can be denied or gated with `Ask`.
