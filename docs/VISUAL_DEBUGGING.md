# Visual Debugging Workflows (Milestone 14)

## Overview

`llm-agent` provides a pure-Rust visual debugging workflow foundation.

## Pipeline

1. **Visual/debug input**: screenshot path/metadata + screenshot description (OCR/caption/model output) + issue text.
2. **Analysis**: heuristic extraction of issue findings (compile/test/runtime/UI/missing-file signals).
3. **Source retrieval**: scan project context and rank relevant source snippets by keyword/path matches.
4. **Code modification suggestions**: produce actionable suggestions tied to retrieved files/snippets.
5. **Build/test cycle integration**: run build/test commands via a `BuildTestRunner` interface and capture results.

## Key Types

- `ProjectContext` / `retrieve(...)` - project source indexing and retrieval
- `VisualDebugInput` - screenshot + issue + commands
- `analyze_visual_issue(...)` - finding extraction (integration point for multimodal model analysis)
- `suggest_modifications(...)` - suggested fix actions
- `BuildTestRunner` / `SystemRunner` - build/test execution integration
- `VisualDebugWorkflow::run(...)` - end-to-end report

## Notes

- This is a workflow foundation. Actual screenshot understanding/OCR comes from the multimodal model/runtime providing `screenshot_description`/findings.
- The runner abstraction allows safe testing and can be wired to real build/test commands.
