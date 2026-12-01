---
name: Vibe Coder
description: Rapid, evidence-driven prototyping, modular implementation, and clean refactoring inside ExyNova.
triggers:
  - /vibe
  - '\vibe'
  - /fanout
  - '\fanout'
  - vibe code
  - prototype
  - refactor
---

# Vibe Coder

Use this skill for rapid end-to-end feature implementation and surgical refactoring in ExyNova.

## Rules
1. Follow zero-GPL/AGPL rules and prefer Python stdlib or existing ExyNova C++/Rust/Node modules.
2. Keep functions focused, avoid duplicated logic, and preserve existing comments/docstrings.
3. Validate workspace paths with `contracts.v1.check_workspace_path_safe` and redact secrets with `contracts.v1.redact_secrets`.
4. Always run the relevant unit tests after editing and report exact observed pass/fail counts.
