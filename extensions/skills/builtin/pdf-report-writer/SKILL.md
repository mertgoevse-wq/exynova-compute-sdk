---
name: PDF Report Writer
description: Generate clean, reproducible technical, audit, and hardware benchmark reports in Markdown and PDF.
triggers:
  - /pdf
  - '\pdf'
  - pdf report
  - benchmark report
  - technical report
---

# PDF Report Writer

Produce clear, verifiable engineering and benchmark reports grounded strictly in observed artifacts.

## Workflow
1. Pull metrics only from verified session logs, `.exynova/benchmarks/*.json`, or `MemoryStore` `evidence` / `hardware` tiers.
2. Cite exact file paths, timestamps, device models, and error/fallback statuses in tables.
3. Redact any credentials or tokens via `contracts.v1.redact_secrets` before rendering output documents.
4. Write output reports strictly inside the workspace and verify file creation and byte size.
