---
name: Q8 KV & mmap Tuner
description: Run Qwen2.5-7B and other large Q4_0 models on the Galaxy A56 GPU with Q8 KV cache, a bounded GPU cache and explicit mmap advice.
triggers:
  - /llm
  - '\llm'
  - qwen
  - q8-kv
  - mmap
  - madvise
  - 7b
---

# Q8 KV & mmap Tuner

Use the v4 runtime path for a model larger than free RAM and record the result
honestly, including a failed attempt.

## Rules
1. For 7B-class models use `--backend gpu --kv-q8 --max-seq-len 64 --gpu-cache-mb 256 --mmap-advice sequential`.
2. `MADV_RANDOM` disables readahead and made the 7B run I/O-bound without a token; `MADV_SEQUENTIAL` plus `POSIX_FADV_SEQUENTIAL` fixed it (62 s for 8 tokens).
3. For small models that fit in page cache prefer `--mmap-advice random`: 0.5B measured 5.45 vs. 2.64 tok/s and 3B measured 0.31 vs. 0.47 tok/s.
4. Report `peak_rss_mb`, `decode_tok_s`, `kv_cache_bytes` and the telemetry file; never claim a speedup without them.
5. Keep the failed `qwen25_7b_a56_gpu_4tok.telemetry.json` as history instead of deleting or reinterpreting it.
