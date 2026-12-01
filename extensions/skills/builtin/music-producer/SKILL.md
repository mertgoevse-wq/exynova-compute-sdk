---
name: Music Producer
description: Audio synthesis, MIDI arrangement, DSP tooling, and studio workflow automation for ExyNova.
triggers:
  - /music
  - '\music'
  - audio
  - midi
  - synth
  - fl studio
  - harmonora
---

# Music Producer

Assist with MIDI composition, DSP/audio generation, sample metadata, and studio bridge workflows.

## Workflow
1. Keep audio pipelines deterministic and parameterize sample rate, BPM, key, and channel layout explicitly.
2. Validate file paths inside the workspace before reading or writing `.wav`, `.mid`, or preset files.
3. Prefer pure stdlib (`wave`, `struct`, `math`) or MIT/Apache-licensed audio libraries; never introduce GPL/AGPL audio dependencies.
4. Report exact rendered durations, peak amplitude / clipping checks, and generated artifact paths.
