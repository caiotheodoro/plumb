# Payforge — Decision Log

Append entries as decisions are made. Contract defaults are fixed; revise
only with measured evidence.

## Format

```
## YYYY-MM-DD — <study id> — <title>
- Decision: ...
- Rationale: ...
- Evidence: ...
- Alternatives rejected: ...
```

## 2026-08-17 — P0 — Base model + cloud
- Decision: Qwen3.8-27B (Apache-2.0, VL) QLoRA 4-bit on Modal L4 (primary)
  with GCP your-gcp-project spot fallback.
- Rationale: shared stack across the four repos; pay apps are scanned PDFs —
  multimodal is native.
- Evidence: HF card; Modal token verified; GCP Compute API enabled.

## 2026-08-17 — P0 — Oracle: recompute-everything design
- Decision: oracle recomputes every SOV line and G702 summary field from the
  structured data; generator builds a valid app and injects exceptions, then
  recomputes dependent G702 fields in a fixed order so only the intended
  exception fires (self-check gate).
- Rationale: cascading G702 dependencies (retainage/due derive from
  completed+stored) made naive injection fire multiple rules; the fixed
  recompute order makes 100% oracle agreement structural.
- Evidence: forge tests (5 green; every exception type reachable).
