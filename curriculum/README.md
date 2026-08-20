# Curriculum — Ornith-1.5 curriculum engine (pilot)

The Ornith-1.5 self-improvement loop, applied to AIA G702/G703 pay-application
training data. A proposer (Ornith-1.5) proposes a **parameter vector** — the
injection set, difficulty, SOV shape, state, and an optional scaffold hint —
which `plumb_forge.generate` renders into an oracle-gated `Task`. Curriculum
selection uses the blog's multiplicative task reward

```
R_task = V(q,s) × D(q,s,τ) × N(q)
```

mapped 1:1 onto existing plumb assets:

| Ornith-1.5 reward | plumb asset |
|---|---|
| V validity / verifiability | `plumb_forge.verify.oracle_gate` (hard gate) |
| D frontier difficulty (p\*=0.2) | `exp(-(p−0.2)²/2σ²)` over policy rollouts |
| N novelty vs buffer | `1 − max(type_sim, MinHash content_sim)` vs task buffer |

## Why a parameter vector, not raw numbers

A 9B model is a weak arithmetic generator. The proposer therefore chooses
*curriculum knobs* (injection set, difficulty, shape, state) and the seeded
generator renders a concrete, always-valid pay application. This is the same
split Ornith-1.5 uses internally ("propose task type + difficulty, then
scaffold + rollout"), and it keeps validity near-deterministic.

Difficulty is the single operative difficulty knob: the forge generator already
uses near-miss off-by-one-cent deltas and extra decoy lines at `difficulty ≥ 0.6`.
There is no separate "delta mode" knob.

## Backends (pluggable)

- `mock` — deterministic uniform sampler: the **no-LLM baseline / ablation**.
  Mirrors the seeded generator's own parameter distribution, so its P0 numbers
  ARE the baseline the LLM proposer must beat.
- `ollama` — local Ollama server (Qwen-family chat template pinned; thinking
  disabled: qwen3-family thinking otherwise eats the token budget and returns
  empty content — measured). Also serves the real Ornith-1.5-9B GGUF on a
  16GB Mac: `Ornith-1.5-9B-Q4_K_M.gguf` (~5.4GB) fits where the bf16 MLX
  (~18GB) cannot.
- `mlx` — `mlx_lm` + `ornith-ai/Ornith-1.5-9B-MLX` from Hugging Face. Apple
  Silicon only, and the bf16 MLX needs >16GB RAM (OOM on this machine).
- `http` — any OpenAI-compatible `/v1/chat/completions` endpoint (vLLM,
  SGLang, Ollama's OpenAI shim). This is the EC2 serve path: `cloud/aws_serve.sh`
  launches an SSM-managed g6.xlarge serving Ornith-1.5-9B on :8000, accessed
  locally through an SSM port-forward tunnel (no public exposure).

## Run

```sh
uv sync --extra dev
uv run python -m plumb_curriculum.cli propose --backend mock   --n 40   # offline baseline
uv run python -m plumb_curriculum.cli propose --backend ollama --n 10   # local (stand-in or GGUF)
uv run python -m plumb_curriculum.cli propose --backend mlx    --n 10   # local (Ornith-1.5-9B-MLX, >16GB)
uv run python -m plumb_curriculum.cli propose --backend http --base-url http://localhost:8000/v1 --model ornith-9b --n 10  # EC2
uv run python -m plumb_curriculum.cli report  --in-file data/curriculum.jsonl
uv run python -m plumb_curriculum.cli sweep   --rounds 3 --n 20 --backend mock  # loop skeleton
uv run python -m pytest -q
```

## P0 spike results (2026-08-20)

| proposer | n | valid | frontier-hit(≥0.7) | novelty-pass(≥0.5) | mean reward |
|---|---|---|---|---|---|
| mock (uniform baseline) | 60 | 1.000 | 0.217 | 0.200 | 0.123 |
| ollama qwen3:8b (stand-in) | 10 | 1.000 | 0.900 | 0.900 | 0.494 |

The live stand-in (Qwen-derived, same lineage as Ornith-1.5-9B) proposes
difficulty 0.60–0.85 with D 0.93–0.97 across 9/9 exception classes and
CA/TX/WA states, with coherent rationales + scaffolds — and visibly drifts into
repetition late-run (novelty → 0.51), exactly the redundancy the N term and
proposer GRPO are designed to suppress.

**GO**: the V·D·N reward is discriminative and the LLM proposer beats the
uniform baseline on the metrics that matter for curriculum quality.

## Next steps

1. Run the real `ornith-ai/Ornith-1.5-9B-MLX` proposer (`--backend mlx`) and
   confirm the stand-in numbers transfer.
2. Escalate to `35B-A3B` for proposer quality if the 9B validity rate is too
   low to sustain a curriculum.
3. P1: GRPO the proposer on R_task (reuse the `model` reward-bridge patterns)
   and measure curriculum-quality lift over the prompt-only proposer.
4. P2: feed accepted curriculum tasks through the existing SFT → RLVR pipeline;
   compare hand-seeded (seed 7) vs Ornith-proposed vs blended on the held-out
   seed-777 benchmark with the standard contamination protocol.
5. P3: study + publication under the hf-publication-specs methodology
   (bootstrap CIs, trivial-policy baselines, MinHash contamination audit).
