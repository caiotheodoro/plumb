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

| proposer | host | n | valid | frontier-hit(≥0.7) | novelty-pass(≥0.5) | mean reward |
|---|---|---|---|---|---|---|
| mock (uniform baseline) | local | 60 | 1.000 | 0.217 | 0.200 | 0.123 |
| qwen3:8b (stand-in) | local ollama | 10 | 1.000 | 0.900 | 0.900 | 0.494 |
| **Ornith-1.5-9B bf16** | **Modal L4** | 10 | 1.000 | 0.500 | 0.400 | 0.253 |
| Ornith-1.5-9B Q4_K_M | local ollama (16GB) | 8 | 1.000 | 0.250 | 0.375 | 0.213 |

Findings:

- **The real Ornith-1.5-9B is a capable proposer**: 100% of its proposals parse
  and pass the oracle gate, and it proposes genuinely harder tasks the stand-in
  never attempted — two-injection combinations (`OVERPAYMENT+CO_EXCEEDED`,
  `DOUBLE_COUNT+WAIVER_MISSING`, `TOTAL_MISMATCH+RETAINAGE_ERROR`, …) with
  coherent scaffolds (checks that match the injected types) and
  mechanism-aware rationales.
- **Frontier targeting depends on the policy model used to estimate D.** The
  qwen3:8b stand-in looks "better" on the linear-policy metric only because
  that placeholder policy's frontier sits at difficulty 0.8 and the stand-in
  proposed d≈0.8. Ornith-1.5-9B pushes *harder* combinatorial tasks at
  d≈0.55–0.68, which the linear model scores as past the frontier. Real
  frontier difficulty needs the actual object-level policy (P2) — hence the
  two-tier design: coarse filter here, fine filter during RLVR.
- **Q4_K_M is good enough to run the real proposer on a 16GB Mac at zero
  cost** (valid 1.0, slightly below bf16 on the frontier metric). The bf16
  MLX variant (~18GB) does not fit 16GB; the GGUF does.

**GO**: the V·D·N reward is discriminative and the real Ornith-1.5-9B proposer
beats the uniform baseline on curriculum quality.

## Running the real Ornith-1.5-9B

- **Modal (bf16, best quality, ~$0.60/hr L4):**
  `modal run cloud/modal_curriculum.py --n 10` (model cached on the
  `plumb-ornith-models` Volume).
- **Local (Q4_K_M, free, fits 16GB):** the GGUF is in
  `/var/folders/…/T/opencode/ornith-gguf/Ornith-1.5-9B-Q4_K_M.gguf`; created as
  ollama model `ornith-9b-q4`; run with
  `propose --backend ollama --model ornith-9b-q4`.
- **EC2 (full precision, bigger models):** `cloud/aws_serve.sh` (quota-blocked
  today; needs a G/VT vCPU limit increase or terminating an idle instance).

## Next steps

1. P1: GRPO the proposer on R_task (reuse the `model` reward-bridge patterns)
   and measure curriculum-quality lift over the prompt-only proposer. The
   low-fidelity local Q4 path makes proposer-iteration cheap.
2. P2: feed accepted curriculum tasks through the existing SFT → RLVR pipeline;
   compare hand-seeded (seed 7) vs Ornith-proposed vs blended on the held-out
   seed-777 benchmark with the standard contamination protocol. (Frontier
   difficulty should be re-estimated with the real policy at this stage.)
3. P3: study + publication under the hf-publication-specs methodology
   (bootstrap CIs, trivial-policy baselines, MinHash contamination audit),
   including the "proposer frontier depends on the D policy" finding and the
   bf16-vs-Q4 proposer comparison.
