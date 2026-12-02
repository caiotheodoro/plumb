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

**Pilot only.** The V·D·N reward separates the mock from the model proposers
on these samples, but this is n=10 and n=8 proposals against n=60 mock, scored
with a placeholder difficulty policy. It was enough to proceed to Path A; it
is not a tested comparison against the uniform baseline.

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

## Path A — cheap curriculum head-to-head (text policy, MLX-LoRA on the M5)

The P2 head-to-head doesn't need the 27B for the *study* claim: a small **text**
object-level policy trained on the same three curricula (hand-seeded / Ornith /
blended), scored by the same oracle on the same seed-777 benchmark, isolates the
curriculum effect at ~zero cost. The 27B multimodal path (Path B) remains the
productization / real-scans follow-up.

- `textdata.py` — `render_text` (pay app -> structured text), `assistant_json`
  (camelCase verdict contract), `build_dataset` (mlx-lm `messages` format),
  `build_eval_records` (re-golds from the oracle and stamps
  `benchmark_version`; never copies stored `expected`).
- `evalrun.py` — model-free I/O for `scripts/mlx_eval_text.py`: refuses
  eval records or a resume artifact that are not the current benchmark
  version; stamps every scored row and the artifact.
- `scripts/mlx_train_text.py` — MLX-LoRA SFT (Qwen3-1.7B-4bit base; batch 1 +
  grad-checkpoint fit 16GB, peak ~3.3GB). 8 epochs each.
- `scripts/mlx_eval_text.py` — greedy generation on the benchmark, parsed via
  `plumb_model.schema.parse` -> `to_forge_verdict` -> forge `score_predictions`
  (the exact image-path scoring). **Must use the same SYSTEM_PROMPT_TEXT as
  training** — a shorter prompt collapses parse rate to 0.
- `scripts/compare_curricula.py` — head-to-head table from the eval artifacts.

Status: ornith adapter trained (val_loss 0.59); 20-task probe parse_rate 1.0,
HIGH-severity recall 1.0, sw-recall 0.33, precision 0.125 (over-flagging —
typical 1.7B). Base + ornith full-benchmark evals and handseeded/blended
trainings run in the background.

### Path A results (full 1000-task benchmark, same oracle + model, only curriculum varies)

| run | parse | sw-recall | HIGH-recall | precision | exact-match |
|---|---|---|---|---|---|
| base (untrained) | 0.127 | 0.020 | 0.034 | 0.118 | 0.000 |
| handseeded | 1.000 | 0.318 | 0.336 | 0.308 | 0.178 |
| ornith | 0.997 | 0.241 | 0.287 | 0.111 | 0.084 |
| **blended** | **1.000** | **0.334** | **0.365** | **0.374** | **0.228** |

- **Ornith-only underperforms hand-seeded** — replicates ReconForge B2: the
  Ornith curriculum is distribution-shifted vs the benchmark (difficulty 0.66
  vs 0.49, 0% easy, 60% two-injection, CA/TX-heavy, PASS-free), and the
  distribution-matched set generalizes better.
- **The blend has the highest point estimate on recall, precision and exact
  match; only precision and exact match separate from hand-seeded.** Paired
  over the same 1,000 tasks (`docs/PATH_A_PAIRED.json`, `make path-a`):
  precision and corrected-figure exact match rise with intervals excluding
  zero, severity-weighted recall and HIGH recall do not separate, and the
  blend's PASS/FLAG verdict accuracy is *lower* than hand-seeded's and lower
  than always answering FLAG. One training seed per arm, and the blend also
  has 58 more training tasks, so source and size are confounded. The numbers
  are in the generated Status block of the root `README.md`.
- **Implication for Ornith-style self-improvement:** the curriculum D term
  should target the deployment distribution (or blend), not an abstract
  "harder frontier" — a concrete, study-worthy finding.
- Full artifacts: `docs/PATH_A_RESULTS.json`; per-run evals in
  `curriculum/data/eval/eval-{run}.json` (gitignored); adapters in
  `curriculum/adapters/text-*`.

## P2 — Curriculum -> training sets (done) + head-to-head protocol (ready)

The accepted Ornith-proposed curriculum is exported to forge Task JSONL and
built into SFT shards, with a contamination audit vs the held-out seed-777
benchmark:

| curriculum | tasks | SFT shards | sha-verified | exact leak | MinHash near-dup(≥0.5) |
|---|---|---|---|---|---|
| hand-seeded (train.jsonl) | 223 | 1 | 223 | 0 | 0 |
| Ornith-proposed | 58 | 1 | 58 | 0 | 0 |
| blended | 281 | 2 | 281 | 0 | 0 |

- `cli grow` — grow the curriculum with a live proposer (default: local
  Ornith-1.5-9B Q4 via ollama; free). 48 Ornith tasks grown + 10 Modal bf16
  re-rendered = 58.
- `cli export` — assemble Ornith buffer + records into forge Task JSONL +
  contamination audit; refuses on any exact leak.

**Composition finding (P2):** the Ornith curriculum is distribution-shifted vs
the benchmark — mean difficulty 0.66 vs 0.49, 0% easy, 60% two-injection (vs
benchmark 24%), CA/TX-heavy and PASS-free. The hand-seeded set distribution-
matches the benchmark (the ReconForge B2 lesson). So the P2 head-to-head is a
genuine tension: *harder/more-combinatorial (Ornith) vs distribution-matched
(hand-seeded) vs blended* — same oracle, same seed-777 benchmark, same
contamination protocol.

**Head-to-head protocol (ready to run once GPU budget exists):**
```sh
# train one adapter per curriculum (Qwen3.8-27B-VL, A100, ~$1-2 each on Modal)
modal run cloud/modal_train.py --data curriculum/data/sft-ornith/train.jsonl --out /checkpoints/sft-ornith
modal run cloud/modal_train.py --data curriculum/data/sft-handseeded/... --out /checkpoints/sft-handseeded
modal run cloud/modal_train.py --data curriculum/data/sft-blended/...    --out /checkpoints/sft-blended
# eval each on the seed-777 benchmark
modal run cloud/modal_eval.py --adapter /checkpoints/sft-<x> --tasks forge/data/benchmark.jsonl
# + frontier re-estimation with the real policy (P2 requirement from P0 finding)
```

## P1 — Proposer GRPO (status: machinery done, training blocked upstream)

- `grpo.py` — group advantages + DAPO decoupled clip (eps_low 0.2 / eps_high
  1.0, methodology §3.2) + torch twin; `grpo_reward.py` — R_task reward wrapper
  for rollout scoring; `cloud/modal_proposer_grpo.py` — model-agnostic LoRA GRPO
  trainer (Modal) with base-vs-trained eval on the same seeds.
- **Real Ornith-1.5-9B base-eval (A100 bf16, GRPO protocol, seeds 20000+):**
  valid 1.000, frontier-hit 0.25, novelty-pass 0.375, mean reward 0.145.
- **Upstream blocker:** the qwen3_5 architecture (Ornith-1.5-9B and the whole
  Qwen3 family here) crashes in the with-grad loss forward —
  `Qwen3_5GatedDeltaNet` reshapes a 0-element tensor (batch 0). Generation +
  parsing + V·D·N reward all work; only training the proposer policy is broken
  in transformers 5.15.1. See docs/DECISIONS.md 2026-08-20 for the full repro
  and workaround attempts. Next: train the proposer on a non-qwen3_5 model, or
  upstream-fix, or go straight to P2 (feed the P0 accepted curriculum through
  the object-level RLVR path, which trains on Qwen3.8-27B-VL and is unaffected).

## Next steps

1. P1a: proposer GRPO on a clean-trainable base once the qwen3_5 training bug
   is fixed or bypassed (the machinery + eval harness are ready).
2. P2: feed accepted curriculum tasks through the existing SFT → RLVR pipeline;
   compare hand-seeded (seed 7) vs Ornith-proposed vs blended on the held-out
   seed-777 benchmark with the standard contamination protocol. (Frontier
   difficulty should be re-estimated with the real policy at this stage.)
3. P3: study + publication under the hf-publication-specs methodology
   (bootstrap CIs, trivial-policy baselines, MinHash contamination audit),
   including the "proposer frontier depends on the D policy" finding and the
   bf16-vs-Q4 proposer comparison.
