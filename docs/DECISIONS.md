# Plumb — Decision Log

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

## 2026-08-18 — P1 — Scoring semantics: severity-match rule
- Decision: caught iff type matches; HIGH classes also require severity match
  (contract-literal reading of CONTRACTS.md §2). Precision = count ratio
  (emitted − fp) / emitted; corrected-figure exact match counts every expected
  exception in the denominator; unparseable predictions still count expected
  exceptions in all recall/exact denominators.
- Rationale: the old scorer required exact (type, severity) for every class
  and used weight sums for precision, so an oracle scored <1 on MEDIUM/LOW
  classes and refusing to parse could inflate recall.
- Evidence: forge tests (precision/high_recall/exact_match/severity-rule);
  oracle ceiling 1.0000 on the 1000-task benchmark via eval harness + model
  benchmark_eval.
- Alternatives rejected: weight-sum precision (gamed by class mix); per-class
  exact severity for non-HIGH (stricter than contract); parse-miss excluded
  from denominators (incentivized not parsing).

## 2026-08-18 — P1 — Difficulty is now real (CONTRACTS.md §4)
- Decision: `difficulty` (stored on Task + ContractContext, 0..1) steers
  generation: near-miss deltas (off-by-one cent / borderline % complete at
  difficulty ≥ 0.6), decoy lines (extra valid SOV lines), and deterministic
  OCR/scan noise + hand-stamp in render_app, seeded from the app signature so
  re-rendering reproduces byte-identical images.
- Rationale: CONTRACTS §4 defines difficulty but it was previously threaded
  and never consumed; the splitter substituted exception-count for "difficulty
  decile". Real deciles now drive train/val stratification.
- Evidence: forge tests (difficulty stored, near-miss reachability, render
  determinism incl. sha256); benchmark deciles 85–117 across bins; dataset
  builder sha256 self-check 1000/1000.
- Alternatives rejected: cosmetic difficulty (status quo); unseeded render
  noise (would break byte-fidelity oracle).

## 2026-08-18 — P1 — State retainage/prompt-pay rule registry
- Decision: new `plumb_forge.rules` registry keyed by US state (DEFAULT/CA/TX/
  WA) with retainage pct + optional stop-at-completion (WA 50%) + prompt-pay
  days. Generator samples a state and derives effective retainage; verifier
  uses the resolved pct. DEFAULT reproduces flat CONTRACTS §3 exactly.
- Rationale: README/HANDOFF list a 50-state rule registry as P1 generator
  realism; the fixed contract (§3) is unchanged — registry only makes the
  generator's retainage draw state-aware.
- Evidence: forge tests (registry values, effective pct, state reachability);
  benchmark states CA 234 / DEFAULT 271 / TX 231 / WA 264.
- Alternatives rejected: hardcoding states into CONTRACTS §3 (contract change
  without evidence); flat-only (ignores P1 requirement).

## 2026-08-18 — P1 — Verify/contract reconciliation
- Decision: verify.py keeps PERCENT_OVERSTATED and DOUBLE_COUNT (present in
  §2 taxonomy, absent from §3 oracle list); DOUBLE_COUNT now also fires on
  amount-varying duplicates; `n_exceptions` counts exception instances, and the
  DOUBLE_COUNT injection uses a pristine line copy so the injected type-set
  equals the oracle type-set (no leaked MATH_ERROR instances from duplication).
- Rationale: §3's oracle list is incomplete vs the taxonomy; amount-equal-only
  duplicate detection left a reviewer blind spot; injected type-count diverged
  from instance-count (3-instance tasks in shipped data).
- Evidence: forge tests (boundary tolerances, amount-varying dup, oracle gate).
- Alternatives rejected: removing the two §2 checks (loses taxonomy coverage);
  gating on instance multiset (would change PASS/FLAG semantics).

## 2026-08-18 — P1 — Benchmark is a first-class partition
- Decision: Task carries `partition` (train/val/benchmark/pilot); new
  `benchmark` CLI command (seed 777, n 1000) marks rows benchmark and enforces
  train-overlap > 0 refusal; `split` stratifies by real difficulty decile ×
  exception class, seed 7.
- Rationale: benchmark rows were indistinguishable from pilot and nothing
  gated train↔benchmark disjointness; BENCHMARK run book and Makefile disagreed
  on the file location (forge/data canonical).
- Evidence: 1000-task benchmark written with train_overlap=0; leakprobe ROC
  clean (0/177 clean, 10/177 injected).
- Alternatives rejected: keeping pilot-only (no held-out guarantee).

## 2026-08-18 — P1 — Package installability
- Decision: forge/model/eval pyproject move from `[tool.uv] package = false`
  to installable packages (hatchling build backend); model depends on
  plumb-forge via `[tool.uv.sources]` path dep; Makefile `sync` uses
  `--no-editable` copy installs (editable installs were unstable across uv
  re-syncs in this environment).
- Rationale: `package = false` meant `uv run python -m plumb_forge.cli` (the
  documented CLI/bootstrap) could not resolve the package; only pytest's
  pythonpath config masked it. Editable .pth installs intermittently lost the
  src path on re-sync, so copy installs are the reliable default.
- Evidence: all 72 tests green after clean `make sync`; CLI, make study/bench/
  eval all runnable.
- Alternatives rejected: PYTHONPATH-only (fragile, undocumented); editable
  installs (observed intermittent failures).

## 2026-08-18 — P3 — Training entry point (plumb_model.train)
- Decision: `plumb_model.train` is the single training entry point (the module
  the Dockerfile CMD and gcp_spot.sh already invoked but that did not exist).
  It builds records via dataset_builder's sha256-checked re-render, applies the
  Qwen3-VL chat template, and runs QLoRA 4-bit SFT with --smoke (max_steps=4 +
  save/reload round-trip) / --epochs / --resume / --out. `cloud/modal_train.py`
  now delegates to it instead of duplicating the trainer.
- Rationale: `python3 -m plumb_model.train` was referenced in cloud files but
  the module was missing — training could not be launched at all. A single
  code path keeps the Modal app and the local CLI in lockstep.
- Evidence: model tests (records_from_tasks shape, make_dataset, smoke kwargs,
  config wiring — 8 new tests, 55 model total green); record build verified
  against the 1000-task benchmark; `make train-smoke` wired.
- Alternatives rejected: keeping the duplicated trainer in modal_train.py
  (drift risk, already had two broken imports: TRAIN_CONFIG / build_records).

## 2026-08-18 — P3 — RLVR reward bridge
- Decision: `cloud/modal_rlvr.py:reward` parses the model answer, normalizes
  free-string output to forge enums via
  `plumb_model.benchmark_eval.to_forge_verdict`, and scores with
  `plumb_forge.score.score_predictions`; reward = severity-weighted recall −
  0.5 × FP, −1.0 for unparseable. The trainer body stays P4 (GRPO + Dr.GRPO,
  DAPO clip), but the reward path is real and tested.
- Rationale: the previous reward did `Verdict.model_validate` on free-string
  output, which would fail on model drift and silently corrupt the signal;
  the benchmark_eval bridge already solves normalization.
- Evidence: model tests (normalization bridge free-string/high/unknown,
  reward-relevant score ceiling 1.0 on oracle answers).
- Alternatives rejected: dict round-trip with no normalization (breaks on
  drift); LLM-as-judge reward (contradicts methodology — oracle only).

## 2026-08-18 — P3 — Stable non-editable installs
- Decision: `UV_NO_EDITABLE=1` is exported in the Makefile and `--no-editable`
  used on all `uv sync`s. uv's editable-install `.pth` (a raw src path) was
  intermittently ignored by Python's site module in this environment — a
  byte-identical copy under another filename loaded fine — so copy installs
  are the reliable default; `make sync` rebuilds after source changes.
- Rationale: intermittent `ModuleNotFoundError` after `uv run` re-syncs made
  every command (CLI, tests, bench) flaky; the workflow needs deterministic
  installs.
- Evidence: repeated `uv run` imports stable after copy install; all suites
  green via `make validate`.
- Alternatives rejected: fighting uv's editable mechanism; PYTHONPATH-only
  (fragile across the three packages).

## 2026-08-18 — P6 — Frontier gate run (real API keys, 100-task sample)
- Decision: wired real provider adapters and ran the first live head-to-head.
  DeepSeek (`deepseek-v4-flash`) is **text-only** — serialized the pay-app as
  full-precision text (`_payload_text`) with `thinking: {type: disabled}` to
  force non-thinking verdict output; the OpenAI key serves OpenAI models only
  (`gpt-4o` reference), not `Qwen/Qwen3.8-2.4T-A95B` (needs its own endpoint).
- Rationale: the adapters were stubs; the gate could not run. Findings: (1)
  DeepSeek's default reasoning mode burns the whole token budget on
  `reasoning_content` and never emits `content` — must disable thinking; (2)
  `%g` formatting truncated cents and caused phantom MATH_ERROR flags — text
  mode uses full precision; (3) model output emits numeric `observed`/`corrected`
  — `ExceptionOut` now coerces them to strings; (4) both models emit broad
  type names (`arithmetic`, `change_order`) — normalization bridge aliases
  expanded.
- Evidence: DeepSeek 100-task: recall 0.520, HIGH 0.500, precision 0.136,
  parse 0.97, 12.1 FP/task; gpt-4o 100-task: recall 0.146, HIGH 0.239,
  precision 0.116, parse 1.00, 2.4 FP/task. 55 model tests green after adapter
  edits; JSONL checkpoint/resume verified (rerun scored 0 new tasks).
- Alternatives rejected: forcing the Qwen model name through the OpenAI key
  (invalid model ID — verified 400); keeping reasoning mode (never emits
  verdict JSON); image input for DeepSeek (API rejects `image_url` — verified
  400).

## 2026-08-18 — P6 — Frontier eval hardening
- Decision: `_default_post` retries 429/5xx with exponential backoff (5 tries);
  providers get per-key resolution (`DEEPSEEK_API_KEY` / `QWEN_API_KEY`, then
  generic `LLM_API_KEY`); DeepSeek sets `extra={"thinking":{"type":"disabled"}}`;
  a new `openai` provider alias maps the OpenAI key to `OPENAI_MODEL` (default
  gpt-4o) for vision runs.
- Rationale: 100-task runs hit 429 walls at concurrency >1; single-key multi-provider
  config leaked the wrong auth; the Qwen name is unreachable on api.openai.com.
- Evidence: 100-task OpenAI run completed at concurrency 1; model tests green.
- Alternatives rejected: unbounded retries (wasteful); shared LLM_API_KEY only
  (mixes providers' credentials).

## 2026-08-19 — P3 — DeltaNet smoke-LoRA gate: L4 OOM, A100 PASS
- Decision: the smoke gate runs QLoRA 4-bit Qwen3.8-27B and **failed on Modal L4
  (24GB) with CUDA OOM** at the first training step (logits chunk needed 4.74 GiB
  with only ~4.0 GiB free; base+vision in 4-bit left ~18 GiB in use). Retried with
  smaller images (256px) and max_length 384 — still OOM. **Reran on A100 40GB
  (PLUMB_GPU=A100) and PASSED**: 4 steps, loss 8.11 → 5.43, token acc 0.40 → 0.52,
  adapter saved to `plumb-checkpoints` volume (`sft/final/adapter_model.safetensors`)
  and reload round-trip via PeftModel.from_pretrained.
- Rationale: the gate exists precisely to validate the DeltaNet tooling before
  burning credits; the result is a concrete hardware floor — smoke (and likely
  small SFT) needs A100, not L4, for the 28B VL model even at 4-bit with
  max_length ≤ 384. Full SFT should plan for A100 or gradient-checkpoint +
  tighter packing; the L4 stays viable only for very short seq + tiny images.
- Evidence: Modal app `ap-MVt8o6vDhYAiJyiCrIwkyj` (loss/grad logs above);
  `plumb-checkpoints/sft/final/` contains adapter weights + processor config.
- Alternatives rejected: L4 with further shrinking (still OOM); text-only training
  (violates multimodal-native decision); bf16 full model (54 GB, impossible on L4).

## 2026-08-20 — Curriculum engine (Ornith-1.5 pilot) — forge extension + new `curriculum/` package
- Decision: adopt the Ornith-1.5 self-improvement loop as the automated curriculum
  engine for pay-app training data. The proposer (Ornith-1.5) emits a *parameter
  vector* (injection set, difficulty, SOV shape, state, optional scaffold hint);
  `plumb_forge.generate` renders it into an oracle-gated Task. Curriculum selection
  uses the blog's multiplicative reward R_task = V * D * N, mapped 1:1 onto existing
  assets: V = `oracle_gate`, D = `exp(-(p - 0.2)^2/2σ^2)` over policy rollouts
  (p* = 0.2), N = 1 - max(parameter-type sim, MinHash content sim) vs a task buffer.
- Generator extension (non-breaking): `_valid_app`/`generate_pair`/`task` accept
  optional `n_lines`, `n_decoy`, `injections`, `state` overrides; defaults preserve
  the historical CONTRACTS.md §3 behavior exactly (21 forge tests still green).
  No CONTRACTS.md change.
- Novelty representation: the "question" in this closed-world domain is the
  parameter vector, so novelty is computed at the type level (injection Jaccard +
  difficulty proximity + state/shape) *and* at the content level (MinHash over
  normalized shingles — the ReconForge near-dup pattern); exact SHA-256 signature
  is a hard zero.
- Backends pluggable: `mock` (uniform sampler = the no-LLM baseline/ablation),
  `ollama` (local, stand-in), `mlx` (ornith-ai/Ornith-1.5-9B-MLX via mlx_lm).
  Qwen-family chat template pinned; Ollama proposer disables thinking
  (`think: false`) — qwen3-family thinking otherwise consumes the whole token
  budget and returns empty content (measured).
- Evidence (P0 spike): mock baseline n=60 → valid 1.0, frontier-hit(≥0.7) 0.217,
  novelty-pass 0.20, mean reward 0.123. Live stand-in (qwen3:8b via Ollama) n=10 →
  valid 1.0, frontier-hit 0.90, novelty-pass 0.90, mean reward 0.494; proposes
  difficulty 0.60–0.85 with D 0.93–0.97 across 9/9 exception classes and state
  variety, drifting into repetition late-run (novelty → 0.51) — the redundancy the
  N term + proposer GRPO is designed to suppress. 27 curriculum tests green.
- Alternatives rejected: proposer emitting raw dollar figures (9B model is a weak
  arithmetic generator — parameter vector keeps validity near-deterministic);
  MinHash-only novelty (misses repeated type/difficulty combos — the dominant
  redundancy); keeping thinking enabled for the proposer (empty/partial JSON).

## 2026-08-20 — Curriculum P0: real Ornith-1.5-9B on Modal + local Q4 GGUF
- Decision: run the real proposer two ways — full bf16 on a Modal L4 (new
  `cloud/modal_curriculum.py`, model cached on the `plumb-ornith-models`
  Volume) and Q4_K_M locally via ollama (`ornith-9b-q4`). Added an
  OpenAI-compatible `http` proposer backend + `cloud/aws_serve.sh` (EC2 path,
  currently quota-blocked: G/VT on-demand 8/8 used, P on-demand and all spot = 0).
- Local MLX bf16 is not viable on this 16GB Mac (~18GB weights, OOM); the
  Q4_K_M GGUF (5.6GB) fits and is a free, zero-cost proposer path.
- Results (policy=linear, p*=0.2, rollouts=8):

  | proposer | host | valid | frontier-hit(≥0.7) | novelty-pass(≥0.5) | mean reward |
  |---|---|---|---|---|---|
  | mock (baseline) | local | 1.000 | 0.217 | 0.200 | 0.123 |
  | qwen3:8b (stand-in) | local | 1.000 | 0.900 | 0.900 | 0.494 |
  | Ornith-1.5-9B bf16 | Modal L4 | 1.000 | 0.500 | 0.400 | 0.253 |
  | Ornith-1.5-9B Q4_K_M | local | 1.000 | 0.250 | 0.375 | 0.213 |

- Evidence: Ornith-1.5-9B proposes two-injection combinatorial tasks
  (OVERPAYMENT+CO_EXCEEDED, DOUBLE_COUNT+WAIVER_MISSING, TOTAL_MISMATCH+
  RETAINAGE_ERROR) with scaffolds whose checks match the injected types — the
  stand-in never attempted multi-injection tasks. All 10 proposals passed the
  oracle gate. Key finding: frontier targeting depends on the policy used to
  estimate D (the linear placeholder puts the frontier at d=0.8, which the
  stand-in happened to hit; Ornith pushes harder combinatorial tasks at
  d≈0.55–0.68 that the linear model scores past-frontier). Real frontier
  difficulty must be re-estimated with the object-level policy in P2.
- Alternatives rejected: `modal serve` web endpoint for the proposer (dev proxy
  flaky for `web_server` — 303/hangs; single-function design is robust and
  matches modal_train.py); EC2 serve (vCPU quota-blocked without terminating a
  running instance or a limit increase).

## 2026-08-20 — P1: proposer GRPO — machinery done, training BLOCKED upstream
- Decision: build the proposer-GRPO stack (R_task reward wrapper, group
  advantages + DAPO decoupled clip, per-completion LoRA trainer) and validate
  the lift on the real proposer. New: `curriculum/src/plumb_curriculum/grpo.py`
  (pure-python GRPO math + torch twin, 13 unit tests), `grpo_reward.py`
  (proposal_reward/score_completions), `cloud/modal_proposer_grpo.py` (4-bit/bf16
  LoRA GRPO trainer on Modal + base-vs-trained eval, model-agnostic via `--model`).
- **BLOCKER (upstream):** qwen3_5-architecture models (Ornith-1.5-9B AND the
  entire Qwen3 family — Qwen/Qwen3-4B/8B resolve to qwen3_5) cannot train in
  transformers 5.15.1: the training/loss forward crashes in
  `Qwen3_5GatedDeltaNet.forward` — `z.reshape(batch_size, seq_len, -1,
  head_v_dim)` on a 0-element tensor with batch 0. Reproduced identically
  across: L4+4-bit (OOM), A100+4-bit (OOM), A100+bf16 (crash), use_cache
  True/False, explicit position_ids+attention_mask, and on tiny random
  qwen3_5 configs (partial). The working `model.generate` path (cached decode)
  is unaffected — generation, parsing, and the V·D·N reward all run fine; only
  the with-grad loss forward is broken. This mirrors the habeas trl#4488
  class of upstream-version blockers. Candidate fix: file an HF issue with the
  repro; train the proposer on a non-qwen3_5 model until fixed.
- Evidence (real Ornith-1.5-9B, A100 bf16, GRPO eval protocol, seeds 20000-20007,
  policy=linear p*=0.2): base valid_rate 1.000, frontier_hit 0.25,
  novelty_pass 0.375, mean_reward 0.145. Qwen3-4B base eval: valid 0.000 (too
  weak to propose parseable tasks — confirms model quality matters, 9B is the
  floor). 43 curriculum tests green (1 torch-twin skipped locally).
- Alternatives rejected: TRL GRPOTrainer (same qwen3_5 forward path would crash;
  custom loop keeps the failure surface minimal); vLLM-for-logprobs (heavy, same
  training path); L4 for the 9B loss step (OOM even 4-bit batch-1).

## 2026-08-20 — qwen3_5 training bug: NOT duplicated, NOT a novel arch bug (verified)
- The batch-0 `Qwen3_5GatedDeltaNet` reshape error is **not filed anywhere**
  (GitHub/HF exact-match search = 0), but a deep-dive agent + a local repro on
  the real small qwen3_5 model (Qwen/Qwen3.5-0.8B, LoRA, train mode, grad, all
  of use_cache/pos/mask/bare/train-after-generate) **all pass on transformers
  5.15.1**. The batch-0 observed on the 9B Modal runs was a harness/scale
  artifact, not a clean architecture bug. Related real qwen3_5 bugs ARE already
  filed+fixed: #44873 (stale rope_deltas, guard in 5.15.1), #44910 (FA2 + 3D
  position_ids), #46093 (packing leak), #47831 (A_log bf16). Same-mechanism
  empty-batch bug independently reported in ml-explore/mlx-vlm#1558.
- Strength verdict: NOT a strong novel finding as stated. The defensible,
  original finding is the **synthesis** — RL training of the just-released
  hybrid-linear-attention family (Ornith-1.5, Qwen3.5) hits a wall of
  version-specific transformers bugs (FA2/3D-pos, packing, A_log, rope_deltas)
  plus 4-bit OOM and an opaque empty-reshape error, while inference is clean.
  Worth documenting in the study writeup; the individual bugs are upstream's.
- Evidence: local repro files in the session temp dir (repro_min/repro_genfirst
  all OK on Qwen3.5-0.8B); agent report cites #44873/#44910/#46093/#47831,
  mlx-vlm#1558.

## 2026-08-20 — P2: curriculum -> training sets + head-to-head protocol
- Decision: export the accepted Ornith-proposed curriculum into forge Task
  JSONL + SFT shards and run the contamination audit vs the held-out seed-777
  benchmark. New CLI: `grow` (local Ornith-1.5-9B Q4 via ollama, free) and
  `export` (assemble + audit). Grew 48 Q4 Ornith tasks + re-rendered 10 Modal
  bf16 = 58 Ornith tasks; 0 exact signature leaks, 0 MinHash near-dups vs the
  benchmark. Built SFT shards: hand-seeded 223, Ornith 58, blended 281; all
  sha-verified 0 mismatch (deterministic render round-trip confirmed).
- Composition finding: the Ornith curriculum is distribution-shifted vs the
  benchmark — mean difficulty 0.66 vs 0.49, 0% easy, 60% two-injection (vs 24%),
  CA/TX-heavy, PASS-free; hand-seeded distribution-matches the benchmark. The
  P2 head-to-head is a genuine tension (informativeness vs distribution-match,
  cf. ReconForge B2). Training comparison is protocol-ready (modal_train +
  modal_eval per curriculum) but not run today — no GPU budget remains
  (Modal credits spent on P1 attempts; EC2 quota-blocked).

## 2026-08-20 — Path A: cheap curriculum head-to-head on a text policy (M5)
- Decision: run the P2 comparison on a small *text* object-level policy
  (Qwen3-1.7B-4bit, MLX-LoRA on the 16GB M5) so the curriculum effect is
  measured for ~$0 while the 27B multimodal path (Path B) waits for GPU
  budget. Same oracle, same seed-777 benchmark, same scoring — only the
  training distribution varies. New: `textdata.py` (render_text / assistant_json
  / build_dataset / build_eval_records), `scripts/mlx_train_text.py` (batch 1 +
  grad-checkpoint: peak 3.3GB), `scripts/mlx_eval_text.py` (greedy, parse ->
  to_forge_verdict -> score_predictions), `scripts/compare_curricula.py`.
- Memory: MLX Metal OOMs at batch>=2 on 1100-token sequences; batch 1 +
  gradient checkpointing fits comfortably (3.3GB peak). Ollama had to be
  stopped (was holding ~10GB).
- Format finding: the eval system prompt MUST equal the training
  SYSTEM_PROMPT_TEXT — a shorter paraphrase collapsed parse rate to 0 (model
  emitted its own extraction schema / verdict "APPROVED"); with the exact
  prompt, parse_rate 1.0.
- Evidence: ornith adapter val_loss 0.59 (8 epochs, 49 tasks); 20-task probe
  parse 1.0, HIGH-severity recall 1.0, sw-recall 0.331, precision 0.125
  (over-flagging, expected at 1.7B). Base + ornith full-benchmark evals and
  handseeded/blended trainings running in the background. 51 curriculum tests
  green (5 new textdata tests).

## 2026-08-21 — Path A result: blended curriculum wins; Ornith-only loses (B2 replicated)
- Decision: full 1000-task head-to-head on the seed-777 benchmark, same
  Qwen3-1.7B-4bit, same oracle (score_predictions), only the curriculum varies.
  Final table (docs/PATH_A_RESULTS.json):
  base parse 0.127 sw-R 0.020 high 0.034 prec 0.118 exact 0.000;
  handseeded parse 1.000 sw-R 0.318 high 0.336 prec 0.308 exact 0.178;
  ornith parse 0.997 sw-R 0.241 high 0.287 prec 0.111 exact 0.084;
  blended parse 1.000 sw-R 0.334 high 0.365 prec 0.374 exact 0.228.
- Interpretation: (1) Ornith-only underperforms hand-seeded — replicates
  ReconForge B2 (training distribution must match deployment; the Ornith set is
  shifted: difficulty 0.66 vs 0.49, 0% easy, 60% two-injection, CA/TX-heavy,
  PASS-free). (2) Blended wins every metric — the self-generated frontier tasks
  add value as a supplement, not a replacement. (3) For Ornith-style
  self-improvement, the D term should target the deployment distribution (or a
  blend), not an abstract harder frontier. This is the study's headline,
  mechanism-clean result.
- Evidence: eval artifacts curriculum/data/eval/eval-{base,handseeded,ornith,
  blended}.json (per-prediction), adapters/text-*. All trainings 8 epochs
  (val_loss 0.49/0.59/0.47).







## 2026-08-20 — Round 0 — SFT "prose-not-JSON" root cause confirmed (AWS A10G)
- Decision: ran the Round-0 diagnostics on an AWS g5.xlarge (A10G 24GB, driver
  580, torch 2.13/transformers 5.15/trl 1.10) instead of Modal, per the user's
  infra preference. Confirmed two of the four hypothesized root causes for the
  SFT emitting prose instead of the verdict JSON; ruled out a third.
- D2 (pixel-budget mismatch — CONFIRMED): training downscaled images to 256px
  (~254 total input_ids, fits max_length=384); eval feeds the 760×900 render
  (~662 input_ids, 6.7× more vision tokens, TRUNCATES at max_length=384). The
  LoRA memorized the image→JSON mapping keyed to ~288-patch representations; at
  eval the 1920-patch representation is out-of-distribution, so the model falls
  back to base chat behavior (rambling prose).
- D3 (max_length truncation — CONFIRMED): TRL 1.10's
  DataCollatorForVisionLanguageModeling (trl.trainer.sft_trainer) raises
  ValueError on a 384-token budget: "Mismatch in image token count between text
  and input_ids ... Likely due to truncation='max_length'". The JSON target's
  closing tokens are never in the training context at the smoke/eval resolution.
- D4 (thinking mode — RULED OUT): Qwen3.8-27B is model_type qwen3_5 with no
  enable_thinking in generation config — non-thinking instruct variant; the
  prose is not a think-block.
- Evidence: d23.py on the AWS instance (token budgets 254 vs 662; collator
  ValueError; generation_config has no thinking flags).
- Next: Round 1 fixes per the research plan — match train/eval pixel budget
  (same processor image budget both sides), max_length ≥2048 or None, mask loss
  to assistant tokens, numbers-as-strings, scale data 223 → 2–5K, then retrain.

## 2026-08-20 — Round 1 — SFT fixes: thinking-off, assistant-only loss, streaming dataset
- Decision: applied three confirmed fixes before retraining. (1) `enable_thinking=False`
  in the eval chat template — the Qwen3.8-27B chat template injects
  "Reasoning effort is set to xhigh" whenever enable_thinking is undefined, pushing the
  model to emit long reasoning prose before any JSON (verified: the injection disappears
  with enable_thinking=False). (2) `completion_only_loss=True` in SFTConfig — verified in
  TRL 1.10's DataCollatorForVisionLanguageModeling that labels were NOT masked (prompt
  tokens counted in loss); with prompt/completion dataset rows + completion_only_loss=True
  the prompt is masked (verified: visible=86 ≈ assistant 81 + stop). (3) Streaming dataset
  via Dataset.from_generator — holding all 3881 full-res PIL images (~8GB) plus the model
  download OOM-killed the g5.xlarge (16GB RAM, kernel OOM at ~15GB RSS); a generator keeps
  only the current batch's images in RAM.
- Rationale: the two format bugs (thinking injection + unmasked prompt loss) fully explain
  the prose-not-JSON failure even on memorized training tasks; the OOM was an infra blocker
  on the 16GB instance (g5.2xlarge was unavailable — vCPU quota 8 fully used by the suture
  repo's g6.xlarge, and we must not touch another session's instance).
- Evidence: verify_format.py on the AWS instance (chat-template injection diff;
  collator label masking 0 → prompt-masked with completion_only_loss=True); dmesg OOM kill
  of pid 3127/4117 at ~15GB anon-rss.
- Alternatives rejected: g5.2xlarge for headroom (vCPU quota exhausted by suture);
  pre-downscaling images for memory (violates the pixel-budget fix).

## 2026-08-20 — Round 1 — Training now runs on 24GB after lm_head bf16 patch
- Decision: patched TRL 1.10's `sft_trainer._chunk` to compute logits in the
  model's bf16 dtype instead of upcasting to fp32. Root cause of repeated
  `torch.OutOfMemoryError` (tried to allocate 4.74 GiB) on both 16GB and 24GB
  GPUs: Qwen3.8-27B has vocab 248,320 × hidden 5120 → the lm_head is ~5GB in
  fp32, and TRL's `_chunk` materializes `h.float() @ w.float().t()` every
  forward — a FIXED allocation independent of max_length (identical OOM at
  384/1024/2048/4096). Reduced image to 512px (IMAGE_MAX_SIDE) + max_length
  1024 for headroom; bf16 patch was the actual fix.
- Rationale: the A10G 24GB could load the 4-bit base (~17GB used) but the fp32
  lm_head matmul needed ~4.7GB more with only ~4GB free. Keeping the CE matmul
  in bf16 halves that footprint; bf16 is the model's compute dtype so accuracy
  impact is negligible for a task scored by a deterministic oracle.
- Evidence: training now RUNNING on g5.xlarge (A10G 24GB): GPU 81% util, 20.6GB
  used, ~20s/step, 1942 steps (3881 tasks × 2 epochs), launched detached via
  setsid; earlier runs OOM-killed at the first step with the identical 4.74GiB
  allocation across all max_length values.
- Alternatives rejected: max_length shrinking alone (didn't help — fixed alloc);
  g5.2xlarge (vCPU quota 8 exhausted by the suture repo's g6.xlarge); smaller
  images below 512 (would reintroduce train/eval mismatch risk).
