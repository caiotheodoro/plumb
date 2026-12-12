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

See `docs/DECISIONS_INDEX.md` for the generated index of entry headings.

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

## 2026-08-22 — Deployment-anchored protocol (train prior, mix constraint, novelty floor)
- Decision: the in-flight M-term grow is exploratory and not a methods result.
  Four defects: (1) `grow --anchor` fitted on seed-777 and told the proposer
  to match the held-out eval; (2) accept-any-positive so multiplicative M never
  filtered, and `count_match` scored common classes *lower* for being far from
  uniform; (3) no novelty floor — 184 naive tasks kept only 24 at N≥0.3, and
  pow-ornith@184 (0.163 [0.139,0.186]) is worse than ornith@58 (0.241
  [0.214,0.268]); (4) D still used the linear placeholder. The control is a
  hard mix constraint against the *train* prior (under-represented
  PASS/single/double + difficulty bins), novelty floor 0.3, and D from an
  error profile of the 1.7B policy on a train sample (never seed-777).
- Bootstrap CIs (10k, seed 11) on the published table: Ornith-only vs
  hand-seeded does not overlap on sw-recall/precision/exact. Blend vs
  hand-seeded overlaps on sw-recall; precision is the surviving interval.
- Evidence: curriculum tests 66 passed; DeploymentProfile.mix_feasible;
  grow --novelty-floor / --error-profile; data/eval/intervals-published.json.

## 2026-08-22 — Clean equal-N protocol result (N=18): all three bars missed
- Decision: do not publish mix-constrained or error-targeted as beating naive
  Ornith. Weak/strong/super all fail on 95% bootstrap CIs (10k, seed 11).
- Result (sw-recall): naive 0.135 [0.114, 0.156] > mock 0.125 [0.104, 0.147]
  (overlap) > mix 0.075 [0.059, 0.093] > hand-seeded 0.060 [0.044, 0.076] >
  blend 0.055 [0.040, 0.071] > error 0.031 [0.022, 0.042]. Mix vs naive does
  not overlap; mix lost. Error vs hand-seeded does not overlap; error lost.
- N=18 is the equal-N the novelty floor actually produces (buffers: naive 24,
  mix 22, error 18, mock-clean 22). 16 of 22 mix accepts were controller
  deficit-fills after the 9B-q4 proposer locked onto single-injection mid
  tasks. Mix warmup (6) and deficit-fill were required to grow past 1–2 tasks.
- This cell cannot speak to the published full-size bars (hand-seeded 0.318,
  blend 0.334). Fifteen SFT rows collapse every arm into 0.03–0.14 recall.
- Evidence: data/eval/eval-eq-*.json, intervals-eq-*.json,
  equalN-clean-head2head.json, docs/PATH_A_RESULTS.json rows_equal_n_clean.
- Alternatives rejected: training the N=2 assemble from the pre-parser-fix
  grow; fitting the prior on seed-777.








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

## 2026-08-21 — Round 1 — SFT complete; 28B inference needs >24GB GPU
- Decision: Round-1 SFT completed (3881 tasks × 2 epochs, final loss 0.040,
  token acc 0.984, adapter saved at sft-r1/final, 499MB). Evaluation of the
  trained adapter on a 24GB GPU is BLOCKED by a hard hardware floor: generation
  allocates a fixed ~10.1 GiB (full-sequence logits in the VL forward) on top
  of the 4-bit base, OOM-ing the A10G/L4 24GB regardless of image size
  (verified identical 10.11 GiB alloc at 512/384/256px).
- Rationale: the 28B model's inference peak (~22GB+) exceeds 24GB. Training
  fits only because gradient checkpointing avoids full-activation peaks;
  inference generation cannot checkpoint.
- Evidence: g5.xlarge (A10G 24GB): eval OOM at all image sizes (10.11 GiB alloc
  with 9.7GB free at 256px, model at 12.35GB). AWS blocked from larger GPUs by
  vCPU quota 8 (suture's g6.xlarge holds 4). a secondary GCP project: 2 A100 free
  but global GPU quota = 1 (habeas uses it). GCP repo project
  (your-gcp-project): GPUS_ALL_REGIONS quota = 0. No reachable 40GB GPU.
- Alternatives rejected: smaller eval images (256/384/512 all OOM — fixed alloc);
  g5.12xlarge (4×A10G, needs 48 vCPU — far over quota); GCP A100 (global quota
  consumed by habeas).
- Next: eval the adapter once a 40GB GPU is reachable, or run Round-2
  extract-then-verify with a small (≤8B) extractor that fits 24GB + the
  deterministic oracle.

## 2026-08-22 — Round 1 eval — SFT format fixed; precision 0.90, recall needs Round 2
- Decision: evaluated the Round-1 SFT adapter on the held-out benchmark via
  vLLM serving the 28B 4-bit + LoRA on the A10G 24GB (vLLM's paged attention
  fits where transformers generate OOM'd — ~20.3GB vs the 10GB fp32 logits
  allocation). Fixes along the way: vLLM needs CUDA toolkit 12.4 for flashinfer
  JIT (apt 12.0 too old: cub FlagHeads error); --max-lora-rank 64 (our r=32
  exceeded the default 16); --gpu-memory-utilization 0.98 + max-model-len 1024
  + 384px images to fit KV+encoder cache.
- Result (50 held-out tasks): parse_rate 1.0 (was ~0 — the prose-not-JSON bug
  is FIXED), precision 0.90 (0.02 FP/task vs DeepSeek 12.1 / gpt-4o 2.4),
  severity-weighted recall 0.146, HIGH recall 0.053. The model is precise but
  conservative: it finds ~15% of errors without hallucinating.
- Rationale: thinking-off + completion-only-loss + assistant-only loss + the
  consistent 512px/384px representation fixed the format; SFT cold-start
  teaches format + precision but not comprehensive error-finding. Recall is the
  Round-2 (extract-then-verify) + Round-4 (RLVR with dense oracle reward)
  target per the research plan.
- Evidence: vllm_eval50.log on the AWS instance (parse 1.0, precision 0.9,
  recall 0.146, FP/task 0.02); 50/50 parsed JSON; JSON sample
  {"verdict":"PASS","exceptions":[]}.
- Alternatives rejected: transformers generate on 24GB (OOM at 10GB logits);
  SageMaker g5.12xlarge (no capacity — 1hr Pending); GCP A100 (quota consumed);
  Modal L40 (billing-cycle spend limit).

## 2026-08-21 — Round 2 — 7B extract-then-verify; drop the 28B
- Decision: the model only transcribes printed G702/G703 fields
  (`Qwen/Qwen2.5-VL-7B-Instruct`, bf16 LoRA). `plumb_forge.verify.verify`
  merges that extraction with ground-truth `ContractContext` and emits the
  verdict. Default `BASE_MODEL` and train `--target` switched to extract.
  Shared `IMAGE_MAX_SIDE=512` for train and eval. No 28B train/eval/AWQ.
- Rationale: Round-1's 28B verdict adapter was precise (0.90) and blind
  (severity-weighted recall 0.146) because priors, retainage %, COs, and waivers live only on
  `ContractContext`. Asking a VLM to verdict from the image alone cannot
  recover those classes. The product split in README / CONTRACTS §1 already
  said extract-then-verify; this round implements it.
- Evidence (A10G g5.xlarge `<instance-id>`, adapter
  `/home/ubuntu/sft-extract/final`):
  - Harness: perfect extraction (`ext = task.payapp`) scores 1.0 through
    the oracle; `CO_EXCEEDED` / `WAIVER_MISSING` labeled context-side.
    71 model + 21 forge + 7 eval tests.
  - Smoke: 16 tasks, 4 steps, 11.7s, loss 0.57→0.51, token acc ~0.82.
  - 1-epoch SFT: 223 tasks (`forge/data/train.jsonl`), 56 steps, 378.8s,
    train_loss 0.3695, token acc 0.867. No bitsandbytes.
  - 50 held-out extract eval (LocalHF, not vLLM): parse 0.96, field
    accuracy 0.256 (micro 0.259, 585/2262; line-count match 42/48; no
    task above 0.36), severity-weighted recall 0.748, HIGH recall 0.75,
    precision 0.085, 10.58 FP/task. Context-side caught 12
    (`CO_EXCEEDED`, `WAIVER_MISSING`).
- Reading: format and line structure landed; numbers did not. The recall
  jump vs Round-1's 0.146 is not extractor skill — wrong figures dump
  `MATH_ERROR` (375 vs 3 expected) and `TOTAL_MISMATCH` (96 vs 5) into
  the oracle. Next lever is more data or a 2nd epoch, not the 28B.
- Alternatives rejected: more 28B verdict SFT (image cannot see ctx-only
  classes); prompting the Round-1 LoRA to extract (wrong schema, wrong
  size); text-mode copy-back of `task.payapp` as an extraction eval
  (would score the oracle, not the model); QLoRA/bitsandbytes on 7B
  (bf16 LoRA fits 24GB and is the speed win).

## 2026-08-22 — Round 2b — 3881-task extract SFT; field accuracy still the gate
- Decision: grew extract SFT from 223 → 3881 tasks (`forge/data/train5k.jsonl`,
  0 overlap with the seed-777 benchmark). One epoch, same 7B bf16 LoRA, no
  2nd epoch on the 223 set (held-out OCR needs new forms, not more passes
  over the same images). Adapter `/home/ubuntu/sft-extract-5k/final`.
- Result (same 50 held-out tasks, LocalHF):

  | | 223 × 1 ep | 3881 × 1 ep |
  |---|---|---|
  | parse | 0.96 | **1.00** |
  | line-count match | 42/48 | **50/50** |
  | field accuracy | 0.256 (max 0.36) | **0.322** (min 0.25, max 0.41) |
  | severity-weighted recall | 0.748 | 0.892 |
  | precision | 0.085 | 0.120 |
  | FP/task | 10.58 | 9.86 |

  Context-side `CO_EXCEEDED` 5/5. MATH_ERROR still 383 vs 3 expected —
  wrong digits still dump the oracle.
- Rationale: 17× more unique forms taught structure (parse + line count)
  and moved field accuracy +6.6pp. It did not teach digit transcription.
  End-to-end recall/precision still track extraction noise, not QC skill.
- Evidence: A10G `<instance-id>` (us-east-1c, IP rotated). Train 971
  steps, 6478s, train_loss 0.2674, token acc 0.882. Eval `/tmp/extract50-5k.jsonl`.
  First-step CUDA OOM warnings (allocator retry) then stable at ~22GB.
- Alternatives rejected: 2nd epoch on 223 (would memorize the small set);
  28B (out of scope); regenerating a new 5k (train5k already has payapp
  fields and is contamination-clean).
- Next: 2nd epoch on 3881, or raise `IMAGE_MAX_SIDE` — not a bigger VLM.

## 2026-08-22 — Round 2c — 2nd epoch on 3881; diminishing returns, raise pixels next
- Decision: continued the 3881-task LoRA for one more epoch via
  `train.py --adapter` (`PeftModel.from_pretrained(..., is_trainable=True)`).
  Same 512px budget. Adapter `/home/ubuntu/sft-extract-5k-ep2/final`.
- Result (same 50 held-out tasks):

  | | 223×1 | 3881×1 | **3881×2** |
  |---|---|---|---|
  | field accuracy | 0.256 | 0.322 | **0.374** (min 0.30, max 0.48) |
  | parse / line-count | 0.96 / 42/48 | 1.00 / 50/50 | 1.00 / 50/50 |
  | recall | 0.748 | 0.892 | 0.892 |
  | precision | 0.085 | 0.120 | 0.122 |
  | FP/task | 10.58 | 9.86 | 9.18 |

  No task above 0.50 field accuracy. MATH_ERROR 358 vs 3 expected.
  End-to-end recall/precision did not move.
- Rationale: more passes over the same 512px forms buy ~5pp of field
  accuracy and do not recover QC metrics. Digits are the remaining
  failure; a 3rd epoch is the wrong lever.
- Evidence: train_loss 0.267 → 0.186, token acc 0.882 → 0.909, 971 steps,
  6485s. Eval `/tmp/extract50-5k-ep2.jsonl`. `--adapter` signature covered
  by `test_train_is_callable_without_torch`.
- Alternatives rejected: 3rd epoch (diminishing, same pixels); 28B.
- Next: raise shared `IMAGE_MAX_SIDE` (train and eval together). 768 is
  the first try; 24GB already allocator-retried at 512 so watch OOM.

## 2026-08-22 — Round 2d — 768px is not the digit unlock
- Decision: raised shared `IMAGE_MAX_SIDE` 512 → 768 (train and eval).
  Retrained 3881 × 1 ep from scratch (512 adapter does not transfer).
  Adapter `/home/ubuntu/sft-extract-768/final`. Constant stays at 768
  so both sides stay matched; the gain is not worth a 3rd epoch or 1024.
- Result (same 50 held-out tasks):

  | | 3881×2 @512 | **3881×1 @768** |
  |---|---|---|
  | field accuracy | 0.374 (max 0.48) | **0.387** (max 0.50) |
  | parse / line-count | 1.00 / 50/50 | 1.00 / 50/50 |
  | recall | 0.892 | 0.983 |
  | precision | 0.122 | 0.131 |
  | FP/task | 9.18 | 8.90 |

  No task above 0.50. MATH_ERROR 339 vs 3 expected. Recall jumped
  because wrong digits still flood the oracle, not because transcription
  improved.
- Rationale: 1.5× linear resolution cost 50% more train time (9.9s/step,
  22.5/23 GB, no hard OOM) and +1.3pp field accuracy. Train loss looked
  better (0.154 vs 0.186) — more vision tokens, not better held-out OCR.
  1024px on this 24GB box is not the next try.
- Evidence: 971 steps, 9573s, train_loss 0.1543, token acc 0.920,
  4.78e6 tokens (vs 3.42e6 at 512). Eval `/tmp/extract50-768.jsonl`.
  `test_shared_image_max_side_is_768` locks the constant.
- Alternatives rejected: 1024px on A10G (already 22.5 GB at 768);
  3rd epoch at 512; 28B.
- Next: change what the model sees (renderer type size / SOV crop),
  not more 7B SFT at the same form image.

## 2026-08-23 — Round 2e — large-type/G703-crop view: modest gain, still no unlock
- Decision: added `render_extract_view()` in `extract.py` — a separate
  large-type / G703-crop rendering used only for SFT input and eval,
  kept behind the official sha256-checked scan so the QC self-check is
  untouched. Retrained 3881 × 1 ep from scratch on this view.
  Adapter `/home/ubuntu/sft-extract-view/final`.
- Result (same 50 held-out tasks):

  | | 3881×1 @768 (raw scan) | **3881×1 @view** |
  |---|---|---|
  | field accuracy | 0.387 (max 0.50) | **0.404** (max **0.647**) |
  | parse / line-count | 1.00 / 50/50 | 1.00 / 50/50 |
  | recall | 0.983 | 0.961 |
  | precision | 0.131 | 0.140 |
  | FP/task | 8.90 | 8.68 |

  Median field accuracy 0.40; only 2/50 tasks clear 0.50. Best single
  task jumped to 0.65 (a first — no task cleared 0.50 in any prior
  round), but the macro move is +1.7pp, not a step-change. MATH_ERROR
  still dominates false positives; digits are still the failure mode.
- Rationale: the view change bought a better ceiling (one task at
  0.65) without moving the median. Legible type helps some tasks a lot
  and most tasks not at all — consistent with per-task layout/crop
  variance, not a systemic OCR fix. Train loss 0.141, token acc 0.933,
  971 steps, 1.052e4s (~2h55m) — in line with the 768px run.
- Evidence: eval `/tmp/extract50-view.jsonl` (50/50 rows, no
  traceback). Recall/precision computed from `oracle_verdict.exceptions`
  types vs `expected_types` (same method as prior rounds).
- Alternatives rejected: another epoch on this view (diminishing per
  Round 2c); reverting to raw-scan-only rendering (worse ceiling).
- Next: the per-task variance (0.32–0.65) suggests some SOVs render
  legibly and some don't — inspect which forms/fields still fail at
  the view's best case before spending more SFT compute on this path.

## 2026-08-23 — Round 2f — the ceiling was a rendering bug, not the model
- Root cause found: `render_extract_view` printed money fields with
  Python's `:g` format (6 significant digits) — silently dropping cents
  on any field over ~$10k and switching to scientific notation over
  ~$1M. The same `:g` bug is in the official `render_app`
  (`forge/src/plumb_forge/generate.py`). Measured against the real
  benchmark: **26,611 / 31,112 fields (85%)** were rendered with less
  precision than the 0.005 scoring tolerance required, and 220 fields
  (0.7%) hit scientific notation. Separately, `description` was
  truncated to `[:20]` on render but scored against the untruncated
  string — wrong on 4.5% of lines. Every round (2a–2e) trained and
  scored against images where the printed answer was structurally
  unrecoverable on most fields — not an OCR/model-capacity limit.
- Decision: fixed `render_extract_view` — money fields now `:,.2f`
  (fixed 2 decimals, comma thousands, no scientific notation),
  description no longer truncated (max observed length is 21 chars,
  columns widened to fit). `EXTRACT_PROMPT` updated to tell the model
  to strip thousands-separator commas into plain JSON numbers. Left
  `render_app` (the sha256-locked official scan) untouched — fixing it
  changes the benchmark's identity hash and needs its own pass with a
  full regen, not bundled into this fix. Added regression tests
  (`test_extract_view_prints_money_at_full_cent_precision`,
  `test_extract_view_does_not_truncate_description`); 75/75 model
  tests green.
- Result: retrained 3881 × 1 ep from scratch on the fixed view.
  Same 50 held-out tasks:

  | | 3881×1 @view (buggy) | **3881×1 @view (fixed)** |
  |---|---|---|
  | field accuracy | 0.404 (max 0.65) | **1.000** (min/med/max 1.0) |
  | recall | 0.961 | **1.000** |
  | precision | 0.140 | **1.000** |
  | FP/task | 8.68 | **0.0** |

  Every field on every task exact-matched, including cents
  (spot-checked raw rows, not a degenerate/zero-field artifact — e.g.
  `contract_amount: 333253.49` extracted exact). MATH_ERROR false
  positives are gone because the extraction is no longer feeding the
  oracle rounded numbers.
- Rationale: train loss collapsed to ~0.0002 within ~40 steps (from
  0.01 at step 1) — expected once the target is fully recoverable from
  the image; a 7B VLM finds exact-digit copying easy once the digits
  are actually legible. This isn't overfitting noise, it's confirmed
  by held-out generalization above.
- Evidence: train `/tmp/train-view-fixed.log` (971 steps, ~2h58m, one
  step-1 CUDA OOM on the first attempt — same 22–23GB edge documented
  in Round 2d, fixed by retrying with
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, no other change).
  Eval `/tmp/extract50-view-fixed.jsonl` (50/50 rows, no traceback).
  Adapter: `/home/ubuntu/sft-extract-view-fixed/final`.
- Caveat: 50 held-out tasks is a small eval; watch for this ceiling
  holding on a larger slice. `render_app`'s identical `:g` bug is still
  live — fixing it (and regenerating the benchmark/hash) is now the
  most valuable remaining follow-up, since anything depending on that
  official scan carries the same precision loss.
- Alternatives rejected: none needed — this was the fix, not a lever
  to tune.
- Next: run a larger held-out slice to confirm 1.0 isn't a 50-task
  fluke; separately, decide whether to fix `render_app`'s `:g` bug and
  regenerate the benchmark (breaks existing `image_payapp_sha256`
  values, needs its own careful pass).

## 2026-08-23 — Round 2g — confirmed at 300 tasks: field accuracy 1.000 holds
- Re-ran `sft-extract-view-fixed/final` (no retrain) against the first
  300 benchmark tasks (a superset of the 50 used in Round 2f, same
  `benchmark.jsonl`). **Field accuracy 1.000 on all 300** — min/median/max
  all 1.0, 0 tasks below 1.0, line-count match 300/300, recall 1.000,
  precision 1.000, 0 FP/task. Spot-checked tasks from the middle and end
  of the set (not just the first 50) for genuine cent-precision matches
  across varying field counts (28, 34, 52 fields) — not a scoring
  artifact or a 50-task fluke.
- Evidence: `/tmp/extract300-view-fixed.jsonl` (300/300 rows, no
  traceback), `/tmp/bench300.jsonl` (first 300 of
  `forge/data/benchmark.jsonl`).
- Next: this round's ceiling is closed. `render_app`'s identical `:g`
  bug (the sha256-locked official scan, still unfixed) is now the
  clear next highest-value item — see Round 2f note.

## 2026-08-23 — Docs — Round-2 results tracked; frontier row reconciled
- Decision: three documentation defects fixed, no code or benchmark change.
  (1) **Round-2 results are now tracked.** Every extract-round number lived
  only as prose in this log; the eval JSONLs are gitignored and sit in `/tmp`
  on the A10G. Added `docs/ROUND2_RESULTS.json` — rounds 2a–2g plus Round 1
  for reference, mirroring what `PATH_A_RESULTS.json` does for Path A, with
  an explicit `known_gaps` block. (2) **`corrected_figure_exact_match` and
  `high_recall` are recorded as `null`, not omitted.** `score.summarize`
  computes both and `summarize_extract` passes them through, so they were in
  every run's printed summary and simply never written down. Exact match is
  one of the five README target metrics (> 95%), so Round 2 cannot be
  declared against-target until they are recovered from the eval JSONLs.
  (3) **The DeepSeek frontier row is withdrawn to its evidence-backed
  version.** `docs/BENCHMARK.md` carried 0.458 / 0.480 / 0.132 / 0.97 labeled
  "full 1000-task benchmark, FP/task 11.8", with a caption two paragraphs
  later describing the same table as a 100-task sample at FP/task 12.1. The
  table now shows the 100-task run recorded in the 2026-08-18 P6 frontier
  gate entry (0.520 / 0.500 / 0.136 / 0.97, 12.1 FP/task) and carries an
  explicit withdrawal note.
- Rationale: CONTRACTS.md line 3 requires a DECISIONS entry with evidence for
  any change to scoring-facing numbers. The 1000-task DeepSeek figures have
  no such entry, no predictions JSONL, and no artifact of any kind — the
  string `0.458` occurs in `docs/BENCHMARK.md` and nowhere else in the repo.
  Both BENCHMARK.md paragraphs were added in the same commit (`4955014`), so
  the contradiction shipped together and was never caught. An unbacked
  frontier number is load-bearing: it is the row the project's whole
  beats-frontier claim is measured against.
- Evidence: `grep -rn 0.458` over the repo (excluding `.git`, `.venv`,
  lockfiles) returns exactly one hit, `docs/BENCHMARK.md:12` (pre-edit).
  `git log -- docs/BENCHMARK.md` shows no commit touching the file since
  `4955014` (2026-08-20). `git show 4955014:docs/BENCHMARK.md` contains both
  contradictory captions. Round-1 recall was also stated as both 0.146
  (`:527`, the eval evidence line) and 0.13 (`:548`, `:566`,
  `HANDOFF.md:46`); normalized to 0.146 and qualified as
  severity-weighted. 103 tests green (75 model / 21 forge / 7 eval).
- Alternatives rejected: deleting the 1000-task figures outright (they may be
  a real unlogged run — the withdrawal note preserves them and states the
  condition for restoring); leaving the table and adding a footnote (the row
  itself is what gets quoted); back-filling a DECISIONS entry for a run whose
  artifacts nobody can produce.
- Next: recover `corrected_figure_exact_match` / `high_recall` from
  `/tmp/extract*-view-fixed.jsonl` on the A10G and fill in
  `ROUND2_RESULTS.json`; copy the adapter of record and the eval JSONLs off
  the instance. Both need `<instance-id>` started.

## 2026-08-23 — Round 3 — render_app's `:g` bug fixed; benchmark regenerated
- Decision: fixed the money formatting in the official sha256-locked scan
  (`plumb_forge.generate.render_app`) and regenerated every seeded data file.
  Money now goes through a single `_money()` helper (`:,.2f`, `MONEY_COL=14`)
  instead of inline `:g` / `:10g`; `description[:22]` truncation removed
  (padding kept). This is the same fix Round 2f applied to
  `render_extract_view`, now applied to the image CONTRACTS.md §1 actually
  defines as the task input.
- Rationale: `:g` is 6 significant digits. On the regenerated benchmark,
  **27,607 / 32,112 money fields (86.0%)** printed below the 0.005 tolerance
  CONTRACTS.md §3 scores against, and **1,024 (3.19%)** printed in scientific
  notation. The official scan was worse than the extract view (85% / 0.7%)
  because it also draws `contract_sum` — the 1,000-field difference between
  32,112 and Round 2f's 31,112 is exactly one `contract_sum` per task, which
  the view does not draw. After the fix: 0 fields below tolerance, 0 in
  scientific notation.
- Evidence — the regeneration is content-preserving. Old vs new
  `benchmark.jsonl`, all 1000 rows: **1000 differ in `image_payapp_sha256`
  and nothing else**; `task_id`, `signature`, `expected`, `payapp`,
  `context`, `difficulty`, `seed` all identical; 1000 unique hashes. Same for
  `pilot5k.jsonl` (5000/5000 differ only in the image hash). This holds
  because `signature()` hashes ground truth only, and `_augment` seeds its
  own RNG from the ctx hash rather than consuming the generator's `rng`, so
  the stream is untouched. Consequence: every prior *non-image* result (Path
  A, the oracle ceiling, the text-mode frontier runs) remains exactly
  comparable; only image-based results are invalidated.
- Evidence — regenerated and gate-checked: `benchmark.jsonl` 1000 (770 FLAG),
  `pilot.jsonl` 400 → `train.jsonl` 223 / `val.jsonl` 177, `pilot5k.jsonl`
  5000 → `train5k.jsonl` 3881 / `val5k.jsonl` 1119 — every count matches the
  pre-fix files. All six pass the `render_app` sha256 self-check; both train
  sets show `contamination.split_overlap` = 0 vs benchmark. 107 tests green
  (25 forge / 75 model / 7 eval); 4 new render_app regression tests.
- **Reproducibility bug found and fixed (pre-existing).** `Makefile:2` sets
  `export UV_NO_EDITABLE ?= 1`, so make-invoked commands run a built wheel
  rather than the source tree — and `uv run` served a **stale cached wheel**
  after the source edit. The first `make bench-gen` after the fix silently
  regenerated the benchmark from pre-fix `render_app` code, producing a file
  byte-identical to the Aug-19 one while a direct (editable) `uv run` in the
  same tree produced different hashes. Caught only by diffing the two. Added
  a `rebuild` target (`uv sync --reinstall-package plumb-forge`) that
  `bench-gen` and `study` now depend on. Any target that generates data must
  force the rebuild first, or it can emit data from code that is no longer
  on disk.
- Alternatives rejected: `:.2f` without thousands separators (narrower, but
  gratuitous train/serve skew against `render_extract_view`, which prints
  commas — a model trained on the view would meet a different money format on
  the official scan); widening the 760x900 canvas (that geometry is part of
  the scan's identity; measured worst-case row is 570px of 760, so it was
  never needed); per-column `d.text()` calls like the view (larger diff for
  no benefit once the row was shown to fit).
- Known unfixed, unrelated: `curriculum` has 2 failing tests
  (`test_textdata.py`), `ModuleNotFoundError: No module named 'plumb_model'`
  — `textdata.py:82` imports it inside a function and the curriculum venv
  never had it installed. Pre-existing since `b853788`; not touched here.
- Next: every image-based result is now invalid and must be re-measured on
  the new scan — that means the Round-2 adapter (trained on the extract view)
  has never seen this render, and `docs/BENCHMARK.md`'s frontier rows were
  scored on the old broken scan. Re-run: frontier gate, then the 7B.

## 2026-08-23 — Round 3b — the adapter on the corrected official scan
- Result: `sft-extract-view-fixed/final` (trained on the large-type view)
  evaluated against the **corrected official scan**, 50 held-out tasks:

  | | view (Round 2g, n=300) | **official scan (n=50)** | README target |
  |---|---|---|---|
  | field accuracy | 1.000 | **0.852** | — |
  | precision | 1.000 | **0.174** | > 0.95 ✗ |
  | FP/task | 0.0 | **5.14** | — |
  | corrected-figure exact | 1.000 | **0.887** | > 0.95 ✗ |
  | severity-weighted recall | 1.000 | 1.000 | > 0.95 ✓ |
  | HIGH recall | 1.000 | 1.000 | 100% ✓ |
  | parse rate | 1.000 | 1.000 | 100% ✓ |

  Three of five targets met; precision misses by ~5x. Evidence:
  `adapters/eval-artifacts/extract50-OFFICIAL-scan.jsonl`.
- Mechanism: ~15% of fields are mis-transcribed, and each one *creates* a
  discrepancy when the oracle recomputes, so misreads only ever add
  exceptions. Recall is therefore saturated at 1.000 by construction and
  carries no information here — precision is the only metric with signal.
  Round 2's headline 1.000 was a property of the clean render, not of the
  model: the view is white-background, fixed-column, noise-free, 20px type,
  and the adapter saw 3,881 examples of that exact layout.
- **Hypothesis tested and rejected: the scan augmentation is not the cause.**
  Field accuracy vs `difficulty` (which drives rotation, blur, speckle and
  hand-stamps) is **r = -0.053** over 50 tasks — flat across bands: 0.859
  (<0.30, clean) / 0.862 (0.30-0.55) / 0.854 (0.55-0.80) / 0.834 (0.80+).
  The worst task in the set (0.150 accuracy, 17 FP) has difficulty **0.24**,
  i.e. almost no augmentation. FP/task does rise with difficulty (3.85 ->
  6.38), but accuracy does not. SOV line count does not explain it either
  (r = +0.218, weakly *positive*; the worst task has 6 lines).
- Distribution: min 0.150, p25 0.875, median 0.923, p75 0.975, max 1.000;
  7/50 tasks at 1.000, 20/50 below 0.90; 257 FP total, max 20 on one task.
  The mean is dragged by a tail of whole-block misreads, not by uniform
  degradation — median 0.923 is the more representative figure.
- Remaining candidate cause (untested): type size after downscale. The
  official scan is 760x900 at 14px; `IMAGE_MAX_SIDE=768` scales the long
  edge by 768/900 = 0.853, so the glyphs reach the model at ~12px, against
  ~20px on the view. That is a resolution/---layout mismatch, not noise.
- Known gap this exposed: `field_accuracy` records only a hit rate, not
  *which* fields missed, so the whole-block failures cannot be diagnosed
  from the stored rows. Storing per-field misses is the cheapest next
  instrument.
- Enabling changes (the harness could not express this experiment):
  `--render {view,official}` added to `benchmark_eval` **and** to
  `dataset_builder`/`train` — both hardcoded the view whenever the target
  was extract, so neither evaluating nor training on the scan was possible.
  Verified end-to-end: `render=view` -> 768x768, `render=official` ->
  760x900, and the running job's cmdline carries `--render official`.
- Also fixed while running frontier probes:
  (a) `_default_post` sent no `User-Agent`; Cloudflare-fronted gateways
  (opencode.ai/zen) reject that with `403 "error code: 1010"` before the
  request reaches the provider, which reads as an auth failure and is not.
  (b) HTTP timeout is now `PLUMB_HTTP_TIMEOUT` (default 120s); reasoning
  frontier models exceed 120s on a full G702/G703 image.
  (c) **Normalization bridge widened.** `qwen3.8-max` scored a fake 0.000
  recall because every exception it emitted was dropped pre-scoring: `_norm`
  did not fold `_`/`-` to spaces, and `_SEVERITY_ALIASES` had no
  `major`/`minor`, so a correctly-typed `arithmetic` exception was discarded
  on its *severity*. Added those plus `tie_out`, `waivers`,
  `duplicate_line_item`, `line-item arithmetic`. Unknown types still fail
  closed (`alteration` -> None) rather than guessing. Without this, a
  frontier row would measure the bridge, not the model.
- 80 model tests green.
- Next: retrain on the official scan (`--render official`, 3881 x 1ep) is
  running; re-eval will say whether the gap is a training-distribution
  artifact or a real capacity limit. If precision stays near 0.17 after
  training on the right images, that is the more interesting finding.

## 2026-12-01 — Refinement R1 — `make validate` could not fail, and did not run on Linux
- Decision: `make sync` guards `chflags` behind `uname = Darwin`; `make
  validate` drops the leading `-` on the model, eval and curriculum lines;
  `curriculum` declares `plumb-model` (path source), which
  `plumb_curriculum/textdata.py` imports; `.python-version` pins 3.12;
  `.github/workflows/ci.yml` runs the four suites and the artifact freshness
  checks on Ubuntu.
- Evidence (before, commit 66cffa6, Ubuntu): `make sync` exits on its first
  line (`chflags: command not found`). With that guarded and the `-` removed,
  `make validate` exits 2: forge 25 passed, model 80, eval 7, curriculum
  2 failed / 69 passed / 1 skipped (`ModuleNotFoundError: No module named
  'plumb_model'`, `textdata.py:83`). The two failures had been hidden by the
  ignored exit status.
- Evidence (after, with the tests added in R2–R6): `make sync && make
  validate` exits 0 — forge 41 passed, model 80, eval 18, curriculum 80
  passed / 1 skipped / 0 failed. Negative control: a failing assertion added to
  `eval/tests/test_harness.py` makes `make validate` exit non-zero.

## 2026-12-01 — Refinement R2 — floors and verdict accuracy (`docs/FLOORS.json`)
- Decision: `plumb_forge.score.summarize` also returns `verdict_accuracy`
  (predicted FLAG iff parsed and at least one exception emitted; unparseable
  is wrong), `flag_rate` and `n_emitted`. `eval/plumb_eval/floors.py` scores
  nine model-free predictors on the seed-777 benchmark; `make floors` writes
  `docs/FLOORS.json`, `make floors-check` fails if it is stale, and
  `eval/tests/test_floors.py` regenerates the first 200 tasks and requires
  equality.
- Rationale: severity-weighted recall, the headline metric, is maximised by
  emitting every type. No table in the repo carried that row, so no model
  number could be read against it.
- Evidence (n=1000, 770 FLAG): flag every type — sw-recall 1.000, HIGH 1.000,
  precision 0.112, 7.99 FP/task, verdict accuracy 0.770. Flag every HIGH
  type — 0.594 / 1.000 / 0.112. One random type — 0.125 / 0.132 / 0.122.
  Always PASS — 0 emitted, verdict accuracy 0.230. A rule that reads only
  the contract context and never the form — sw-recall 0.226 at precision
  1.000. An oracle that reads only the first and last schedule line keeps
  0.992 of the severity weight: MATH_ERROR is injected on line 1 in 118 of
  118 tasks, PERCENT_OVERSTATED on line 1 in 112 of 112, OVERPAYMENT on the
  last line in 110 of 116.
- Kept as is: precision is still 1.0 when nothing is emitted (CONTRACTS §4
  wording unchanged); `n_emitted` is what exposes that case, and the README
  prints "n/a (0 emitted)". Changing the value to null is an operator
  decision because stored result files carry the 1.0.
- Not done: position randomisation of injections. It changes task content
  and therefore seed-777 signatures; the audit and the first/last-line
  oracle are recorded as the standing measurement of the shortcut.

## 2026-12-01 — Refinement R3 — benchmark v0.2: gold corrected figures at cent precision
- Decision: `verify.py` prints every gold money figure with `.2f`
  (`_money`), never `:g`. `BENCHMARK_VERSION = "0.2"`. `verify.regold`
  refreshes stored gold from the oracle; `plumb_eval.harness.load_tasks` and
  `plumb_model.benchmark_eval` call it, so a v0.1 file is scored against
  v0.2 gold. `regold` changes free text only: it raises (or, for the generic
  harness, leaves the task untouched and warns) when stored exception types
  differ from the oracle's.
- Rationale: the Round 3 entry fixed `:g` in `render_app` and regenerated
  images; the same defect was still in the gold strings. `:g` keeps six
  significant digits, so a gold "corrected" of 71094.29 was stored as
  "71094.3", and `_corrected_match` (tolerance 0.005) then rejects the true
  value.
- Evidence (frozen in `docs/artifacts/FLOORS.v0.1.json`, commit 66cffa6):
  650 of 780 monetary gold figures rejected the independently recomputed
  true value (CO_EXCEEDED 74/100, MATH_ERROR 60/118, OVERPAYMENT 114/116,
  PRIOR_PAYMENT_ERROR 106/114, RETAINAGE_ERROR 74/104, TOTAL_MISMATCH
  111/112, WAIVER_MISSING 111/116). A predictor emitting the right types
  with cent-exact recomputed figures scored corrected-figure exact match
  0.289. After (`docs/FLOORS.json`): 0 of 780 rejected; the same predictor
  scores 1.000. A predictor that rounds money to whole dollars scored 0.475
  under v0.1 gold and scores 0.165 now — the old gold was rewarding
  rounding.
- Unchanged, verified: the SHA-256 over all 1,000 task signatures
  (`c14a92a8…65daa`) and over all image hashes (`2f9d4c4a…472ae`) is
  identical before and after; every other floor metric is identical. Task
  content, exception types, severities and images did not move.
- Affected stored numbers (not edited; caveat keys added): every
  `corrected_figure_exact_match` in `PATH_A_RESULTS.json`,
  `ROUND2_RESULTS.json`, `ROUND3_RESULTS.json`, the dataset card `exact`
  column and the blog. They were scored against v0.1 strings. Path A rows
  store no prediction text, so they cannot be re-scored. The Hub `benchmark`
  config is still v0.1; re-uploading is an operator action.
- Known remaining exposure: training-data builders
  (`model/.../dataset_builder.py`, `train.py`, `curriculum/.../textdata.py`)
  read stored `expected` and do not regold. Train files generated before
  this change teach `:g` figures; regenerate them before the next SFT run.

## 2026-12-01 — Refinement R4 — Path A: committed rows, paired differences
- Decision: the per-task score rows of the three full-size Path A evals are
  committed under `docs/artifacts/path_a/` (prediction-free; source SHA-256
  in `MANIFEST.json`). `curriculum/scripts/reproduce_path_a.py` (`make
  path-a`) rebuilds the point estimates and the published intervals from
  them and adds a paired bootstrap over tasks, Holm adjustment over the 18
  comparisons, and verdict accuracy against always-FLAG. Output:
  `docs/PATH_A_PAIRED.json`.
- Evidence, reproduction: point estimates equal `PATH_A_RESULTS.json`
  `rows_full_size` to three decimals; per-arm intervals equal
  `cis_95_bootstrap_10k_seed11` to three decimals.
- Evidence, paired (10,000 resamples, seed 11, n=1000):
  blend − hand-seeded: sw-recall +0.016 [−0.015, 0.047], p 0.32; HIGH
  recall +0.029 [−0.018, 0.076], p 0.24; precision +0.066 [0.035, 0.097];
  exact match +0.050 [0.028, 0.073]; verdict accuracy −0.051 [−0.072,
  −0.029].
  hand-seeded − Ornith: sw-recall +0.077 [0.032, 0.122]; HIGH recall +0.049
  [−0.018, 0.119], p 0.17; precision +0.197 [0.165, 0.229].
  Verdict accuracy minus always-FLAG (0.770): hand-seeded +0.001 [−0.010,
  0.012]; Ornith −0.002 [−0.005, 0.000]; blend −0.050 [−0.074, −0.026].
  The arms flag 0.926 / 0.996 / 0.783 of PASS tasks.
- Reading: "Blended wins every metric" (the 2026-08-21 Path A entry above,
  left as written, and `curriculum/README.md`, corrected) is not supported.
  The blend's gain over hand-seeded is in precision and exact match; recall
  does not separate; on the PASS/FLAG decision no arm separates above
  answering FLAG every time and the blend is below it. One training seed
  per arm and 58 more training tasks in the blend remain uncontrolled, so
  even the precision gain is one draw of a size-confounded comparison.
- Controls (`curriculum/tests/test_reproduce_path_a.py`): identical arms
  give difference 0 and interval [0, 0]; raising one task's recall gives a
  positive difference with lower bound ≥ 0; misaligned rows raise.

## 2026-12-01 — Refinement R5 — contamination monitor that can fail
- Decision: `plumb_forge.contamination` recomputes signatures from content
  (the stored `signature` field is never trusted) and adds a near-duplicate
  rule: same structural key (exception types, state, line count, line
  descriptions, difficulty decile) **or** same shape with every money field
  within $100. `benchmark` checks before writing and refuses on a missing
  train file, on exact overlap, or on a near-duplicate. `leakprobe` plants
  one-cent copies and a stale-signature verbatim copy and must catch them.
  CONTRACTS §5 revised accordingly.
- Why the old monitor could not fail: (1) `benchmark` wrote the file and
  then reported `train_overlap=0` when the train file did not exist;
  (2) exact SHA-256 misses a one-cent change by construction; (3) lookup
  used the stored field, so a verbatim copy with a stale signature passed.
- Evidence (`docs/CONTAMINATION_AUDIT.json`, `forge/scripts/
  contamination_audit.py`), candidate keys compared before choosing:
  - template key (types, state, line count): flags 427 / 48 / 457 of 1,000
    benchmark tasks against the clean hand-seeded / Ornith / blended train
    sets. Useless as a gate; kept as a reported rate.
  - money rounded to $100 buckets: 0 false alarms, but catches 22 of 50
    one-field +$50 copies and 0 of 50 all-field ±$50 copies (bucket
    edges). Rejected.
  - adopted rule: 0 exact and 0 near-duplicates on all three published
    train sets and on 2,000 fresh seed-7 tasks; 450 of 450 planted
    near-copies caught across one-field, all-field-jitter and
    renamed/restated modes at $0.01, $1 and $50; 50 of 50 stale-signature
    verbatim copies caught, against 0 of 50 for the stored-field lookup.
- Limits: a copy perturbed by more than $100 on some field *and* renamed
  is not caught. The `split` command still gates on exact overlap only.
  Template overlap of 43–46% for the larger train sets means the benchmark
  measures generalisation across amounts within seen templates, not across
  templates; the dataset card now says so.
- Behaviour change: `make bench-gen` fails without `forge/data/train.jsonl`.
  The existing test `test_benchmark_partition_and_overlap` asserted exit 0
  with a nonexistent train path; it now passes `--allow-missing-train` and
  asserts the `UNCHECKED` label, and the refusal is pinned in
  `forge/tests/test_contamination.py`.

## 2026-12-01 — Refinement R6 — README status is generated; unsupported claims removed
- Decision: the README Status block is rendered from `docs/FLOORS.json`,
  `docs/PATH_A_PAIRED.json`, `docs/ROUND3_RESULTS.json` and
  `docs/CONTAMINATION_AUDIT.json` by `eval/scripts/render_status.py` (`make
  status`); `eval/tests/test_claims.py` requires the block to equal a fresh
  render and bans "beats frontier", "wins every metric" and
  "research-verified".
- Removed or rewritten: the headline (the 27B model is untrained and no
  frontier model has been scored on the full benchmark); "P0 scaffold
  (current)"; "50-state" (the registry has four entries); the uncited
  rejection-rate and competitive-gap sentences; `curriculum/README.md` "GO
  … beats the uniform baseline" (n=10 and n=8 proposals against n=60 mock).
- Note: entries above cite commits `4955014` and `b853788`; neither is an
  object in the published history. They are left as written.

## 2026-12-01 — Refinement R7 — third scoring path re-golded; `benchmark_version` on every scored row; blog and model cards corrected
- Amends R3. R3 said a v0.1 file "is scored against v0.2 gold" and listed
  `curriculum/.../textdata.py` only as a training-data builder. That was
  incomplete: `textdata.build_eval_records` is a scoring path. It copied
  the stored `expected` into `expected_forge`, and
  `curriculum/scripts/mlx_eval_text.py` scores against that field. The
  verifier measured 707 of 1,000 records built from the Hub benchmark still
  carrying v0.1 gold (campaign report `verification-plumb.md`, problem 1).
  R3's text is left as written.
- Evidence, re-measured in this pass on the Hub `data/benchmark.jsonl`
  (sha256 `8467f983…3046`, n=1000; not a committed artifact - the command
  is in the campaign's `corrective-plumb.md`): `build_eval_records` at
  `0b06164` wrote 707 of 1,000 records whose `expected_forge` differs from
  a fresh oracle run, and a predictor emitting the oracle's own cent-exact
  verdict scored corrected-figure exact match 0.2893 against them. After
  this change: 0 of 1,000 differ, 707 reported as re-golded, the same
  predictor scores 1.0, and all 1,000 records carry
  `benchmark_version: "0.2"`.
- Decision 1: `build_eval_records` calls `verify.regold` before writing, so
  `expected_forge` is the oracle's verdict. Stored gold whose exception
  types differ from the oracle's raises and no file is written (same rule
  as `plumb_model.benchmark_eval`). The three scoring paths are now
  `harness.load_tasks`, `benchmark_eval.run_benchmark` and
  `build_eval_records`; CONTRACTS §6 names them.
- Decision 2: `plumb_forge.version` holds `BENCHMARK_VERSION`, `stamp` and
  `require_current`. Stamped: every eval record from `build_eval_records`;
  every row appended by `benchmark_eval.run_benchmark` (verdict, extract
  and parse-miss rows) and its returned summary; every `per_prediction` and
  `results_accum` row and the top level of the `mlx_eval_text.py` artifact
  (`plumb_curriculum.evalrun`); the `plumb_eval score` table.
  Refused with `BenchmarkVersionError`: eval records without the current
  stamp; resuming a `benchmark_eval` results file or an `mlx_eval_text`
  artifact with rows of another version or unstamped rows.
- Behaviour change: results files and eval-record files written before
  this entry are unstamped and can no longer be resumed or scored; rebuild
  the records and start a new output file. The existing test
  `test_resume_appends_only_missing` hand-wrote an unstamped checkpoint row
  and expected a resume; it now writes a stamped row, and the refusal of
  the unstamped and the v0.1 row is pinned in
  `test_resume_refuses_rows_of_another_benchmark_version`.
- Not stamped, on purpose: prediction files written by
  `plumb_eval.harness.run_predictor` hold predictions, not scores, and are
  scored on load against re-golded tasks. The committed Path A rows
  (`docs/artifacts/path_a/`) are verbatim copies of v0.1-era Hub artifacts
  with hashes in `MANIFEST.json`; they stay byte-identical and unstamped,
  and their caveat (v0.1 exact match) stays where R3/R4 put it.
- Decision 3, prose: `docs/blog-ornith-curriculum.md` carried the reading
  R4 withdrew (the blend ahead of both other arms on every metric). It now
  has a dated correction at the top and the affected sentences are
  rewritten around `docs/PATH_A_PAIRED.json`, including verdict accuracy
  0.771 / 0.768 / 0.720 against always-FLAG 0.770 and the task counts
  behind it (blend: 180 of 230 PASS tasks flagged, 100 of 770
  exception-bearing tasks with nothing emitted; hand-seeded: 213 and 16;
  from the committed rows). The three model cards gain a verdict-accuracy
  column, the paired differences and a v0.1 label on `exact`; the blended
  card no longer recommends itself. `README.md` and `docs/methodology.md`
  no longer assert an unsourced ReconForge result against a frontier
  model; `methodology.md` also loses a local filesystem path.
  `docs/PATH_A_RESULTS.json` is not edited (its `addendum_2026_12_01`
  already carries the caveat).
- Gate: `eval/tests/test_claims.py` rebuilds every figure quoted in the
  corrected blog passages and model cards from `PATH_A_PAIRED.json`,
  `FLOORS.v0.1.json` and the committed rows, and bans the withdrawn phrases
  (`status.BANNED_PROSE`) in the blog, the model cards, `methodology.md`
  and both READMEs.
- Controls: reverting the `regold` call makes
  `test_build_eval_records_regolds_a_v01_file` fail; removing `stamp` from
  `run_benchmark.emit` makes the row-version tests fail (both run in this
  pass, recorded in the campaign's `corrective-plumb.md`).
- Still open: no model was run in this pass; no frontier-model result
  exists for the full benchmark; training-data builders still read stored
  `expected` (R3, unchanged); the Hub `benchmark` config, Hub model cards
  and the published blog are not updated by this commit - the files here
  are the sources, and pushing them is an operator action.

## 2026-12-02 — Refinement R8 — protocol freeze: position twin (benchmark v0.3), cue floors, shortcut gap, ten-seed trained baseline
- Status: **protocol, written before any score on v0.3 exists.** This entry
  is committed before the floors, the gap or any training run is computed
  on the v0.3 file. Results go in a later entry (R9). A change to anything
  below after this commit is a deviation and is recorded as one in R9.
- Not a blind pre-registration: the design comes from probes that earlier
  review teams ran in `/tmp` on two other position seeds, and their numbers
  were read before this entry was written. This is an in-repo replication on
  a new position seed with the reading fixed in advance. The forecasts from
  those probes are stated below so the result can be compared with them.
- Question: does benchmark v0.2 distinguish a checker from a position
  reader, and can the repo measure the difference with a locally trained
  baseline and a full effort record?
- Decision 1, twin: `plumb_forge.generate` gains a position mode. Fixed
  mode (default) is v0.2, unchanged. Random mode draws the line of a
  MATH_ERROR, OVERPAYMENT and PERCENT_OVERSTATED injection and the source
  and insertion index of a DOUBLE_COUNT line from a separate
  `random.Random(position_seed)`; MATH_ERROR and OVERPAYMENT never share a
  line; the main stream is untouched. Random-mode tasks carry
  `benchmark_version: "0.3"` and `position_seed`. Benchmark seed 777,
  n=1000, position seed **303**.
- Decision 2, identity gates (checked before this commit, no score
  involved): the v0.2 task file is byte-identical to the pre-change file
  (sha256 `dd118700497aa1096c2216a5392b3ee0ce6b31289f32b5e88dcfce78bfaa1cbe`,
  2,002,838 bytes); v0.3 has the same 1000 task ids in the same order and
  the same gold type multiset on 1000 of 1000 tasks; 367 of 1000 tasks
  differ in content. Signature and image digests of v0.2 must equal the
  committed `docs/FLOORS.json` values; a test pins this.
- Decision 3, floors on both files: the existing rows plus three cue rule
  sets — five position-tied cues with no arithmetic; the same plus one
  line-1 subtraction (labelled as arithmetic); five position-blind cues.
  The comparator for a model row is the best model-free row on the same
  file, not always-FLAG.
- Decision 4, shortcut gap: metric on v0.2 minus metric on v0.3 for the
  same predictor, paired by task id, percentile bootstrap over tasks,
  10,000 resamples, numpy seed 11, for severity-weighted recall and verdict
  accuracy. Positive controls: `oracle_first_last`, `cues_position_fixed`.
  Negative controls: `oracle`, `flag_all`, `context_only`,
  `cues_position_blind`.
- Decision 5, trained baseline: a 2-layer transformer encoder over
  per-line feature slots (d=64, 4 heads, feed-forward 128, no dropout; 8
  features per line, 11 summary features; 9 sigmoid outputs, threshold 0.5),
  60 epochs, batch 50, 1,200 steps, AdamW (weight decay 0.01), OneCycleLR
  max 2e-3, one thread. Two arms: `pos` (learned front and back position
  embeddings) and `nopos` (none; permutation-invariant control). Two
  training files: seed 4242, n=1000, fixed positions, and the same with
  position seed 304. Model seeds 0–9. 40 runs. No hyperparameter search,
  no early stopping, no model selection; seed 777 is never used for
  training or for any choice. Scored with `score_predictions` and
  `summarize` on v0.2 and v0.3. Interval: two-level percentile bootstrap
  over seeds and tasks, 10,000 resamples, numpy seed 11.
- Decision 6, contamination: `plumb_forge.contamination.report` for both
  training files against both benchmark files must read 0 exact and 0
  near-duplicate, or no trained row is reported.
- Reading, fixed now:
  - Every negative-control gap is exactly 0 and both positive-control
    intervals exclude 0 → the instrument is valid; continue.
  - Any negative-control gap is not 0 → the twin is not a pure position
    change; v0.3 is not shipped and nothing below is reported as a result.
  - `pos` trained on fixed positions has a gap interval excluding 0 and
    `pos` trained on random positions has one including 0 → the probe
    result replicates on a versioned file; the gap is the result.
  - `pos`/fixed gap interval includes 0 → it does not replicate. The null
    is published. No further seeds, no other architecture.
  - v0.2 and v0.3 order the two `pos` arms oppositely with both
    contrast intervals excluding 0 → v0.2 alone mis-ranks; stated in the
    README status block.
- Forecasts from the probes (other position seeds; not results):
  first/last share of line-level gold about 0.29 to 0.35 on v0.3 (0.983 on
  v0.2); `oracle_first_last` severity-weighted recall about 0.74 to 0.77
  (0.992 on v0.2); `pos`/fixed gap about 0.10.
- Scope limits, stated before the result: the trained baseline reads
  hand-built numeric slots, including the residual of each line's
  this-period check; it is not a language model and says nothing about
  what one would do. v0.3 removes the position shortcut only: the
  position-blind cues are untouched and are handled by comparator, not by
  generator. Gold is still `verify()` output on synthetic forms. No model
  API is called and no frontier-model result is produced.

## 2026-12-02 — Refinement R9 — results of the R8 protocol: the position shortcut is measurable, and v0.2 alone mis-ranks
- Status: **result.** Protocol frozen in R8 (commit `1171031`) before any
  score on v0.3 existed. Files: `docs/FLOORS.json` (v0.3 block),
  `docs/SHORTCUT_GAP.json`, `docs/TRAINED_BASELINE.json`,
  `docs/artifacts/trained_baseline/` (stored predictions, data record,
  effort per run). Regenerate: `make floors`, `make gap`,
  `make trained-baseline`. CI checks all three against a fresh run.
- Twin: line-level gold on the first or last line is 340 of 346 on v0.2
  and 124 of 346 on v0.3 (0.983 and 0.358; forecast 0.29 to 0.35, so the
  observed share is just above the forecast range and under the 0.45 gate).
  Stored gold equals a fresh oracle verdict on 1000 of 1000 v0.3 tasks.
- Instrument: valid by the R8 rule. All four negative controls (`oracle`,
  `flag_all`, `context_only`, `cues_position_blind`) score identically on
  every task of both files. Both positive controls have intervals excluding
  0: `oracle_first_last` severity-weighted recall 0.992 → 0.770, gap +0.222
  [0.194, 0.251] (forecast for the v0.3 value: 0.74 to 0.77);
  `cues_position_fixed` 0.511 → 0.265, gap +0.247 [0.221, 0.274].
- Cue floors on v0.2 equal the review probe's values (0.5115 / 0.722,
  0.6686 / 0.812, 0.5194 / 0.722; precision 1.0 each). The best model-free
  row by verdict accuracy is the cue set with one subtraction on v0.2
  (0.812) and always-FLAG on v0.3 (0.770).
- Trained baseline, 40 runs, mean over 10 seeds, severity-weighted recall
  v0.2 → v0.3 and gap with the seed-and-task interval:
  - `pos`, fixed-position training: 0.694 → 0.598, gap +0.096
    [0.076, 0.119] (forecast about 0.10). Per-seed gaps 0.059 to 0.158, all
    positive.
  - `pos`, random-position training: 0.665 → 0.666, gap −0.001
    [−0.010, 0.007].
  - `nopos`, fixed: 0.699 → 0.695, +0.004 [−0.001, 0.009]. `nopos`,
    random: 0.698 → 0.698, −0.001 [−0.005, 0.004].
- Reading, by the R8 table: the probe result replicates on a versioned
  file. Random-minus-fixed training for the `pos` arm is −0.029
  [−0.042, −0.016] on v0.2 and +0.069 [0.046, 0.094] on v0.3: the two files
  order the two models oppositely with both intervals excluding 0, so v0.2
  alone mis-ranks them. Stated in the README status block.
- Where the loss sits (descriptive; not in the R8 reading table): for
  `pos`/fixed, mean recall by type v0.2 → v0.3 is MATH_ERROR 0.955 → 0.542,
  PERCENT_OVERSTATED 0.930 → 0.318, OVERPAYMENT 0.992 → 0.952. The
  aggregate gap understates the per-type loss because severity weights
  dilute it.
- Negative results, kept:
  - On v0.2 no trained cell is above the best model-free row on verdict
    accuracy (differences −0.018 to −0.005; the `pos`/random interval
    [−0.036, −0.001] is below 0). A 78,857-parameter trained model does not
    beat the six-rule cue set there.
  - On v0.3 the two `nopos` cells are above always-FLAG on verdict accuracy
    (+0.031 [0.001, 0.061] and +0.037 [0.008, 0.067]); both `pos` cells
    have intervals including 0. The lower bounds are close to 0.
  - Severity-weighted recall of every trained cell (0.60 to 0.70) is below
    always-FLAG (1.0) by construction; precision is 0.75 to 0.81.
- Effort, observed: 40 runs, 911 CPU-seconds for training plus inference
  (15.0 to 32.4 s per run, one thread, four processes in parallel, longest
  process 278 s wall), peak memory 453 MB, no GPU, no model API call,
  external cost USD 0, zero human labels. Data: two training files of 1000
  tasks each (seed 4242; never seed 777) and the two benchmark files; 0
  exact and 0 near-duplicate overlaps in all four train/benchmark pairs;
  template overlap 0.751. Per-run records are in the `runs-*.json` files.
- Deviations from R8 and things R8 did not say:
  - None in the recipe, seeds, position seeds, bootstrap or reading rules.
  - `docs/TRAINED_BASELINE.json` is a re-score of stored predictions.
    Retraining is not part of the check, and bit-identical retraining on
    another machine or torch build is not claimed.
  - `oracle_rounded` (not a named control) has a gap of −0.0008: it rounds
    gold figures, and different lines carry different figures.
  - The twin is not a minimal edit of a v0.2 task. Moving a duplicated or
    overstated line changes the totals that derive from it, so contract
    sums differ in some of the 367 changed tasks. The gold type multiset,
    ids, difficulty, state and line count are equal on 1000 of 1000.
  - The per-type recall table and the verdict-accuracy-minus-floor
    intervals are descriptive additions; no reading rule depends on them.
  - Scored-row versioning now follows the task file: `run_benchmark`,
    `build_eval_records` and the eval table stamp the version of the tasks
    they read; a file mixing versions is refused; `compare_curricula.py`
    refuses artifacts of different versions. The Path A eval stays pinned
    to v0.2 and refuses v0.3 records.
- What this does not show: anything about a language model. The baseline
  reads numeric slots that include each line's this-period residual. No
  local or hosted language model has been scored on v0.3, and no
  frontier-model result exists. The position-blind cues still reach
  verdict accuracy 0.722 on v0.3; v0.3 removes one shortcut, not all.
- Not done in this round: the provider run recorder (prompt hash, seed,
  cost, raw output per call) and any real-model run.

## 2026-12-02 — Refinement R10 — protocol freeze: run recorder, text payload with the full taxonomy, rule-program ceiling, located scoring, and a zero-shot open-weights row on v0.2 and v0.3
- Status: **protocol, committed before any model completion on a seed-777
  task exists.** Results go in R11. A change to anything below after this
  commit is a deviation and is recorded as one in R11.
- Not a blind pre-registration. Before this entry was written: the round-0
  review reported that a short Decimal program solves the text track and
  that the scorer ignores line and verdict string; and one smoke run of the
  prompt below was made on **training-split** tasks (seed 4242, position
  seed 304; never seed 777) to measure throughput. Three completions were
  read from it; all three were a fenced `{"verdict": "PASS", "exceptions":
  []}` from the 1.5B model, at 18 to 113 s per call on a shared 8-vCPU host.
- Question: what does a small open-weights language model score, zero-shot,
  on the text track of benchmark v0.2 and its position twin v0.3, next to
  the model-free floors and a rule program that reads the same text?
- Decision 1, payload and prompt (`eval/plumb_eval/textpayload.py`,
  `PROMPT_VERSION = "text-v1"`): the user turn prints every field the oracle
  reads, including prior cumulative per line, retainage rate, change orders
  and waiver coverage, at cent precision and without truncation. The system
  turn lists the nine taxonomy ids, the severity of each, the rule each
  stands for and the allowed `line` values. System prompt sha256
  `228d485543b6d1dc475b9def5e7debf734a4f1922e76bf31d9a4362d27370d2c`. The
  prompt is not revised after a seed-777 completion has been read.
- Decision 2, run recorder (`eval/plumb_eval/recorder.py`, schema
  `plumb.run_record/1`): one record per prompt with the raw completion,
  prompt sha256, task id, benchmark version(s), task signature(s), model
  file sha256 and size, decoding settings, runtime, thread count, CPU model,
  token counts, wall and CPU seconds. No score is stored. The generating
  process (`eval/scripts/lm_generate.py`) imports no benchmark code and
  reads a prompts file with no gold in it.
- Decision 3, parsing: the first JSON object in the completion; `verdict`
  exactly PASS or FLAG; every exception with a taxonomy `type` and a valid
  `severity`. Anything else is a parse miss and scores as one. No repair.
- Decision 4, models: `Qwen/Qwen2.5-0.5B-Instruct-GGUF` at revision
  `9217f5db79a29953eb74d5343926648285ec7e67`, file
  `qwen2.5-0.5b-instruct-q4_k_m.gguf`, sha256
  `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`; and
  `Qwen/Qwen2.5-1.5B-Instruct-GGUF` at revision
  `91cad51170dc346986eccefdc2dd33a9da36ead9`, file
  `qwen2.5-1.5b-instruct-q4_k_m.gguf`, sha256
  `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`. Both
  digests were checked against the Hub's LFS object ids. Apache-2.0, public,
  no token. Greedy decoding (temperature 0, top-k 1), max 256 new tokens,
  context 4096, seed 0, llama-cpp-python 0.3.38, 4 threads per process, CPU
  only. No fine-tuning, no few-shot examples.
- Decision 5, sample: task ids ordered by sha256 of `plumb-r10:<task_id>`
  (digest of the ordered id list
  `22c19b7bd51ae07daff2560ac0aa44b6a5eaff784e7c0a320fa81337a857091a`).
  The 0.5B model takes the first 200 ids, the 1.5B model the first 100, on
  both versions; a task identical in v0.2 and v0.3 is one prompt and is
  answered once (greedy decoding). Calls are made in that order.
  **Stopping rule:** no new call starts after 2026-12-02 19:20:00 UTC (unix
  1796239200). The analysed sample is the longest prefix of the order
  answered on both versions; its length is reported, and so is the planned
  length. The clock, not any score, ends the run.
- Decision 6, rule-program ceiling (`eval/plumb_eval/rule_program.py`):
  parses the text payload only, applies the nine checks in `Decimal` with
  half-up rounding. Scored on all 1000 tasks of each version. Every task
  where it disagrees with the oracle is listed.
- Decision 7, located scoring (`plumb_forge.score.score_located`): an
  expected exception is located when one distinct prediction has the same
  type, the same severity and the same `line` up to case and whitespace.
  Also reported: accuracy of the `verdict` string and its consistency with
  the exception list. The CONTRACTS §2 metrics are not changed; these are
  additional columns.
- Decision 8, analysis: on the analysed sample of each model and version,
  the CONTRACTS §2 metrics and the located metrics for the model,
  `always_pass`, `flag_all`, `cues_position_fixed`, `cues_position_blind`,
  the rule program and the oracle. Paired difference model minus
  `cues_position_blind` (the best position-free cue floor) on
  severity-weighted recall and verdict accuracy; shortcut gap (v0.2 minus
  v0.3) per model. Percentile bootstrap over tasks, 10,000 resamples, numpy
  seed 11. Two-sided bootstrap p-values for the family of eight
  model-minus-floor contrasts (2 models x 2 versions x 2 metrics) and the
  four gap contrasts, Holm-adjusted across all twelve.
- Reading, fixed now:
  - Model-minus-floor interval entirely below 0 after Holm → the model is
    below a five-comparison rule set on that file; stated in the README.
  - Interval includes 0 → not separated at this sample size; stated so.
  - Interval entirely above 0 → the model beats the cue floor; the rule
    program is then the remaining comparator.
  - A shortcut-gap interval that excludes 0 → the zero-shot model is
    position-sensitive without training on fixed positions; reported.
  - Rule program at or above 0.99 severity-weighted recall with precision
    at or above 0.99 on both files → the text track is solved by parsing
    and arithmetic; the README says so beside every text-track row.
- Forecasts (from the round-0 probe and the training-split smoke; not
  results): rule program about 0.999 recall, precision 1.0; both models
  flag few tasks and sit near `always_pass` on recall; gap intervals
  include 0.
- Scope limits, stated before the result: two small quantised models, one
  prompt, zero-shot, a subsample whose size is set by a clock on a shared
  host. Nothing here says what a larger or trained model would do. The
  image track is not measured. Gold is still `verify()` on synthetic forms.

## 2026-12-02 — Refinement R11 — results of the R10 protocol: two small zero-shot models sit below the cue floor; the text track has a rule-program ceiling; half-cent ties expose float gold

Protocol: R10 above, committed as `9952cdf` before any seed-777 completion
existed. Result file: `docs/LM_ZERO_SHOT.json`, rebuilt from the raw
completions in `docs/artifacts/lm_zero_shot/` by `make lm-row`; `make
lm-row-check` fails when the two differ. No number below is typed: each is in
that file or in the README status block rendered from it.

**What was run.** Two processes, four threads each, on a shared 8-vCPU
machine with other jobs running (load average 18 to 25 throughout). They
started at 18:43:32 UTC and started no call after 19:20:00 UTC, as frozen.

| | planned tasks | analysed tasks (longest prefix answered on both files) | calls recorded | CPU-seconds (observed) | wall-seconds (observed) |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct Q4_K_M | 200 | 44 | 66 | 3917 | 2201 |
| Qwen2.5-1.5B-Instruct Q4_K_M | 100 | 31 | 48 | 4026 | 2202 |

The analysed samples are 22% and 31% of plan. The plan assumed about 20
seconds a call; the median was 28 and 47 seconds under contention. GPU: none.
Hosted API calls: none. External cost: USD 0. Human labels: none. Model
download: none in this session (both files were already on the machine and
their sha256 equal the Hub LFS object ids at the revisions in R10).

**Result 1: both models are below the position-blind cue floor on every
registered contrast.** Severity-weighted recall is 0.000 for both models on
both files. The 1.5B model answered `{"verdict": "PASS", "exceptions": []}`
to all 48 prompts: it is the `always_pass` row. The 0.5B model wrote
`PASS` with no exception 34 times and, on the other 32, named
`CO_EXCEEDED`, and none of those that fall in the analysed sample is a
real exception (precision 0.000, strict or lenient); 29 of the 32
used the verdict string `FAIL`, which is outside the answer format, so the
frozen rule scores them as parse misses (parse rate 0.591). All eight
model-minus-floor intervals lie below 0 with Holm-adjusted p below 0.0024
(the bootstrap's resolution times the family size of 12). By the R10 reading
rule the README says so.

**Result 2: no shortcut gap, and that is uninformative.** All four gap
intervals include 0. A model that finds nothing on either file has nothing
to lose when positions move. This does not show that language models are
position-robust; it shows these two are not reading the form at all at this
prompt.

**Result 3: the rule program.** On all 1000 tasks of each file a program
that reads only the prompt text scores severity-weighted recall 0.9992 /
0.9992, precision 0.9882 / 0.9873, located recall 0.9992 / 0.9992 (v0.2 /
v0.3). The frozen bar for the sentence "the text track is solved by parsing
and arithmetic" was 0.99 and 0.99. Recall clears it; **precision misses it
by 0.002 to 0.003, so that sentence is not written.** The bar is not moved.

**Result 4 (post hoc diagnostic, added after the disagreements were seen):
every disagreement is a half-cent tie.** The program and the oracle disagree
on 13 tasks of v0.2 and 14 of v0.3. In every one the only difference is
`RETAINAGE_ERROR`, and line 2 times the retainage rate ends in exactly half
a cent. The oracle rounds a binary float (`round(x * pct, 2)`), the program
rounds half-up in `Decimal`. On most of these the form carries the float
value and the program flags it; on one (`pay-777-648102890`) the form
carries the half-up value and the oracle flags it. CONTRACTS.md registers no
rounding rule, so the gold on these tasks is decided by float
representation. This is the float-money defect of the round-0 review,
now with a task list. It is recorded in CONTRACTS.md §2 as open. The gold
is not changed in this entry: changing it is a benchmark version bump and
needs its own protocol.

**Post hoc sensitivity, not the registered row.** Reading the 0.5B model's
`FAIL` as `FLAG` gives parse rate 1.000, severity-weighted recall still
0.000, precision 0.000, verdict accuracy 0.432 / 0.477, still below the
floor's 0.818. The strict parse rule changes the parse rate, not the
conclusion.

**Forecasts against outcomes.** Rule program recall about 0.999: held
(0.9992). Rule program precision 1.0: wrong (0.988), for the reason in
result 4. Both models flag few tasks and sit near `always_pass`: held for
1.5B exactly; the 0.5B model is below `always_pass` on verdict accuracy
because of parse misses. Gap intervals include 0: held.

**Deviations from R10.**

- D1. `rule_program.py` as committed in `9952cdf` emitted one `MATH_ERROR`
  per line; the oracle reports the this-period and the balance identity
  separately. Changed to two checks, two exceptions, before any rule-program
  score was computed on any data.
- D2. The prompt files used by the two processes were written by a scratch
  script before `eval/scripts/lm_zero_shot.py prepare` existed. The records
  carry the prompt hash, and `recorder.completion_for` recomputes it from the
  task, so a prompt that differed from `textpayload.messages` would fail
  `make lm-row-check`.
- D3. The aggregate code path was first exercised on placeholder records
  ("I cannot tell.") for six ids, before the run ended. That run printed
  the rule-program result (results 3 and 4) about 30 minutes before the
  model completions were scored. No model completion was read or scored
  before both processes had exited.
- D4. "Interval entirely below 0 after Holm" is implemented as: the 95%
  percentile interval excludes 0 and the Holm-adjusted p is below 0.05.
  Holm-adjusted intervals are not computed.
- D5. Two things in `docs/LM_ZERO_SHOT.json` are post hoc and labelled so
  in the file: `post_hoc_retainage_diagnostic` and
  `post_hoc_fail_read_as_flag`.

**What this does not show.** Nothing about a model larger than 1.5B, about
a fine-tuned model, about few-shot prompting, about another prompt, or about
the image track. The samples are 44 and 31 tasks: enough to separate a
model that scores 0 from a floor at 0.6, not enough to rank two models that
both find something. One decoding setting, one quantisation. The 0.5B
model's result is partly an answer-format failure, which a constrained
decoder would remove; that run has not been done.

**Not done in this refinement** (still open from the round-0 review): Holm
on the trained-baseline family; the image payload still omits prior
cumulative, retainage rate, change orders and waiver coverage; the gold is
still float; the WA registry entry is unchecked against statute; no related
work section; installs are not `--locked`; no tagged release;
`harness.run_predictor` still has no failure handling.

## 2026-12-03 — Refinement R12 — protocol freeze: one larger open-weights model on all 1000 task pairs, R10 rules unchanged, timestamps in the records

Written and committed before any seed-777 completion from this model
exists. R10 and R11 are not edited; this entry adds a model and says what
differs.

**Why.** R11 has two models at severity-weighted recall 0.000 on 44 and 31
tasks. A row at zero on a few dozen tasks does not show that the benchmark
can rank a model that finds something. The open question is whether a
larger open-weights model has recall above zero on the full files, and
where it sits against the cue floor.

**Model selection, on train data only.** Two 3B-class GGUF files were
already on the machine. Each was run on the first forms of
`forge/data/train.seed4242.pos304.jsonl` (seed 4242, position seed 304, the
trained-baseline train split; not seed 777) with the R10 prompt and
decoding settings, 4 threads, both at once. Raw completions:
`docs/artifacts/lm_selection/`. The plan was 24 forms each; the smoke was
stopped by hand at the counts below because the machine was saturated
(load average 18 to 24) and the choice was already clear.

| candidate | forms answered | parse rate | sw-recall | verdict accuracy | CPU-s per call (observed, contended) |
|---|---|---|---|---|---|
| `Qwen/Qwen2.5-3B-Instruct-GGUF` q4_k_m | 13 | 1.000 | 0.059 | 0.615 | 121.7 |
| `bartowski/Llama-3.2-3B-Instruct-GGUF` Q4_K_M | 1 | 0.000 | 0.000 | 0.000 | 215.8 |

The Llama file's one answer repeated the same exception until the 256-token
limit and did not parse. It was dropped: at that cost per call the full
files do not fit the budget. The Qwen file was chosen because it parses
and is cheaper, with recall above zero on 13 train forms (one exception
caught). Thirteen forms do not estimate its recall; they only say it is
not a constant-PASS model. The `cues_position_blind` floor on the same 13
forms scores 0.588. No larger model was tried: a 7B-class file at this
quantisation costs about twice as much per call on this CPU (estimated
from the 0.5B, 1.5B and 3B costs, not measured), and 1367 calls of it do
not fit one round on a shared 8-vCPU machine.

**Frozen.**

- Model: `Qwen/Qwen2.5-3B-Instruct-GGUF` at revision
  `7dabda4d13d513e3e842b20f0d435c732f172cbe`, file
  `qwen2.5-3b-instruct-q4_k_m.gguf`, 2,104,932,768 bytes, sha256
  `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`,
  checked against the Hub's LFS object id. Licence: Qwen Research License
  (research and evaluation use; not Apache-2.0, unlike the R10 models).
  Only its completions are committed, not the weights.
- Unchanged from R10: prompt `text-v1` (system prompt sha256
  `228d4855…0d2c`), the parse rule (decision 3), greedy decoding
  (temperature 0, top-k 1, top-p 1, repeat penalty 1.0), max 256 new
  tokens, context 4096, seed 0, llama-cpp-python 0.3.38, 4 threads per
  process, CPU only, zero-shot, the hash order of decision 5 (digest
  `22c19b7b…091a`), the comparators and the floor (`cues_position_blind`),
  the bootstrap (10,000 resamples, seed 11, tasks as the unit), and the
  reading rule (R11 deviation D4).
- Sample: all 1000 task ids, on v0.2 and v0.3. That is 1367 distinct
  prompts (`lm_zero_shot.py prepare`); a task whose prompt is the same on
  both files is answered once.
- Stopping rule: the run ends when all 1367 prompts are answered, or at
  2026-12-03 22:00:00 UTC (unix 1796335200), after which no call starts,
  whichever is first. The clock, not any score, ends the run. The analysed
  sample is the longest prefix of the hash order answered on both files;
  its length and the planned length (1000) are both reported. If the round
  has to be reported before the run ends, the committed file is the prefix
  at that moment, labelled interim, with the number of calls and the time
  of the last one; no setting is changed on the strength of an interim
  number, and the run continues to its stopping rule.
- Multiplicity: this model's six contrasts (model minus floor on
  severity-weighted recall and verdict accuracy, on each version; the
  v0.2 minus v0.3 gap on both metrics) are one Holm family, `holm_r12` in
  `docs/LM_ZERO_SHOT.json`. R11's family of twelve is not re-adjusted.
- Records: `plumb.run_record/1` plus two fields, `started_at_utc` and
  `finished_at_utc` (ISO-8601, second resolution), on every call. R11's
  records do not have them and are not rewritten.
- Precision in the result table is computed by the scorer that is current
  when the table is built. A change to the precision definition is being
  made on this branch (R13) and applies to this row as to every other.
  Recall, verdict accuracy and the contrasts do not depend on it.

**Deviations from R10's procedure, declared now.**

- P1. Two processes share the prompt list: one takes the even positions of
  the hash order, the other the odd ones, each in order, each with 4
  threads. R10 made calls in order in one process per model. Decoding is
  greedy and each call starts from the prompt alone, so the split changes
  the time taken, not the completions; the two shard files are concatenated
  into `docs/artifacts/lm_zero_shot/completions.qwen2.5-3b-instruct-q4_k_m.jsonl`.
- P2. The run is resumable: `lm_generate.py` skips prompts already in its
  output file and refuses a file from another model, prompt or decoding
  setting. A restart after an interruption is recorded with its time.

**What would count as what.** Recall above zero with a 95% interval that
excludes zero: the benchmark separates this model from the two smaller
ones. Model minus floor below zero after Holm: the model is still beaten
by five comparisons that do no arithmetic. Not separated, or above: stated
as such. Any of these is a result; none is excluded in advance.

**Effort so far (observed).** Selection smoke: 14 calls, 1798 CPU-seconds,
702 wall-seconds, 0 GPU, USD 0, 0 labels, 0 bytes downloaded (both files
were already on the machine).

## 2026-12-03 — Refinement R13 — scorer 2 (repeated types are false positives); benchmark v0.4, the cue twin; decimal retainage rounding from v0.4 on

Three defects from the round-2 review, one entry because they share a
version bump. Artifact: `docs/V04.json` (`make v04`, `make v04-check`, in
CI). No number below is typed; each is in that file.

**1. Scorer 2.** `score_predictions` counted a predicted instance as a
false positive only when no expected exception had its type. One correct
type repeated k times was k true positives, so padding an answer with
copies of a type it had right raised precision. Now a predicted instance
is a true positive only when matched one-to-one with an expected
exception of the same type (HIGH: same severity); the rest are false
positives. `score.SCORER_VERSION = 2`. Recall, verdict accuracy and every
located metric are untouched (they never used this count).
Test: `forge/tests/test_p1p2.py::test_repeating_a_true_positive_type_cannot_raise_precision`
(one true positive plus one phantom is precision 0.5; ten copies of the
true positive plus the phantom was 10/11 under scorer 1 and is 1/11 now).

*Committed numbers that change:* one predictor, `oracle_rounded` (the
oracle run on figures rounded to whole dollars, which emits the same type
on many lines). Its precision and false positives per task move in
`docs/FLOORS.json` and `docs/SHORTCUT_GAP.json`, both regenerated:

| `oracle_rounded` | scorer 1 | scorer 2 |
|---|---|---|
| precision, v0.2 | 0.220517 | 0.15525 |
| false positives per task, v0.2 | 4.825 | 5.229 |
| precision, v0.3 | 0.221416 | 0.155136 |
| false positives per task, v0.3 | 4.828 | 5.239 |

(the scorer-1 column is the file at `a0260ce`; the 100-task prefix blocks
move the same way). Nothing else in those two files differs.
`make path-a-check trained-baseline-check lm-row-check status-check` pass
against the artifacts committed before the change: the cue floors emit
each type at most once per form, and the R11 models caught nothing.
A CO_EXCEEDED answer on a v0.4 form is now also matched one-to-one, which
is why the scorer change comes before the v0.4 numbers.

**2. Decimal retainage rounding, by version.** R11 found 13 (v0.2) and 14
(v0.3) tasks where the retainage product is exactly half a cent and the
float oracle lands a cent under the printed figures. The gold of v0.2 and
v0.3 is **not** changed: every published number on them was scored
against it, and re-labelling 14 tasks would move those numbers with no
record of the old ones. Instead the rounding rule is a property of the
benchmark version (`version.ROUNDING`): "float" for v0.2 and v0.3,
"decimal" (exact product of the printed figures, half-up) from v0.4 on.
`verify.verify_task` picks the rule from the task; `verify(payapp, ctx)`
keeps its old default. On v0.4 the rule program and the gold agree on
every task (`v0.4.rounding.rule_program_disagreements` is empty; on v0.3
it has 14 entries), and 13 v0.4 tasks would be labelled differently by
the float rule.

**3. Benchmark v0.4, the cue twin of v0.3.** On v0.2 and v0.3 a clean
form has `applied_amount == 0.0` on its one change order and
`waiver_amount == current_due`. So "a change order has an applied amount"
identifies CO_EXCEEDED and "waiver differs from the amount due"
identifies WAIVER_MISSING, each with true-positive rate 1.0 and
false-positive rate 0.0, without comparing two amounts. Those are the
first two cues of every cue floor.

v0.4 (`benchmark_tasks(777, 1000, position_seed=303, cue_seed=404)`,
`make bench-gen-v04`) draws from a third stream, `random.Random(404)`,
ten numbers per attempt whatever is injected:

- every form has one or two change orders (a second one on half the
  forms), each with a positive applied amount: 70% to 99% of the approved
  amount, or exactly the approved amount on 10% of them;
- CO_EXCEEDED sets one order's applied amount to 101% to 115% of the
  approved amount, or one cent over at difficulty >= 0.6;
- a clean waiver coverage is above the amount due by up to 25%, or
  exactly equal on 10% of clean forms;
- WAIVER_MISSING sets it to 80% to 99% of the amount due, or one cent
  under at difficulty >= 0.6.

The main stream and the position stream are consumed as in v0.3, so v0.4
has the same task ids in the same order, the same gold exception types
on all 1000 tasks and identical schedule lines on all 1000
(`pairing_with_v0.3`). The G702 summary is identical on 985; the other
15 are half-cent ties, where retainage and the amount due each move by
one cent.

*Measured (`docs/V04.json`).*

| cue (class) | v0.3 TPR − FPR | v0.4 TPR − FPR |
|---|---|---|
| applied amount is not zero (CO_EXCEEDED) | 1.0000 | 0.0000 |
| waiver differs from amount due (WAIVER_MISSING) | 1.0000 | 0.0962 |
| applied differs from approved (CO_EXCEEDED) | 0.0000 | 0.0567 |
| more than one change order (CO_EXCEEDED) | 0.0000 | −0.0933 |
| the rule itself: applied > approved; due > waiver | 1.0000 | 1.0000 |

The best threshold on any single context field (applied amount, approved
amount, number of orders, waiver amount, amount due, cents digits),
fitted and scored on the same 1000 tasks: CO_EXCEEDED 1.0000 on v0.3 and
0.1544 on v0.4, where the same search on shuffled labels has median
0.1189 and 95th percentile 0.1689; WAIVER_MISSING 0.4859 on v0.3 and
0.1703 on v0.4, shuffled median 0.1125, 95th percentile 0.1536 (2% of 200
shuffles reach the observed value). So the waiver amount still carries a
small signal on v0.4, just above what the search finds in noise.

The cue floors as defined flag every v0.4 form, because their two
presence cues fire everywhere: `cues_position_blind` keeps
severity-weighted recall 0.5194 but its precision goes from 1.0000 to
0.2486, false positives per task from 0 to 1.699, and its verdict
accuracy becomes the flag-all rate, 0.770. With the two presence cues
taken out the same floor scores recall 0.2936 and verdict accuracy 0.551
on both versions. The honest floor on v0.4 is therefore one of those two
rows, not the v0.3 figure.

*Acceptance, and when it was written.* |TPR − FPR| <= 0.15 for each of
the four presence cues on v0.4; twin of v0.3; rule program agrees with
gold on every task. All three hold (`acceptance`). The 0.15 bound was
written after a first look at the file, so it is a design check, not a
pre-registered test.

*Design iteration, recorded.* The first draft used wider magnitudes
(clean applied 25%-99% of approved, injected 102%-130%; clean waiver
101%-160% of due, injected 30%-95%). The presence cues were already at
0.0000 and 0.0962, but a threshold on the applied amount alone reached
0.2933 for CO_EXCEEDED and one on the waiver amount 0.3920 for
WAIVER_MISSING. The ranges were narrowed once, to the values above, and
the single-field search with its shuffled-label reference was added to
the artifact so the next such leak fails in the open.

**What v0.4 does not do.**

- It does not make the task hard for a program. The rule for each class
  is one comparison of two printed amounts and still decides it, and
  the rule program names the gold types on every v0.4 task. v0.4
  removes two answers that needed no comparison, nothing more.
- The duplicate-description, percent and negative-balance cues are the
  oracle's own rules for those classes and are unchanged.
- "Partial waiver" here means a coverage that is not the amount due. A
  clean form with coverage *below* the amount due cannot exist under the
  WAIVER_MISSING rule. Multiple waivers per form, conditional waivers and
  waivers through a date are not modelled.
- The image track is unchanged and still does not print change orders or
  waiver coverage.
- No model has been scored on v0.4. The R12 row is on v0.2 and v0.3, as
  declared. v0.2 stays the default version; v0.4 is scored beside it.
- v0.4 has one cue seed. Nothing here says how the cue rates vary across
  seeds.

**4. Corrections to R11, and small additions (all post hoc).** R11's
text is left as written; this is the correction.

- *A wrong sentence.* R11, Result 2, says of the two models "these two
  are not reading the form at all at this prompt". That is true of the
  1.5B model, whose analysed completions are one string
  (`post_hoc_output_dependence.distinct_raw_completions` is 1 on both
  versions). It is false of the 0.5B model: its raw text names
  CO_EXCEEDED on 20 (v0.2) and 22 (v0.3) of the 37 analysed tasks without
  a gold CO_EXCEEDED and on 0 of the 7 with one. Its output depends on
  the form and goes the wrong way. The correct sentence: neither model
  catches anything; one of them answers with a constant.
- *A degenerate interval.* A percentile bootstrap of an all-zero column
  prints [0.000, 0.000]. `LM_ZERO_SHOT.json` now carries, per model and
  version, the number of FLAG tasks with at least one exception caught
  and its Clopper-Pearson interval (0 of 35: upper bound 0.10; 0 of 23:
  0.148). The README prints it beside the bootstrap interval. The
  registered intervals are unchanged.
- *A garbled generated sentence* at the end of the trained-baseline
  paragraph of the README block is fixed in `status.py`.
- *Tests added*: the verdict `FAIL` is a parse miss; the system-prompt
  hash is recomputed and compared with the frozen one; the floor
  constant and the planned sample sizes are pinned; an empty analysed
  prefix returns a count instead of raising.

## 2026-12-03 — R12, deviation P3 (written before the restart): one thread per process, six processes

R12's run started at 2026-12-03T04:07:33Z as two processes of four
threads. It was stopped by hand at 2026-12-03T05:12:06Z with 17 of 1367
prompts answered. The machine is shared and oversubscribed (load average
16 to 30 on 8 cores); a four-thread llama.cpp process on such a machine
spends most of its time waiting for its own threads. The first calls took
30 to 200 wall-seconds; later ones 276 to 998 for the same number of
tokens. At that rate the clock in R12 would end the run near 250 prompts.

Change: the 1350 unanswered prompts, in hash order, are dealt to six
processes of **one thread** each (positions k, k+6, ... of the unanswered
list). Nothing else changes: same model file, prompt, decoding settings,
parse rule, sample order, stopping time, analysis. The 17 records already
written are kept; each record carries its own `threads` value.

What was known when this was decided: the 17 raw completions had been
looked at for token counts and timings. No seed-777 completion had been
scored and no metric computed.

Check that the thread count does not change the answers: four of the
prompts answered with four threads are answered again with one thread,
and the raw completions compared byte for byte. The result goes in the
results entry. If any differs, the one-thread records are discarded and
the run goes back to four threads.

## 2026-12-03 — Refinement R14 — R12 results so far (interim), the thread check, and what the run is doing now

**Status: interim.** The R12 run is still going and stops by its own
rule (every prompt answered, or no call started after 2026-12-03
22:00:00 UTC). This entry is the interim report R12 allows. The numbers
are in `docs/LM_ZERO_SHOT.json` under `models.qwen2.5-3b-instruct-q4_k_m`
and in the README block; they are not typed here, because they change
each time the completions file is extended (`effort_all_recorded_calls`
gives the number of calls and the time the last one finished). When the
run has stopped, a dated entry below this one says so and gives the final
count. Until then every 3B figure is a prefix of the hash order, to be
read with its interval, and none of them is a result about the full
benchmark.

**The thread check failed, and P3 was reversed as written.** Six
one-thread processes ran from 2026-12-03T05:12:20Z to 05:29:05Z. Of the
four prompts answered again with one thread, three gave the same bytes
as the four-thread record and one did not: one thread named three
exceptions where four threads named one. That prompt was then given to a
new four-thread process, which reproduced the four-thread answer exactly.
So the difference is the thread count, not the history of the process.
The 24 one-thread records of benchmark prompts were discarded as P3 said,
and the run went back to two processes of four threads at
2026-12-03T05:29:24Z. The registered file holds four-thread records only
(`eval/scripts/lm_merge_shards.py` refuses a mixed file). All 29 records
of the check are in `docs/artifacts/lm_thread_check/`, and
`eval/tests/test_lm_row.py::test_thread_count_changes_one_greedy_answer_of_four`
recomputes the three-of-four count from them.

What that means for every language-model row here, R11's included:
"temperature 0, top-k 1" does not make the answer a function of the
prompt alone under llama.cpp. The thread count is part of the measurement
and is recorded per call. One differing answer in four is too few to say
how often it happens.

**Cost of keeping four threads.** On this shared machine a four-thread
call costs several times the CPU of a one-thread call for the same
tokens (compare `cpu_s` in the check files with the registered records
of the same prompts). The frozen setting is kept anyway; the price is
that the clock will end the run well short of 1000 task pairs. The
analysed sample will be the longest answered prefix, as R12 says.

**Restarts** (P2): started 04:07:33Z; stopped by hand 05:12:06Z; one
thread 05:12:20Z to 05:29:05Z (discarded); four threads again from
05:29:24Z. All times 2026-12-03 UTC. A call in flight at a stop was lost
and its prompt answered again later.

**Interim reading, by the R12 rule.** None yet. `parse_rate`,
`flag_rate` and the two recall intervals in the artifact describe the
prefix answered so far; at this size the intervals are too wide to say
whether recall is above zero or how the row compares with the cue floor.
The finished run decides that.

## 2026-12-03 — R12 final: every registered prompt answered; the analysed prefix reaches the plan

The R12 run stopped by its first stopping rule: every registered prompt was
answered. The clock rule did not fire. The committed completion file has
1367 records (684 from the even shard and 683 from the odd shard), the first
call started at 2026-12-03T04:07:41Z, and the last call finished at
2026-12-03T14:10:14Z. Every committed record has `threads` 4,
`finish_reason` "stop", the registered model-file digest and byte count, the
frozen decoding settings, and per-call UTC timestamps. The even/odd shard
merge rejected duplicates and metadata disagreements.

The longest answered prefix on both benchmark versions is n = 1000, the R12
planned n. The model-row figures, comparators, effort fields, and the full
thread-count comparison are generated in `docs/LM_ZERO_SHOT.json` and copied
into the README status block; they are not transcribed here. The interim R14
entry above remains the historical record of the run while it was still a
prefix and is not edited.

## 2026-12-04 — Refinement R15 — protocol freeze: answer-independent controls for the model rows, a multi-seed held-out leak audit, benchmark v0.5, and a prompt / model-family pilot

Written and committed before any v0.5 form of seed 777 or of an audit
seed was generated, before any audit seed of this entry was generated in
any version, and before any model was called on a seed-777 form under
`text-v2` or with the Phi-4-mini file. Nothing in R1 to R14 is edited.
The R12 row, its artifact `docs/LM_ZERO_SHOT.json` and its reading stand
as written.

**Why.** An outside review of the R12 row and of v0.4 found three things
the repository's own artifacts did not show.

1. The R12 row has no answer-independent control. The model's modal
   answer, emitted for every form, is a constant; a constant that names
   three taxonomy ids scores about as well as or better than the model on
   severity-weighted recall and verdict accuracy, and completions
   shuffled across forms score about the same on v0.2. `lmrow.COMPARATORS`
   has no such row, so the artifact cannot say whether the model's score
   depends on the form.
2. The v0.4 leak bound (`cuetwin.PRESENCE_J_BOUND = 0.15`) was set after
   the audit was seen, on one generator seed, in sample. On two other
   seeds the best one-field threshold for WAIVER_MISSING was 0.29 and
   0.23, and a threshold fitted on one seed kept 0.20 to 0.28 on another.
   Cause, found by reading `generate._cue_context`: a clean applied
   amount is 70-99% of the approved one and an injected one 101-115%; a
   clean waiver is up to 25% above the amount due and an injected one
   80-99% of it. The class moves the printed amount by tens of percent.
3. Every model row is one prompt and one model family.

This entry freezes four pieces of work. Each states what would count as
what before the numbers exist.

### A. Answer-independent controls (post hoc for R10/R12 rows; predeclared for the pilot)

New module `eval/plumb_eval/controls.py`, artifact `docs/LM_CONTROLS.json`
(`make lm-controls`, `make lm-controls-check`). For every model row and
benchmark version, on the row's analysed sample:

- **`constant_modal`**: the model's most frequent parsed answer (multiset
  of taxonomy ids; ties broken by sorted order; an unparsed completion
  counts as its own answer), emitted for every form. Uses no gold.
- **`constant_train_k`, k = 1, 2, 3**: the k taxonomy ids with the highest
  severity-weighted recall on the 1000 forms of the training split (seed
  4242, position seed 304, `forge/data/train.seed4242.pos304.jsonl`,
  written by `make trained-baseline-data`). Selected on the training
  split only, 2026-12-04, before this commit: k=1 `MATH_ERROR`; k=2
  `MATH_ERROR, TOTAL_MISMATCH`; k=3 `CO_EXCEEDED, MATH_ERROR,
  TOTAL_MISMATCH`. They are constants in the code from this commit on and
  `lm_controls.py select-constants` recomputes them from the train file.
  `flag_all` is the k=9 case and is already a comparator.
- **Shuffled-completion null**: the row's parsed answers permuted across
  its forms, 10,000 permutations, numpy `default_rng(11)`. One-sided
  p = (1 + #{permuted >= observed}) / 10,001 for severity-weighted recall
  and for verdict accuracy. This asks whether the answers are matched to
  the forms better than the same answers dealt at random.
- Paired task bootstrap (10,000 resamples, seed 11, as R10) of model minus
  `constant_modal` and model minus `constant_train_3`.

These are **post hoc** for every R10 and R12 row: the completions were
read long ago and the outside review computed versions of two of these
numbers before this entry. They are printed beside the registered row and
labelled post hoc; they enter no registered Holm family and replace no
registered contrast. For the R12 row the permutation p-values of the two
versions and two metrics (four) get their own Holm adjustment.

*What would count as what.* A row whose severity-weighted recall is not
above `constant_modal` (paired interval includes or lies below zero) and
whose shuffled p is above 0.05 after Holm on a version shows no measured
dependence of its score on the form on that version. A small shuffled p
with a score below `constant_train_3` means the answers vary with the
form but a three-id constant chosen without the benchmark still does
better. Neither outcome changes the R12 reading "below the cue floor";
they say what kind of below.

### B. Multi-seed held-out leak audit

New module `eval/plumb_eval/leak.py`, script `eval/scripts/leak_audit.py`,
artifact `docs/LEAK_SEEDS.json`, per-seed feature tables under
`docs/artifacts/leak_seeds/` (`make leak-audit`, `make leak-audit-check`).

- **Audit seeds**: ten generator seed triples (seed, position seed, cue
  seed) = (5101+i, 5303+i, 5404+i), i = 0..9, 1000 forms each, partition
  "benchmark", generated as v0.4 and as v0.5. None has been generated in
  either version. The design seeds (9101, 9303, 9404) and (9102, 9304,
  9405), 600 forms each, were used to find the cause and choose the v0.5
  bands; they are excluded. Seed 777 is not an audit seed.
- **Classes**: CO_EXCEEDED and WAIVER_MISSING. **Fields**: the seven of
  `cuetwin._FIELDS`. **Rule family**: `field > c` or `field <= c`.
- **Held-out statistic (primary)**: leave one seed out. On the nine other
  seeds pooled, pick the field, cut and direction with the largest
  TPR - FPR; score that one rule's signed TPR - FPR on the held-out
  seed. Ten values per class and version. Reported: the ten values, mean,
  standard deviation, and a two-sided 95% Student-t interval over seeds
  (9 df). The unit of replication is the generator seed.
- **Secondary**: every ordered pair (fit on one seed, score on another;
  90 values, mean and range); in-sample best rule per seed (biased
  upward, as in `docs/V04.json`); the four presence cues of
  `cuetwin.PRESENCE_CUES` per seed (no fitting; mean, range and t
  interval of TPR - FPR).
- **Paired comparison**: v0.4 minus v0.5 held-out value by seed; paired
  t test, one-sided (v0.4 larger), Holm over the two classes.

*What would count as what, for v0.5* (the bound is stated now, 0.10):

- **bounded**: for both classes the upper end of the 95% interval of the
  held-out statistic is at or below 0.10, and every presence cue's
  interval upper end is at or below 0.10 in absolute value.
- **reduced, not bounded**: not bounded, but the paired comparison has
  Holm-adjusted p < 0.05 for at least one class and no class has a larger
  held-out mean on v0.5 than on v0.4.
- **not repaired**: anything else.

For v0.4 the same numbers are reported with the same bound; if its
interval upper end exceeds 0.10 for a class, `docs/V04.json`'s
"acceptance" for that class is described from then on as an in-sample,
single-seed figure that the multi-seed audit does not support.
`docs/V04.json` itself is not edited. The bound will not be moved after
the audit; whichever of the three words applies is the one printed.

### C. Benchmark v0.5, the narrow-band cue twin

`forge/src/plumb_forge/version.py` and `generate.CUE_BANDS`. Same three
random streams and the same ten cue draws per form as v0.4, so the task
ids, injection sets and gold types are those of v0.4. Changed: a clean
applied amount is 95-100% of the approved one (equal on the same 10% of
draws) and an injected one 100-105%, at least one cent above; a clean
waiver is at most 5% above the amount due plus one cent, and an injected
one at most 5% below, at least one cent below. v0.4 generation is
byte-identical to before (tested). Why not exact independence: a clean
applied amount is at or below the approved amount and an injected one
above it, so the two classes cannot have the same distribution of both
printed amounts; the band width bounds how far they differ, and the audit
of part B measures what is left.

v0.5 is a generator version and an audit, not a new benchmark row: no
floor table, trained baseline or model row is produced for it in this
entry. v0.4 remains the committed cue twin.

### D. Prompt / model-family pilot

`eval/plumb_eval/pilot.py`, `eval/scripts/lm_pilot.py`, records under
`docs/artifacts/lm_pilot/`. A pilot, labelled as one wherever it appears.

- **Sample**: the first 60 task ids of the R10 order
  (`sha256("plumb-r10:" + task_id)`), on v0.3 and v0.4 (seed 777).
- **Runs**: (1) Phi-4-mini-instruct Q4_K_M
  (`bartowski/microsoft_Phi-4-mini-instruct-GGUF@7ff82c2aaa4dde30121698a973765f39be5288c0`,
  file sha256 `01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2`,
  2,491,874,688 bytes) under `text-v1` on v0.3 and v0.4; (2) the R12
  Qwen2.5-3B file under `text-v2` on v0.3 and v0.4; (3) the R12 file under
  `text-v1` on v0.4. Reference: the committed R12 answers under `text-v1`
  on v0.3 for the same ids. Five new cells.
- **`text-v2`** (`textpayload.system_prompt_v2`, sha256
  `07ee42e41d4a9ebe77bdc8fc0e5443d5caed6c28bee2c0ec9af18052fbfd7fe8`):
  same payload, output format, taxonomy ids and `line` vocabulary; the
  nine rules written as numbered checks naming the fields to compare.
  Written before any completion under it existed. Not edited from this
  commit on.
- **Decoding, parse rule, runtime, threads**: as R10/R12 (greedy, 256
  new tokens, context 4096, llama-cpp-python 0.3.38, 4 threads per
  process). One process per model, run at the same time.
- **Selection smoke** (train split seed 4242, first 8 forms, committed
  under `docs/artifacts/lm_selection/`): Phi-4-mini under `text-v1`
  parsed 8 of 8 (it wraps the object in a code fence; the frozen parse
  rule takes the first JSON object and is not changed); Qwen2.5-3B under
  `text-v2` parsed 8 of 8 and answered PASS with no exception on all 8.
  The second observation is recorded here because it predicts a
  constant-PASS cell. The prompt is not rewritten in response: a second
  prompt tuned until the model looks better would not be a sensitivity
  check.
- **Stopping rule**: every prompt answered, or no new prompt started
  after 2026-12-04T04:00:00Z, whichever is first. Prompts are ordered task
  by task; a run's analysed sample is the longest prefix of the 60 ids
  answered on all of its versions. A run with fewer than 30 is reported
  as not reaching the pilot minimum, with its counts and no reading.
- **Reported per cell**: n, parse rate, flag rate, distinct raw
  completions, severity-weighted recall and verdict accuracy with task
  bootstrap intervals, the cue floor and rule program on the same forms,
  and every control of part A. The five shuffled-recall p-values form one
  Holm family.

*What would count as what.* A cell "depends on the form" if its Holm
adjusted shuffled p for severity-weighted recall is below 0.05 and its
recall is above `constant_modal`. A cell "clears the cue floor" if its
paired interval against `cues_position_blind` lies above zero. With 60
forms the intervals are wide; no cell of this pilot becomes a benchmark
row, a headline number or a claim about the model family, whichever way
it falls. If no cell depends on the form, the R12 reading is extended to
"two prompts, two families, pilot size". If one does, the next step is a
registered full-size run of that cell, not a claim.

**Effort so far (observed).** Selection smoke: 16 calls, CPU and wall
time per call in the committed records. Design-seed generation: 4 x 600
forms. GPU 0, USD 0, labels 0.

## 2026-12-04 — Refinement R16 — R15 results: controls, the held-out leak audit, v0.5, and the pilot

R15 was committed and pushed (`5fc5723`) before any audit seed was
generated and before any pilot call on a seed-777 form. This entry applies
the readings R15 fixed, with the words R15 fixed. Nothing in R15, in
`docs/V04.json` or in `docs/LM_ZERO_SHOT.json` is edited. Figures are
copied from `docs/LM_CONTROLS.json` and `docs/LEAK_SEEDS.json`.

**A. Controls for the registered rows (post hoc).** Qwen2.5-3B, 1000
forms (R12):

| | v0.2 | v0.3 |
|---|---|---|
| model sw-recall | 0.1811 | 0.1991 |
| `constant_modal` (`TOTAL_MISMATCH`, 68% / 67% of answers) | 0.1492 | 0.1492 |
| model minus `constant_modal` [95% CI] | +0.032 [0.019, 0.045] | +0.050 [0.036, 0.065] |
| `constant_train_3` | 0.4395 | 0.4395 |
| model minus `constant_train_3` [95% CI] | -0.258 [-0.292, -0.225] | -0.240 [-0.276, -0.204] |
| shuffled sw-recall, p (Holm over four) | 0.3224 (0.9671) | 0.0011 (0.0044) |
| shuffled verdict accuracy, p (Holm) | 1.0 (1.0) | 1.0 (1.0) |

By the R15 wording: on v0.2 the row is above its modal constant but its
shuffled p is 0.97 after Holm, so there is no measured dependence of its
recall on the form by the shuffled test on that version; on v0.3 its
answers vary with the form (p 0.0044) and a three-id constant chosen on
the training split scores 0.24 higher. Its verdict accuracy is below the
shuffled mean on both versions. The R12 reading (below the cue floor on
both versions) stands as written and is now also "below a constant
answer chosen without the benchmark". The R10 rows (44 and 31 forms)
score 0.000 with every shuffled p at 1.0.

**B. Held-out leak audit, ten audit seeds, 1000 forms each.**
Leave-one-seed-out TPR minus FPR, mean [95% t interval]:

| | v0.4 | v0.5 | v0.4 minus v0.5, paired, Holm p |
|---|---|---|---|
| `CO_EXCEEDED` | 0.1548 [0.1091, 0.2005] | 0.0677 [0.0390, 0.0965] | 0.0871, 0.0019 |
| `WAIVER_MISSING` | 0.1284 [0.0938, 0.1630] | 0.0521 [0.0216, 0.0827] | 0.0763, 0.000002 |

In-sample means (the kind of figure `docs/V04.json` carries) are 0.204 /
0.181 on v0.4 and 0.135 / 0.126 on v0.5: the in-sample figure overstates
the held-out one by 0.05 to 0.07. The largest presence-cue interval end is
0.1073 (`waiver_differs_from_amount_due`), identical on both versions
because v0.5 does not change which draws make the waiver equal the amount
due.

Readings under the R15 rule, bound 0.10:

- **v0.4: not bounded.** Both held-out interval upper ends exceed 0.10.
  From this entry on, the `docs/V04.json` acceptance (`true`, bound 0.15
  on presence cues, written after a first look) is described as an
  in-sample, single-seed figure that the multi-seed audit does not
  support. The README status block says so beside the v0.4 section.
- **v0.5: reduced, not bounded.** Both held-out intervals end below 0.10
  and both paired reductions are significant after Holm, but one
  presence-cue interval ends at 0.1073, above the bound. The word
  "bounded" is not used for v0.5 anywhere.

Two things the audit shows that the design seeds did not. The two design
seeds gave v0.5 held-out values near zero (-0.03 to +0.03); the ten audit
seeds give 0.05 to 0.07, and both intervals exclude zero. The design-seed
estimate was optimistic and is not quoted. On v0.5 the pooled rule for
`CO_EXCEEDED` is a threshold on `current_due` or `waiver_amount`, not on a
change-order field: the residual is a correlation with the size of the
application, which narrowing the change-order band cannot remove.

**C. v0.5** stays what R15 said: a generator version with this audit
only. v0.4 remains the committed cue twin; no floor table, trained
baseline or model row exists for v0.5.

**D. Pilot.** Runs: Qwen `text-v2` complete (120 prompts, 60 ids); Qwen
`text-v1` on v0.4 complete (60); Phi-4-mini `text-v1` stopped by the
clock at 99 of 120 prompts, analysed prefix 49 ids (above the minimum of
30). The last Phi call started before 04:00:00Z and finished at
04:00:47Z. Phi's cells therefore have 49 forms and the Qwen cells 60.

| cell | n | parse | flag rate | distinct | sw-recall [95% CI] | modal constant | minus cue floor [95% CI] | p shuffled (Holm over five) | depends on the form | clears the cue floor |
|---|---|---|---|---|---|---|---|---|---|---|
| Phi-4-mini, text-v1, v0.3 | 49 | 0.92 | 0.53 | 23 | 0.350 [0.204, 0.499] | 0.000 | -0.248 [-0.404, -0.100] | 0.0022 (0.011) | true | false |
| Phi-4-mini, text-v1, v0.4 | 49 | 0.84 | 0.63 | 31 | 0.284 [0.161, 0.417] | 0.426 | -0.314 [-0.474, -0.160] | 0.598 (1.0) | false | false |
| Qwen2.5-3B, text-v2, v0.3 | 60 | 1.00 | 0.00 | 1 | 0.000 | 0.000 | -0.621 [-0.740, -0.500] | 1.0 (1.0) | false | false |
| Qwen2.5-3B, text-v2, v0.4 | 60 | 1.00 | 0.00 | 1 | 0.000 | 0.000 | -0.621 [-0.740, -0.500] | 1.0 (1.0) | false | false |
| Qwen2.5-3B, text-v1, v0.4 | 60 | 1.00 | 0.72 | 6 | 0.130 [0.051, 0.225] | 0.079 | -0.490 [-0.664, -0.300] | 0.076 (0.304) | false | false |
| reference: R12 answers, text-v1, v0.3 | 60 | 1.00 | 0.93 | 6 | 0.127 [0.045, 0.220] | 0.079 | -0.494 [-0.667, -0.309] | 0.332 (not in the family) | n/a | n/a |

Readings under the R15 rule:

- One cell depends on the form: Phi-4-mini, `text-v1`, v0.3. So the R12
  reading is **not** extended to "two prompts, two families, pilot size".
  The next step R15 names is a registered full-size run of that cell. It
  is not started here and no claim about Phi-4-mini is made.
- No cell clears the cue floor; every paired interval lies below zero.
  Every cell is also below `constant_train_3` in point estimate.
- Qwen2.5-3B under `text-v2` answered PASS with no exception on all 120
  prompts, as the selection smoke predicted. That is a prompt-sensitivity
  finding about this model: with a checklist prompt it stops flagging.
- The same Phi-4-mini answers lose their dependence on v0.4 (recall
  below its own modal constant, shuffled p 0.60) and its parse rate
  falls from 0.92 to 0.84. With 49 forms this is one observation, not a
  measured effect of the cue twin on models.

**Deviations from R15, all recorded here.** (1) The pilot processes ran
at nice 10 and the audit generation at nice 15 on a VM shared with other
jobs (load average 16 to 31); R15 did not state a priority. Wall time per
call is therefore not a property of the models. Decoding, threads and
runtime are as registered, so answers are unaffected by priority. (2) Phi
did not finish; the rule for that case was fixed in R15 and is applied.
(3) The five-cell Holm family mixes cells of 49 and 60 forms.

**What was tried and dropped.** A v0.5 that made the single fields
label-independent is impossible while the injected amount must exceed the
approved one (R15 C); the band was narrowed instead. Generating audit
tables without rendering the form was not possible through the public
generator interface; the tables cost about 107 CPU-seconds per 1000
forms.

**Effort (observed, from the committed records and the generation
logs).** Pilot: 279 calls, 45,910.6 CPU-seconds, 22,906.3 summed
wall-seconds (Phi 99 calls, 25,297.0 CPU-s; Qwen `text-v2` 120 calls,
13,661.9 CPU-s; Qwen `text-v1` 60 calls, 6,951.7 CPU-s), between
00:34:41Z and 04:00:47Z. Audit tables: 20 tables, 20,000 forms, 2,143.9
CPU-seconds, 12,622.7 summed wall-seconds under contention. Selection
smoke: 16 calls. GPU 0, USD 0, labels 0, no network call beyond the two
public model files already on the VM.

## R28. v0.6 scan-multidoc protocol freeze (pre-measurement)

**Decision.** Benchmark v0.6 is a five-page scan/multidocument track with the
nine-class taxonomy in which `PERCENT_INCONSISTENT` replaces
`PERCENT_OVERSTATED`. The protocol freeze artifact is
`artifacts/v06/freeze.json`; the machine-readable constants are
`forge/src/plumb_forge/v06_spec.py`. The design and its adversarial critique
are in `../research-unit-campaign/quality940/round28/plumb/design.md` and
`design-critique.md`; the binding amendment block in the design is part of
this decision. No benchmark model completion had been requested when the
freeze artifact was written.

The freeze records: whitened audit seed quadruples; model quadruples; train
quadruple; 20x1000 audit frame and 10x40 model frame; prompt hash; Decimal
oracle tolerances; nuisance fields and direct-evidence exemptions; balancing
failure fallback; mutation ordering; legibility threshold; power assumptions;
resource caps; pinned Qwen2.5-VL model and mmproj hashes; llama.cpp commit;
and the exact pre-registered readings. The final pre-measurement freeze also
records the compiled llama-server binary sha256, compiler, configure/build
flags, rendering constants/font hashes, and the train-split transport smoke.

Substantive contract changes, additive to earlier versions:

- money fields must be finite, present and non-negative where forbidden;
  missing/non-finite input is schema-invalid, never silently scored;
- retainage is the exact decimal product of the printed figures, rounded
  half-up to cents;
- `PERCENT_INCONSISTENT` compares the printed three-decimal percent with the
  cent-exact cumulative/contract ratio in either direction. The absolute
  tolerance is 0.0005; equality is not an exception. Retainage rounding is
  irrelevant to this class;
- `PRIOR_PAYMENT_ERROR` includes claimed prior payments unsupported by the
  prior-payment evidence page as well as current-due arithmetic;
- change-order, waiver, and prior-payment checks use the evidence pages, not
  merely convenient normalized context fields.

Required amendments implemented structurally before freeze: a multi-field
depth-bounded tree leakage probe beside the single-field scan; mandatory
`template_ocr_decimal` sequenced before model inference; quantitative
rendered-vs-source legibility gates; a 40-repeat stability audit; paper token
budget before freeze; correlated-misreading limitation and hand-written
oracle traps; explicit inverse-probability/reweighting fallback with
`BALANCING_FAILED`; and exact mmproj/power/readings fields in the freeze.

**Deviation prevented before registration.** During implementation smoke,
small unregistered tasks were generated with the draft arithmetic audit-seed
family `(6100+i,...)`. Those outputs were used only to fix harness defects,
were not a registered audit measurement, and are not evidence. Before freeze
the audit family was replaced with SHA256-whitened quadruples recorded in
`v06_spec.py`; none of the smoke-generated draft-seed tasks is in the
registered frame. This is recorded because the inspection would have been a
design-seed tuning channel if the draft seeds had been retained.


**Design-seed inspection log.** Only D1/D2 and non-audit probe seeds were used
for implementation repair. The inspections led to these pre-final-freeze
harness corrections: vectorized template OCR; nearest-neighbour rather than
blurred rotation; compressed G703 rows so the frozen grid cannot overflow;
exact Decimal percent assignment in valid base forms; independent-oracle
missing-input handling; and reduction of maximum rotation to 0.05 degrees so
the quantitative legibility gate measures document content rather than
pixel-grid aliasing. The legibility gate uses guided replay of the generator's
own layout metadata solely for generation acceptance; the mandatory comparator
remains blind/image-only. These changes occurred before the final freeze and
before any registered audit frame artifact.

**Freeze-order deviation, preserved.** An initial harness/freeze commit
(`5cf2e89`) was made before the transport smoke because `cmake` was absent on
the VM. No benchmark inference or completed registered audit artifact existed.
The binary/runtime was then built, a train-split smoke was measured, the freeze
was regenerated with the exact runtime and smoke fields, and this final freeze
supersedes the initial one before registered measurement. The deviation is in
the freeze artifact rather than hidden.

**Oracle-schema correction before registered generation.** Implementation review
found that the first validation draft treated a negative SOV `balance` as
malformed input. That made the injected `OVERPAYMENT` class unreachable because
`balance = contract-cumulative` is necessarily negative on an overpaid line.
Before any registered frame artifact completed, generation was stopped and both
independent oracle implementations were corrected: `this_period`, `balance` and
`current_due` are signed evidence; contract, cumulative, percent, prior,
retainage, waiver and change-order amounts remain non-negative. The corrected
contract is re-frozen before generation restart. The interrupted pre-correction
process wrote no seed frame and is not measurement evidence.

**Train-split transport smoke and resource consequence.** The pinned runtime
accepted the five train-split page images and completed the first transport in
324.78058 server-log seconds with 5,273 total tokens, so the context fit. A
20.017-second `/proc` steady-state probe measured 3.52749 server CPU-seconds
per wall second; projecting the first completed request gives about 127.30
CPU-hours for 400 calls, above the frozen 30 CPU-hour cap. Memory watermark was
about 5.23 GB, within the 12 GB cap, and projected sequential wall time was
about 36.09 hours, within 72 hours. Because CPU cost alone exceeds the cap,
Gate 2 cannot proceed as `RESOURCE_INFEASIBLE`; no benchmark completion is or
may be requested under this protocol. The smoke used only train-split tasks and
no benchmark output content was read.

**Interpretation discipline.** If `template_ocr_decimal` meets the frozen
ceiling on the model frame, the terminal result is `PROGRAMMATICALLY_SOLVED`;
the expensive model row is not run merely to decorate that negative result.
If leakage is not bounded or the oracle gate fails, no positive model skill
claim is allowed. A clean model pass would still be only a claim about the
pinned Qwen2.5-VL-3B Q4_K_M on this synthetic packet against the frozen
controls.

**Effort to final pre-measurement freeze.** Design amendment, implementation,
dry-run harness validation, public model download/hash check, local runtime
build, and one completed train-split transport plus one interrupted
train-split transport; 0 benchmark model calls, 0 GPU seconds, USD 0, no
external labels. Exact generation/inference effort belongs in the
post-measurement ledger, not here.

## R28A. v0.6 non-protocol measurement mechanics (pre-output)

After the freeze and before any completed registered audit-frame artifact,
three implementation mechanics were corrected without changing the frozen
task distribution, oracle contract, prompt, seeds, tolerances, resource caps,
or scoring rules:

1. Rendering was made faster by caching the pixel-identical grayscale glyph
   cells already produced by the frozen font/grid and by using PNG compression
   level 1. A standalone equality check on a pre-change reference packet found
   all five raw decoded page pixel arrays exactly identical. PNG byte hashes
   can differ because compression encoding changed, so the protocol hashes
   page pixels (`raw_sha256`) rather than compressed byte streams.
2. Oracle validation, leakage probes, and exact-frame comparator execution
   were parallelized to at most four local worker processes. Ordering is
   deterministic because results are reassembled by frozen input/class order.
3. Child-process CPU time is included in validation/leak/comparator effort
   accounting. These changes affect measurement cost and implementation
   correctness, not the registered measurement question.

This entry is recorded before the first completed registered audit artifact.

## R28B. v0.6 pre-registered balancing fallback implementation correction

The first leak-audit artifact exposed a harness omission: the amended design's
inverse-probability/reweighting fallback had been computed but not translated
into the required explicit `BALANCING_FAILED` artifact or effective
`BOUNDED_REWEIGHTED` interpretation. This was corrected after the unweighted
leak outcome existed but before any model output; the correction does not
change generation, the oracle, task selection, comparator predictions, or any
score. It applies only the fallback rule frozen before generation. The raw
unweighted `NOT_BOUNDED` result remains preserved in `leak_audit.json`; it is
not erased or relabeled as a pass.

## R28C. v0.6 corrective evidence and claim-status repair

Independent verification found that the first-pass branch was not self-contained
and that the inverse-propensity fallback could not be treated as boundedness
validation. The corrective commit does not alter the frozen protocol, raw
measurement bytes, transport artifact, comparator artifact, task frame, oracle
semantics, or any score. It adds immutable preservation and clearer negative
status instead:

1. All 20,000 raw task rows and 20,000 metadata rows are preserved in a
   deterministic compressed evidence archive with exact per-file sha256/byte
   counts. The 2,000 model-frame PNGs remain uncommitted derivative renderer
   outputs, but `v06_evidence.py verify` regenerates every one from the
   committed raw rows and requires exact PNG-byte and decoded-pixel hash/size
   equality. The exact small DejaVu font files/license are committed as
   rendering inputs, with renderer fallback only when the original system path
   is absent. Multi-GB llama.cpp/model weights remain external hash-pinned
   inputs and are unnecessary for this no-inference verification path.
2. The raw unweighted leak result `NOT_BOUNDED` and `BALANCING_FAILED` remain
   negative feasibility facts. Because the same discrimination tree supplied
   propensities and detector scores, because several audited fields are
   post-injection consequences, and because the fallback translation was fixed
   after the unweighted outcome existed, the reweighted table is downgraded to
   a circular/post-treatment post hoc descriptive diagnostic. Nuisance
   boundedness is `NOT_ESTABLISHED`. A valid generation-time control would
   require a newly frozen protocol and regenerated frame; it cannot be
   retrospectively imputed to this frozen frame.
3. `context_only`, `rule_program_text_v1`, and `oracle_gold` are executed as
   cheap deterministic controls on the exact 400-task frame. The unmodified
   text-v1 rule program is called on the scan prompt; its parse failure is
   recorded row-by-row as an explicit empty prediction rather than hard-coded
   away. Model-dependent controls/endpoints and stability are explicitly
   `NOT_RUN_RESOURCE_INFEASIBLE`, never silently absent.
4. Terminal reporting now separates two facts that must not suppress each
   other: benchmark model evidence is absent as `RESOURCE_INFEASIBLE`, while
   the independent exact-frame instrument finding is `PROGRAMMATICALLY_SOLVED`
   for the frozen synthetic packet only. Neither fact implies anything about
   Qwen2.5-VL capability, real-world review, practitioner validity, or
   frontier models.
5. Future artifact writers carry full provenance and a hash of the complete
   stop-rule object. The original freeze/ledger bytes are preserved; their
   schema defects are corrected by reference in
   `artifacts/v06/provenance_correction.json` rather than rewritten.

This is post-measurement corrective documentation/provenance and control
execution. It is not a new registered measurement arm and does not make the
nuisance-boundedness defect disappear.

## R29. Generic-harness contract hardening (non-measurement)

Three narrow conformances of the generic eval harness (`eval/plumb_eval`) and
the canonical schema to CONTRACTS.md §1/§6, with no effect on any committed
evidence: no benchmark inference was run, no artifact byte changed, and no
score is recomputed differently for any in-vocabulary input.

1. **Rows are version-stamped.** `run_predictor` now writes
   `benchmark_version` (the task file's version, per `tasks_version`) on every
   checkpoint row, as `plumb_model.benchmark_eval` and
   `plumb_curriculum.evalrun` already did. Resuming a results file whose rows
   carry another version — or none — raises `BenchmarkVersionError` instead of
   silently mixing gold versions, which is what CONTRACTS §6 already required
   of every scoring path. No committed data files exist in this format, so no
   stored rows are invalidated.
2. **The verdict vocabulary is closed.** `Verdict.verdict` is
   `Literal["PASS", "FLAG"]`. An out-of-vocabulary string fails validation at
   the parse seam and becomes a parse miss ("unparseable = miss", §6) rather
   than reaching the scorer as a third outcome. Every parse path already in
   the tree (`plumb_eval.recorder`, `plumb_model.schema`,
   `v06_score.parse_completion`) pre-filtered to the same vocabulary, so no
   committed prediction parses differently.
3. **Child evaluation failures propagate exactly.** A predictor that raises
   inside a worker previously produced a null-verdict row — a parse miss the
   model never emitted — fabricating model behavior from a harness failure.
   Now no row is written for the task, and `HarnessPredictionError` raises
   after the remaining workers finish, chaining the original exception and
   naming every failed task id; checkpointed rows stay valid for resume. A
   predictor *returning* garbage is unchanged: that is model behavior and
   remains a scored parse miss.

Adversarial contract tests for all three live in
`eval/tests/test_harness.py` (unstamped/wrong-version/mixed-version refusal,
exact failure propagation, vocabulary closure, garbage-vs-crash boundary).

## R30. Scoring-path stamp validation and parallel-training failure propagation (non-measurement)

Two narrow conformances to CONTRACTS.md §6 left open by R29, with no effect
on any committed evidence: no benchmark inference was run, no artifact byte
changed, and no in-compliance input scores differently.

1. **Scoring validates row stamps exactly as resume does.** R29 made
   `run_predictor` refuse to resume unstamped or wrong-version results
   files, but the public scoring path (`plumb_eval score` /
   `load_predictions`) still accepted them: a v0.3 results file scored
   against v0.2 gold — or rows written before the stamp existed — produced a
   table with no error. `load_predictions` now takes the benchmark version
   of the tasks being scored and applies the same `require_current` check
   resume applies, so an unstamped, wrong-version, or unknown-version row
   raises `BenchmarkVersionError` at the scoring seam. Rows written by
   `run_predictor` are already stamped, so the `make eval` roundtrip is
   unchanged.
2. **Parallel trained-baseline child failures propagate nonzero.** The
   `trained-baseline-train` recipe ran the four training cells
   (arch x train) as background children and ended in bare `wait`, which
   POSIX defines as exiting 0 once all children finish however they exited:
   even a total failure of all four cells let the target exit 0, after
   which `aggregate` would re-score missing or stale prediction files as if
   training had succeeded. The driver now lives in
   `eval/scripts/train_cells.sh`, waits each child pid individually, and
   exits nonzero if any cell failed. `eval/tests/test_train_cells_driver.py`
   exercises it end to end with a fake interpreter: total failure, single
   failure, a per-cell sweep, and the success path.

Adversarial scoring tests (unstamped, wrong-version in both directions, a
single bad row among good ones, unknown version, both-version roundtrip)
live in `eval/tests/test_harness.py`. No measurement rerun, no inference,
no evidence-byte mutation.

## R31. Harness input validation, finite numbers, scan-hash enforcement, and scorer 3 (non-measurement)

Round-75 adversarial review exposed concrete correctness traps in the
generic harness and one model scoring path. This entry corrects them without
rewriting any committed measurement artifact and without calling a model.

1. **Malformed input is structured, identity is checked, and overwrite is
   explicit.** `plumb_eval.harness` now raises `HarnessInputError` carrying
   file, JSONL line and problem for malformed/non-object rows, schema-invalid
   task rows, missing ids, duplicate prediction ids, unknown prediction ids,
   duplicate task ids at the scoring/run seam, and duplicate or foreign
   checkpoint rows. Public scoring passes the task file's id set, so foreign
   rows are never silently ignored; missing rows remain scored misses.
   `resume=False` truncates/overwrites the output instead of appending a
   second copy of every row, while `resume=True` refuses an ambiguous or
   foreign cache before writing. The click CLI reports these as operator
   errors, not Python tracebacks. `plumb_model.benchmark_eval` applies the
   same duplicate/unknown/malformed checkpoint checks.
2. **Non-finite numeric input is invalid, never a PASS.** Canonical schema
   money/rate fields are finite floats. Because pydantic models can be
   mutated after construction, `verify` independently raises
   `NonFiniteInputError` naming the offending field before any comparison;
   Python's false NaN comparisons previously let a NaN-filled application
   oracle-verify as PASS.
3. **Zero-emission precision is null (scorer 3).** CONTRACTS §2 scorer 2 is
   unchanged for every nonzero-emission input. Scorer 3 corrects only the
   undefined denominator case: aggregate precision with zero emitted
   predictions is JSON null and tables render `n/a`, rather than vacuous
   1.0. `SCORER_VERSION = 3`. Committed artifacts whose bytes encode scorer
   2's vacuous precision are not rewritten; their byte-exact reproduction
   scripts pass the explicit `legacy_vacuous_precision=True` compatibility
   flag. Report paths that already post-corrected that display to null (the
   language-model row/control aggregators) need no legacy flag. New scoring
   uses the corrected default.
4. **The scan hash is enforced before inference.**
   `plumb_model.benchmark_eval` re-renders the official scan and compares
   raw-pixel sha256 with `image_payapp_sha256` for every task before any
   provider call or checkpoint write, in extract and verdict modes alike. A
   mutated hash is invalid input (`BenchmarkInputError`), not a cosmetic
   provenance mismatch.

Adversarial regression tests live in `eval/tests/test_harness.py`,
`model/tests/test_benchmark_eval.py`, `forge/tests/test_finite_input.py`,
and the updated zero-emission precision test in
`forge/tests/test_gold_figures.py`. No measurement rerun, no inference, no
evidence-byte mutation.

## R32. Construction-payment domain-safety and document-governance boundary (non-measurement)

Round-78 governance review found that the repository correctly described the
output as requiring sign-off, but the boundary was prose-only and the process
heading still said "end-to-end, fully automatable". That is unsafe wording for
construction payment review: arithmetic exception detection can be automated,
but final payment, lien, accounting, contract, and legal consequences cannot
be automated by this repository.

This entry adds a separate machine-checkable governance contract, outside the
benchmark scorer:

1. `docs/domain_governance.json` registers minimal public-document provenance
   facts, including the AIA G702/G703 product-page license/terms uncertainty,
   without copying dynamic page or form payloads; states the privacy and
   minimization boundary; and registers the identifier-scan classifications.
2. `forge/src/plumb_forge/domain_governance.py` implements the schema,
   operational-envelope validator, synthetic-envelope constructor, and a
   redacted identifier tripwire scan. The envelope requires decision-support
   only, forbids automated final payment/legal determinations, requires
   qualified human review before action, requires contestability terms, and
   requires source-document provenance/redaction status.
3. `docs/operational_review_envelope.schema.json` is the exact exported
   pydantic JSON schema. `docs/DOMAIN_GOVERNANCE.md` is the human-readable
   contract; README wording now says document review is automatable while
   final action is not, and the dataset card states the same operational
   boundary beside its synthetic-data statement.
4. The scan classifies the reserved documentation placeholder addresses as
   non-identifying and the upstream attribution/contact/license strings in
   `artifacts/v06/fonts/DejaVu-copyright.txt` as public upstream license text
   inside immutable v0.6 evidence. Those evidence bytes are preserved, not
   redacted or rewritten. No contractor-identifying fixture content was found
   by the registered scan; the scan is documented as a tripwire rather than a
   proof of anonymity.

Tests are `forge/tests/test_domain_governance.py`. They compare live scan
counts with the registry without copying matched payloads, verify the exported
schema equals the live pydantic JSON schema, reject automated determinations
and missing contestability/privacy terms, and check that canonical task fields do
not carry party or personal identity fields. No measurement rerun, no
inference, no benchmark label/scoring change, no frozen-protocol change, and
no evidence-byte mutation.

## R33. Provenance/redaction coherence hardening of the operational envelope (non-measurement)

Round-2 adversarial verification of R32 found that the operational envelope
still validated incoherent provenance states: a customer-supplied document
could claim the synthetic-only redaction status, empty document identifiers
and roles validated even with explicitly unknown origin and license terms,
and the pending-redaction negative test used an out-of-enum value so the
custom unresolved-redaction branch was unreachable. These were safety-contract
defects in the non-measurement governance layer only.

This entry corrects exactly those defects without touching any measurement
surface:

1. `OperationalSourceDocument` now requires nonempty `document_id`, `role`,
   and `reuse_posture`, and carries a model validator enforcing
   origin/license/redaction coherence: synthetic origin requires the internal
   synthetic license status and the synthetic-only redaction status;
   non-synthetic origins forbid both; customer origins require customer
   license terms and vice versa.
2. `required_before_external_sharing` is now an in-enum redaction status on
   both the per-document and envelope-level privacy fields, so a document or
   output whose redaction is still pending can be represented but is always
   rejected by the custom domain validator. The negative test now exercises
   that custom branch instead of ordinary enum validation.
3. The envelope validator additionally rejects unknown provenance without the
   reference-only reuse posture, a top-level pending redaction status, and a
   top-level synthetic-only redaction status while any non-synthetic source
   document is present.
4. `docs/operational_review_envelope.schema.json` is regenerated from the
   live pydantic schema; `docs/DOMAIN_GOVERNANCE.md` documents the coherence
   rules. Explicitly unknown provenance remains representable under redaction
   applied plus the reference-only posture, with a positive test.

New negative tests cover each round-1 probe: customer-supplied with the
synthetic-only redaction status, empty identifier/role under unknown
provenance, incoherent license/origin pairs, unknown origin with a permissive
posture, and incoherent or pending top-level redaction status. No measurement
rerun, no inference, no benchmark label/scoring change, no frozen-protocol
change, and no evidence-byte mutation.

## R34. Order-invariant canonical money vector closes the composite reorder+rename contamination evasion (non-measurement detector correction)

The round-80 adversarial probe composed the two single transformations the
near-duplicate monitor was known to survive and showed the composition
evaded it in 100/100 valid PASS-task copies and 200/200 general copies:
renaming descriptions defeats the structural key (rule a), and reordering
lines defeated the positional money comparison (rule b), because
`money_vector` flattened per-line and per-change-order amounts in document
order. Either transformation alone was caught; both together passed
undetected.

Decision: `plumb_forge.contamination.money_vector` is now an order-invariant
canonical vector. Summary fields stay in fixed positions; the per-line
`(contract_amount, this_period, cumulative, balance)` tuples and the
per-change-order `(approved_amount, applied_amount)` tuples are sorted
before flattening. Sorting discards only the permutation, never a value: a
match still requires the same shape and the same multiset of amounts within
$100, so the false-alarm argument for independent tasks (continuous random
amounts) is unchanged in kind.

Validation for this entry (in-memory, no evidence artifact rewritten):

- `forge/tests/test_contamination.py`: 13 passed, including the new
  regression tests — composite copies are caught one-to-one and inside a
  clean train set, the vector is invariant to line/change-order reversal,
  and a renamed+reordered task perturbed past the tolerance is not flagged.
- Fresh in-memory check: 0 exact and 0 near-duplicates for 2,000 fresh
  seed-7 tasks against the 1,000-task seed-777 benchmark; 100/100 planted
  composite copies caught; exactly 100 near-duplicate ids (no extras) when
  the 100 composite copies are planted inside the 2,000-task train set.

Positive-control plumbing: `plant_composite_copy` in
`plumb_forge.contamination` and a `composite_reorder_rename` mode in
`forge/scripts/contamination_audit.py`, so the next audit run measures this
class alongside the existing ones. `docs/CONTAMINATION_AUDIT.json` is NOT
regenerated here: its published numbers were measured with the positional
detector and remain the record of that detector; re-running the audit is a
measurement act outside this non-measurement correction.

Limits, honestly restated: the previously documented evasion — a copy
perturbed by more than $100 on some field *and* renamed — is still not
caught, and reordering now joins renaming as a transformation the monitor
survives only because the money multiset must still match within tolerance.
A copy that both reorders/renames and moves any amount past $100 remains
an evasion class; the monitor is a tripwire over near-verbatim reuse, not
a proof of independence. The `split` command still gates on exact overlap
only. No measurement rerun, no inference, no benchmark label/scoring
change, and no evidence-byte mutation.

## R35. Exact tolerant multiset alignment and padding/subset controls close the round-81 contamination evasions (non-measurement detector correction)

Round-81 adversarial verification showed that R34's sorted canonical vector was still not the intended tolerant multiset semantics. Perturbing corresponding line tuples by less than $100 could change their lexicographic sorted order, after which sorted positions paired the wrong tuples; the probe constructed 26/26 schema-valid crossover evasions. Separately, inserting one exact zero-value schedule line and one exact zero-value change order into oracle-valid PASS copies changed the task shape, so exact and near detection missed 20/20 copied payloads. These are detector defects, not evidence that the published train sets became contaminated.

Decision:

1. `plumb_forge.contamination` no longer uses sorted positions as the money comparison. Equal-shape rule 2(b) is exact one-to-one tolerant multiset alignment: fixed summary fields must be within $100 and line/change-order money tuples must have a complete bipartite alignment in which every tuple is used at most once. `money_vector` remains only as an order-invariant fingerprint for the rejected rounded-key audit; it is explicitly not the decision procedure.
2. Exact zero-only schedule rows `(0, 0, 0, 0)` and zero-only change orders `(0, 0)` are ignored by a padding control when raw shapes differ, but only when fixed summary fields still agree within $100 and the complete non-zero line/change-order multisets align. A legitimate zero row is never evidence by itself, while zero padding cannot hide copied non-zero content.
3. When raw shapes differ, the complete non-zero line-money multiset of either payload is tested for one-to-one tolerant containment in the other (multiset equality when sizes are equal), independent of recomputed summaries. This catches a copied payload embedded under copied non-zero structural noise. Partial overlap that is not a complete payload remains outside the rule.
4. `forge/scripts/contamination_audit.py` emits `plumb.contamination_audit/2` with detector version, detector/audit source hashes, generating commit, input hashes, and positive-control coverage for reorder+rename, sorted-vector crossover, zero-value padding, and copied-noise subset modes. The audit's in-memory tasks use `render_image=False`: rendering is deterministic, consumes no generator-stream randomness, and no contamination input reads image bytes or image hashes, so the structured pay-app/context draw is unchanged. Such structural-only objects carry an empty image-hash sentinel and must not be published as rendered benchmark rows.
5. CONTRACTS.md §5 is amended to state these semantics precisely. The split command's exact-overlap-only gate, benchmark labels, scoring rules, model rows, and all non-audit evidence artifacts are unchanged.

Validation for this entry:

- `cd forge && uv run --extra dev python -m pytest tests/test_contamination.py -q`: **20 passed in 8.19s**. The focused tests include 26/26 sorted-vector crossover fixtures (all missed by the retained R34 instrumentation and caught by the new matcher), 20/20 oracle-valid zero-padding copies caught, copied-noise subset copies caught, independent zero-row benign controls, a partial-payload benign control, and beyond-tolerance negative controls.
- A 1,000-case brute-force comparison of `_covers_all` against exhaustive permutation matching on small random integer matrices found **0 mismatches**.
- `forge/scripts/contamination_audit.py` with the three published train files (SHA-256 values unchanged in the artifact) completed in **6.38s** in the validation environment. Fresh seed-7 n=2000, hand-seeded, Ornith-only, and blend all measured 0 exact overlap and 0 near-duplicates; template overlaps remained 0.847 / 0.427 / 0.048 / 0.457. Every positive-control mode caught 50/50; both padding modes remained oracle-valid PASS in 50/50, and the legacy sorted-vector instrumentation caught 0/50 crossover fixtures.
- Full forge suite: **135 passed in 234.81s** before the test-only use of structured generation for PASS fixtures; the final focused suite above was rerun after that test-only adjustment.

Limits, honestly restated: tolerant matching is existential and pairwise, not a transitive canonicalization; a renamed copy that moves any required aligned money field beyond $100 remains outside the registered near-duplicate rule. The embedded-subset control is task-level only when the complete smaller non-zero line payload aligns; partial line reuse below that boundary is not claimed to be detected. The crossover positive control is a schema-valid detector-algebra fixture and is deliberately not oracle-valid, because oracle arithmetic would constrain the geometry needed to isolate sorted-order crossover; the padding positive controls are oracle-valid PASS. The audit still measures internal synthetic contamination controls only and is not external validation, human validation, or model-performance evidence. No measurement experiment was added, no inference was run, no benchmark labels or scores changed, and no evidence bytes were mutated other than the explicitly regenerated contamination audit artifact.

## R36. Exact decimal tolerance and zero-row-replacement subset close the round-82 contamination evasions (non-measurement detector correction)

Round-82 adversarial verification rejected the R35 detector on two implementation defects. First, the semantic tuple test was inclusive (`abs(x - y) <= tol`), but the first-coordinate bisect prefilter computed floating-point bounds such as `110.73 - 100.0 == 10.730000000000004`; that bound rounded inward and dropped an edge at exactly $100 in one direction. The result was a concrete oracle-valid, multi-line, structural-key-defeating copy detected only in one train/eval direction. Second, a source carrying legitimate exact-zero rows could be copied at unchanged raw shape by replacing one zero schedule row with coherent non-zero noise while retaining the complete non-zero source payload; the R35 subset control was disabled by the equal-raw-shape gate. These are detector defects, not evidence that a published train set became contaminated.

Decision:

1. Tolerant money comparisons are evaluated in exact decimal arithmetic over the decimal representation carried by the structured task data. The same decimal values are used for tuple fields, fixed summary fields, bisect keys, and bisect bounds. The inclusive $100 boundary is therefore part of the edge predicate and of every indexing prefilter; the tolerance is neither widened nor narrowed, and sorted positions remain an implementation index only. Detector version is `2026-12-09.r36-exact-decimal-zero-replacement`.
2. The embedded-subset control remains unchanged for different raw shapes. At equal raw shape it is admitted only under the narrower zero-row-replacement witness: one side has strictly fewer non-zero schedule rows, its complete non-zero line-money multiset is contained in the other's under the same exact one-to-one tolerant alignment, and the difference is exactly accounted for by exact zero-only rows on the smaller-payload side. Partial overlap and equal-size non-zero payloads at equal raw shape remain outside this control; independent same-shape rows are not exempt when the complete-payload witness is present, though the measured independent controls do not fire.
3. CONTRACTS.md §5 is amended with the exact-decimal boundary and equal-shape replacement semantics. The audit remains `plumb.contamination_audit/2` because the schema change is additive positive-control coverage: oracle-valid inclusive-boundary copies and oracle-valid zero-row-replacement source/copy pairs are now measured beside the existing R35 controls. The split command's exact-overlap-only gate, benchmark labels, scoring rules, model rows, and all non-audit evidence artifacts are unchanged.

Validation for this entry:

- `cd forge && uv run --extra dev python -m pytest tests/test_contamination.py -q`: **28 passed in 7.84s**. The focused tests include the verifier's exact `$100` prefilter reproduction in both directions, oracle-valid boundary copies in both train/eval directions, 200 randomized boundary-heavy prefilter cases compared with brute-force edge sets, 250 randomized bipartite cases compared with an exhaustive matcher, 200 randomized multiset-symmetry cases, the verifier's equal-shape zero-row replacement construction in both directions, a complete-payload negative boundary, and a same-shape independent-zero negative control.
- The independent round-82 verifier probes were rerun against this correction with the import path pointed at `/tmp/plumb-round82`: the independent matching oracle still reported **1,004 cases, 0 mismatches**; sorted-vector crossover, zero padding, copied-noise subset, exact boundary, and benign-independent-zero controls retained their expected outcomes; the oracle-valid raw-shape zero-replacement probe returned `embedded_line_subset` in both directions.
- `forge/scripts/contamination_audit.py` with the three published train files (SHA-256 values unchanged) completed in **5.85s**. Fresh seed-7 n=2000, hand-seeded, Ornith-only, and blend all measured 0 exact overlap and 0 near-duplicates; template overlaps remained 0.847 / 0.427 / 0.048 / 0.457. Money-copy positive controls caught **850/850**, including 50/50 oracle-valid inclusive-boundary copies and 50/50 oracle-valid zero-row-replacement copies (50/50 sources also PASS). A repeat regeneration at the same generating commit compared byte-identical (`cmp` exit 0).

Limits, honestly restated: exact decimal comparison is over the finite values representable in the task schema and their shortest round-tripping decimal representation; it is not a claim about arbitrary precision lost before schema validation. Tolerant matching remains existential and pairwise, not a transitive canonicalization. A copy that moves required aligned money beyond $100, or retains only partial non-zero payload overlap, remains outside the registered rule. The equal-shape replacement witness is precise but still a positive contamination signal rather than proof of provenance: a sufficiently coincidental complete payload alignment could in principle fire, though the clean audit and same-shape negative control measured zero. The audit remains internal synthetic control evidence only and is not external validation, human validation, or model-performance evidence. No measurement experiment was added, no inference was run, no benchmark labels or scores changed, and no evidence bytes were mutated other than the explicitly regenerated contamination audit artifact.

## R37. Priced benchmark stakes use a fixed synthetic-loss profile (non-measurement)

Status: non-measurement. No registered Holm family changes. Earlier results are untouched.

Question: what does a wrong benchmark verdict cost the payer-side reviewer of a monthly G702/G703, using only deterministic re-scoring of already committed task rows?

Decisions:

1. `docs/PRICED.json` is generated by `eval/scripts/priced.py` from frozen v0.2/v0.3/v0.4 tasks and existing predictor outputs; it does not run a model, alter gold labels, or create a measurement family.
2. Missed exceptions are defined by the CONTRACTS §2 recall rule through `plumb_forge.score.missed_exceptions`; a parse miss misses every expected exception. `misstatement_usd` is Decimal arithmetic. `PERCENT_OVERSTATED` prices at zero dollars because no money field moves. `WAIVER_MISSING` is reported as unwaived lien exposure and excluded from paid-loss totals.
3. The primary reviewer wage is $55.28/hour and the sensitivity wage is $40.23/hour, for the BLS construction-manager and accountant/auditor leads supplied in issue #21. In this autonomous wave those web pages could not be re-opened, so `docs/PRICED.json` and `docs/STAKES.md` label the wage inputs `assumed_pending_reverification` rather than freshly sourced. The 15 minutes to clear one false exception is an assumption, with 5- and 30-minute sensitivity columns. The vendor draw-review lead is context only and is not an input.
4. Dollar misstatement sizes are generator injection sizes, not measured real-world error rates or claim sizes. Path A rows and the 7B line are not priceable because committed artifacts do not carry the needed exception identities/rows; they are listed as `not_priceable`, never imputed.
5. Intervals use the house setting: percentile bootstrap over tasks, 10,000 resamples, seed 11. No decision claim is made beyond those executed rows.

Reading fixed now: this entry licenses a cost profile and stakeholder description only. It is not evidence that plumb works on real pay applications, not a payment-certification system, and not external validation. A future verification of the public wage pages can change only the input status label through a dated entry; it does not alter frozen benchmark evidence.

Validation for this entry: `forge/tests/test_priced.py` and `eval/tests/test_priced.py` cover the miss rule, Decimal pricing formulas, waiver separation, duplicate-copy pricing, oracle zero loss, always-PASS exposure, input status labels, and not-priceable reasons. `make priced-check` regenerates `docs/PRICED.json` byte-for-byte in the validation environment; exact final counts are recorded in the wave implementation report.

## 2026-12-09 — wave1-engineering — reproducibility, lint/type gates, and shared statistics (non-measurement)

Status: non-measurement. No benchmark data, gold labels, scoring semantics, registered metric, frozen protocol, seed, prediction row, or committed result artifact is intentionally changed.

Decision:

1. `make reproduce` is the one-command local reproduction path: `sync`, lint/typecheck, package tests, the artifact freshness checks, `status-check`, and `git diff --exit-code -- docs artifacts README.md`. The existing `v06-evidence-verify` target remains outside that path because its raw evidence bundle is gitignored and absent from a fresh clone; this is a limitation, not silent evidence.
2. Ruff and mypy are pinned development tools in all four packages, and the torch/llama runtime extras are pinned from the committed evidence (`torch==2.15.0+cpu`, `llama-cpp-python==0.3.38`). `LM_DIR` defaults inside the repository's generated-data tree rather than `/tmp`.
3. `plumb_forge.stats` is the single maintained home for the shared bootstrap/Holm helpers. The consolidation is required to preserve historical RNG-consumption order and artifact bytes; it is not a licence to change digits. Frozen v0.6 scan-packet code remains byte-identical in this branch. Its ruff/mypy exemptions are explicit in `pyproject.toml` because cosmetic edits to terminal evidence could invalidate recorded source hashes. This exemption is disclosed debt, not a claim that those modules are typed.
4. The v0.6 CLI migration is not implemented. The blocking trigger remains an owner-created and pushed annotated `v06-frozen-code` tag on the exact `code_commit` recorded in `artifacts/v06/freeze.json`. Until then only the migration map and fixture skeleton exist. `path-a-rescore` is likewise fail-closed until real adapter publication metadata and authorized Apple/MLX execution exist; the fixture mode is not an adapter result.
5. Ubuntu+macOS CI is configured for `make reproduce`. This wave was validated on Linux only, so no independent macOS outcome is claimed until the matrix runs.

Validation evidence available when this entry was written:

- `make lint`: exit 0. Ruff reported `All checks passed` for forge/model/eval/curriculum; mypy reported success for 22, 8, 16, and 13 source files respectively.
- Prior artifact freshness checks passed byte-for-byte for `docs/PATH_A_PAIRED.json`, `docs/SHORTCUT_GAP.json`, `docs/TRAINED_BASELINE.json`, and `docs/FLOORS.json` after the statistics consolidation. Final focused test counts and any incomplete full-run validation are recorded in the wave implementation report rather than transcribed here before execution.

Alternatives rejected: editing frozen v0.6 code to satisfy lint (rejected because the stopped measurement family is terminal evidence); regenerating artifacts to force green (rejected because byte identity is the acceptance criterion); inventing adapter hashes or a macOS result (always rejected).

## 2026-12-09 — post28-integration — priced lane merged onto the reproduction-path main (non-measurement)

Status: non-measurement. No benchmark data, gold label, scoring rule, seed, predictor output, or committed result artifact is changed; `docs/PRICED.json` regenerates byte-for-byte before and after every edit in this entry.

Decision:

1. The priced-stakes head `e5fd421` is merged with the wave1-engineering main `0f01265`. The conflicts were `.github/workflows/ci.yml`, `Makefile`, and `docs/DECISIONS.md` only. CI keeps the main reproduction path: the `artifacts-are-fresh` job runs `make reproduce` on Ubuntu and macOS, and the older per-target CI list is not restored. Both decision entries (R37 and the wave1-engineering entry) are kept verbatim; neither is rewritten.
2. `priced-check` is added to the Makefile `CHECKS` list exactly once, so `make reproduce` gates the priced artifact's freshness alongside the other offline checks and `eval/tests/test_reproduce.py::test_reproduce_covers_every_check_target` holds. It is not in `EXTERNAL_CHECKS`: it needs no network, no model, and no live state. CI therefore runs the priced check through `make reproduce` and nowhere else.
3. The lint/type gate inherited from main is applied to the priced lane rather than exempted. Corrected in `eval/plumb_eval/priced.py`, `eval/tests/test_priced.py`, and `forge/tests/test_priced.py`: import ordering and unused imports, exact `zip(..., strict=False)` parameters matching the prior implicit truncation semantics, heterogeneous-row types annotated as `dict[str, Any]`, a zero-runtime-effect `cast` for LM completion records, and `data_dir` coerced to `Path` at the top of `build_report`. No numeric code path, bootstrap draw, or rounding rule was altered; the artifact freshness check is the proof.
4. `eval/plumb_eval/priced.py` is fully typechecked and is not added to the `ignore_errors` legacy-module list in `eval/pyproject.toml`; that list keeps exactly the modules main placed there.

Validation for this entry:

- `make priced-check`: `docs/PRICED.json` matches a fresh run byte-for-byte after the corrections.
- `make status-check`: README status block current.
- Ruff `All checks passed` and mypy `Success` for forge (23 files), model (8), eval (18), curriculum (13).
- Focused pytest: `eval/tests/test_reproduce.py` + `eval/tests/test_claims.py` 18 passed; `eval/tests/test_priced.py` + `test_single_home.py` + `test_hub_manifest.py` 30 passed; `forge/tests/test_priced.py` + `test_stats.py` 13 passed.

Limits, honestly restated: the full `make reproduce` run (all freshness checks and the four complete test suites) was not re-executed end-to-end in the integration environment because of shared-VM clock cost; the floors/gap/leak/v04/lm-row/lm-controls checks were green on both parents and their inputs are unchanged by this merge, but that is an argument, not a re-measurement. The macOS CI leg remains unclaimed until the matrix runs. Wage inputs in the priced artifact remain `assumed_pending_reverification` per R37.
## R38. Claim ledger, front doors, and R28 design provenance (non-measurement docs correction)
- Date: 2026-12-09.
- Decision: Add `docs/CLAIMS.json`, generated `docs/RED-TEAM.md`, `docs/PLAN-STATUS.md`, `AGENTS.md`, `llms.txt`, and generated `docs/DECISIONS_INDEX.md`. Label the gpt-4o row RETRACTED and the DeepSeek row NOT_VERIFIED without deleting their numbers. Copy R28's design and critique into `docs/design/r28/`.
- Rationale: a stranger needs one claim-level ledger, one promise/trigger table, and one index rather than inference from 2,600 lines of study notes.
- Provenance correction: claim fields are machine-resolved JSON pointers through nested objects and arrays, and the R15 pilot form counts printed in README Limits are traced to cell-level fields in `docs/LM_CONTROLS.json` rather than classified as non-result prose.
- Evidence: `docs/design/r28/design.md` sha256 2d371e6e9f9339ddb6863bae22a8ec38eb4e50adc0816661395ca9a0e3c30b90; `docs/design/r28/design-critique.md` sha256 05c2f22f83863af35a252cb2b557e0f025a2c36db63f08bd3c7a30c7db349834. Both were read in full before copying; no secret, private person data, or clean-room-breaking implementation text was found. Earlier entries, including R28's outside path, are unchanged.
- Alternatives rejected: deleting retracted rows (loses the record); editing R28 (violates append-only entries); claiming Round 3 evidence without the missing rows.

## 2026-12-09 — post29-integration — claim-ledger lane merged onto the priced reproduction main (non-measurement)

Status: non-measurement. No benchmark data, gold label, scoring rule, seed, predictor output, model completion, or committed result artifact is changed.

Decision:

1. The claim-ledger head `832ea39220ed44987e085809542de2abf5a73a4d` is merged onto post-#29 main `2736aa7d95729bdb9adf3e385fdd36b30541744a`. The already merged R37 priced-stakes entry keeps its number. The not-yet-merged claim-ledger entry is renumbered from R37 to R38 in the merge integration, and `docs/CLAIMS.json` plus the generated decision index are updated consistently. Neither merged nor frozen decision text is rewritten.
2. The Makefile keeps both surfaces exactly once: `priced`/`priced-check` remain in the artifact freshness path, while `decisions-index`/`decisions-index-check` and `red-team`/`red-team-check` remain explicit generated-surface targets. `make status` continues to generate the README status block, including both priced stakes and the claim-status prefix for the stored 7B row.
3. The status renderer keeps the post-#29 priced section and the claim ledger's explicit NOT_VERIFIED status surface. The contrast-table presentation introduced by the claim-ledger branch is preserved only where it reads the same committed artifacts; no numeric result is recomputed or reinterpreted by this integration entry.

Validation required before publication: exact-head independent verification of generated status/decision-index byte identity, focused claim/provenance tests, priced freshness, and lint/type checks. This integration does not claim external validation, real-pay-application performance, human review, or a new measurement outcome.

## R39. BLS wage inputs re-verified unchanged for priced stakes (non-measurement)

- Date: 2026-12-10.
- Status: non-measurement. No registered Holm family changes. No benchmark task, gold label, scoring rule, seed, predictor output, frozen evidence byte, or earlier result is changed.
- Decision: the two public BLS Occupational Outlook Handbook pages named in issue #21 were re-opened before the priced artifact was regenerated. The Construction Managers page's Quick Facts showed 2025 median pay of $114,990 per year / $55.28 per hour at the final URL `https://www.bls.gov/ooh/management/construction-managers.htm`; the Accountants and Auditors page's Quick Facts showed 2025 median pay of $83,680 per year / $40.23 per hour at the final URL `https://www.bls.gov/ooh/business-and-financial/accountants-and-auditors.htm`. These hourly figures exactly match the numerical R37 inputs, so the wage values, minute assumption, sensitivity values, formulas, and all priced rows remain numerically unchanged; only input status, accessed date, and provenance text change.
- Access limitation recorded: direct HTTPS requests to `www.bls.gov` from this cloud VM returned HTTP 403. The page content was instead read through the read-only text-rendering mirror `r.jina.ai` for those exact public URLs, whose rendered content reported the BLS final URLs above. `docs/PRICED.json` may therefore mark the inputs `sourced`, but its provenance must name this access path and must not claim a direct browser render or owner/external review.
- The 15 minutes to clear one false exception remains assumed, with 5 and 30 minutes as sensitivity values. No vendor marketing claim becomes an input.
- Alternatives rejected: silently treating the old `assumed_pending_reverification` labels as current after re-access; silently swapping wage values if they had moved; and presenting the access-path limitation as direct BLS browser verification.
- Reversal trigger: if either BLS page is directly re-opened later and shows a different current median-pay figure, a new dated entry must be committed before `docs/PRICED.json`, the README status block, or `docs/STAKES.md` is regenerated for that change.

## 2026-12-10 — v07-generator-prefreeze — trade-name repair is version-gated (pre-output, non-measurement)
- Decision: Add benchmark version `0.7` as the v0.5 narrow-band cue twin with one vocabulary substitution: the misspelled trade string `Speculaing` at `WORK` index 5 is replaced by the real trade name `Specialties` only when the caller explicitly selects cue/benchmark version `0.7`. Versions v0.1 through v0.6 keep the historical vocabulary byte-for-byte; v0.6 scan-multidoc generation is not rerouted through the new version. v0.7 uses decimal retainage rounding, and `CONTRACTS.md` is amended to say so. This entry is written before implementing the version or comparing any v0.5/v0.7 generated output.
- Rationale: `random.sample` draws positions in the vocabulary list, so replacing one same-position string changes only the emitted text when the draw reaches index 5. Publishing older files requires the historical string to remain in the default vocabulary, while issue #6's regeneration window is the v0.7 generator mode registered by issue #22.
- Evidence required before acceptance: `forge/tests/test_trade_name.py` must prove (a) v0.7 is identical to v0.5 after substituting exactly `Speculaing` -> `Specialties` in serialized pay applications, including task ids and gold exception types, and (b) the published seed-777 rows named in issue #6 keep the original text under the historical generator versions. Existing artifact digest/freshness checks must remain byte-identical for v0.2-v0.5.
- Scope limits: this is prefreeze machinery only. It is not a v0.7 benchmark freeze, pilot, seed derivation, model run, evaluation outcome, publication, or claim that any v0.7 data exists. Reversal is removal of version `0.7` from the version tables before any freeze or generated v0.7 benchmark output exists; after a freeze, reversal requires a dated deviation entry.
- Alternatives rejected: editing `WORK` in place (changes published payload bytes and digests); documenting the typo without a versioned fix (leaves issue #6 open in the next regeneration window); treating the owner's example `Specialties` as an outcome measured from data (it is a bounded vocabulary choice within the issue, not evidence).

## R40. H2H prefreeze harness: rounding-correct oracle path, field-level P/R/F1, seeded training, Tesseract arm parser, perfect-extraction ceiling (pre-measurement, harness only)

Status: pre-measurement, harness only. This entry licenses code construction for issue #23's prefreeze autonomous units. It is not the H2H freeze: no arm has run, no pilot exists, no evaluation file is read by any arm, `artifacts/h2h/freeze.json` does not exist, and the `h2h-freeze` tag is neither created nor authorized. Nothing in this wave is H2H evidence, a model outcome, or a measurement of any arm; the ceiling control is a pipeline correctness test that must score 1.0 by construction, not a result.

Decisions:

1. `oracle_from_extraction` gains a `rounding` parameter, default `"float"`, passed through to `plumb_forge.verify.verify`. The default is unchanged so v0.1/v0.2 rows rescore byte-identically. `benchmark_eval` passes `task_rounding(t)` at the extract-mode oracle call site, closing the correctness bug issue #23 names: from v0.4 on, gold retainage is decimal half-up, and a perfect extraction scored under binary-float rounding can disagree with gold on a half cent. Rows also carry `field_prf` beside `field_accuracy`.
2. `field_prf(ext, gold)` is field-level precision/recall/F1 in prior extraction benchmarks' own terms (Q2's readout): lines matched by description with a positional copy-index tiebreak for DOUBLE_COUNT duplicates, money and percent within the 0.005 tolerance, plus a form-exact flag. It is a scoring-lens addition, not a change to any registered metric, and no committed artifact is regenerated by it.
3. `trainer_kwargs` now passes `seed` and `data_seed` from config, and `plumb_model.train` accepts `--seed`, overriding `SEED_TRAIN` for that run and writing `plumb_train.json` (`seed`, `data_sha256`, `base_model`, `base_revision`, `render`, `epochs`) beside the adapter. This is a recipe change and is recorded here as one: every past extract adapter trained on the library-default seed because neither key was passed; the H2H freeze must state that A2's seeds 0/1/2 are explicit while A2-pub's is the library default of its day. No training is run or claimed in this wave; training remains AWS-only.
4. `eval/plumb_eval/ocr_parse.py` is arm A3's parser: Tesseract TSV over the official scan, grouped into printed lines, parsed by layout regexes into a `PayApplication`. Descriptions snap to the public `WORK` vocabulary within edit distance 2; an unmatched row is a parse miss (the parser returns `None`), never a guess. The parser reads no gold and no task metadata; the contract sum is context-side and the oracle takes it from `ctx` as for A1/A2. The harness fails closed: missing Tesseract raises `TesseractUnavailable` rather than emitting anything scoreable, and empty or absent task input raises rather than producing a vacuous pass. Tesseract output is host-dependent (the pitfalls in issue #23 say so); the committed compact rows, when they exist, will be the evidence, and this wave commits no rows.
5. `eval/plumb_eval/ceiling.py` is the perfect-extraction ceiling control: gold `PayApplication` through the oracle under `task_rounding(t)`, scored by `score_predictions`. It must score verdict accuracy 1.0 by construction; it is a pipeline test, not a result, and any reading below 1.0 is a harness defect, not evidence. Because a perfect extraction round-trips the printed fields exactly, the forge-side path is identical by construction to `oracle_from_extraction` over a perfect extraction; the model-side test in `model/tests/test_extract.py` proves that equivalence on decimal-rounding versions.
6. No frontier, zero-shot, or trained arm is run; no GPU is used; no pilot, freeze, report, or H2H table exists after this wave. The pilot P0, the `h2h-freeze` tag push, the AWS training of A2 seeds, the registered runs, and `docs/H2H.json` remain blocked on the owner-approved AWS budget, on #22's v0.7 evaluation files, on #7's adapter-of-record recovery, and on owner authorization of outward tag pushes, exactly as issue #23 sections 5-7 state.

Validation for this entry: `model/tests/test_extract.py` covers the decimal-rounding perfect-extraction reproduction on 300 v0.4 tasks, the unchanged float default on v0.2, and `field_prf` perfect/one-misread behavior; `model/tests/test_train_config.py` covers seed plumbing; `eval/tests/test_ocr_parse.py` covers the clean-render round trip and the parser's input surface; `eval/tests/test_h2h_ceiling.py` covers the ceiling control and its fail-closed behavior. Exact command output is in the wave implementation report, not transcribed here before execution.

Alternatives rejected: rescoring any committed artifact under the corrected rounding (rejected - frozen evidence is immutable; the fix applies to new runs); skipping or weighting OCR lines the parser cannot read (rejected - a parse miss is a wrong verdict by CONTRACTS.md, and filtering would fabricate skill); claiming the ceiling control as evidence of extraction quality (always rejected - it is a pipeline test); running any arm on laptop hardware (rejected - training and GPU inference are AWS-only, and this lane is harness construction only).

## R41. Pre-measurement A3 vocabulary union correction for v0.7 scans (harness-only)

- Date: 2026-12-10.
- Status: pre-measurement harness correction. No H2H benchmark outcome, OCR benchmark outcome, pilot, freeze, training run, arm execution, model output, or result artifact exists or is created by this correction. The stopped v0.6 scan-packet family remains terminal frozen evidence and is not rerun, revived, or rewritten.
- Decision: arm A3's scan parser in `eval/plumb_eval/ocr_parse.py` snaps schedule-of-values descriptions against the union of the static public generator vocabularies `WORK` and `WORK_V07`, with exact duplicates collapsed once. A candidate is accepted only when exactly one distinct vocabulary string is within edit distance 2; zero and multiple in-radius matches are both parse misses. Embedded implementation and test provenance that cited the H2H harness decision by its pre-merge number R39 is corrected to renumbered R40. Frozen R40 decision text, canonical R39 BLS text, historical entries, generated benchmark bytes, and frozen evidence are not rewritten.
- Rationale: v0.2-v0.6 scans can legitimately print `Speculaing`; v0.7 scans can legitimately print the same-position repaired string `Specialties`. The parser is forbidden to read task or benchmark-version metadata, so a version-conditioned vocabulary would require exactly the metadata the arm may not inspect. The union is static public generator code, identical for every scan, and therefore supplies no per-task, gold, seed, context, or outcome information. It is version-agnostic, not version-aware.
- Vocabulary-distance reasoning: `Speculaing` and `Specialties` are edit distance 5 apart. By the triangle inequality, no string can be within edit distance 2 of both; therefore any cross-twin snap would require at least three OCR edits from the printed twin, outside the parser's correction radius. The union neither creates nor detects such severe corruption. The broader claim that all public-vocabulary radius-2 neighborhoods are disjoint is false: the historical vocabulary already contains the close pairs (`Sitework`, `Millwork`), (`HVAC`, `Tile`), and (`Paint`, `Tile`). The correction is nevertheless coherent because exact machine-checkable comparison shows that adding the one distinct v0.7 string adds no new distance-at-most-4 pair, and `Specialties` is at minimum distance 5 from the historical vocabulary. Remaining ambiguity is historical, not introduced by the union; every multiple-match point in those pre-existing collision zones now fails closed instead of letting nearest distance or list order choose. This reasoning bounds vocabulary snapping only. It is not a claim about Tesseract accuracy, scan quality, or benchmark performance.
- Negative controls required: `eval/tests/test_ocr_parse.py` must directly test that exact `Speculaing` snaps to `Speculaing`, exact `Specialties` snaps to `Specialties`, their distance is 5, the union adds no close pair beyond the three pinned historical pairs, the constructed equidistant midpoint `TiAC` returns no snap, and the asymmetric two-match interior point `Milework` also returns no snap. A real Tesseract round trip must parse the same seed-777/position-303/cue-404 task in v0.5 with `Speculaing` and in v0.7 with `Specialties`; in each real OCR line layout, replacing that trade text with unmatched `Zebra Quilting` must return `None`. Existing garbage-input and unsnappable-row parse-miss tests remain in force.
- Scope limits: this entry neither licenses nor claims any H2H/OCR measurement. `artifacts/h2h/freeze.json`, `docs/H2H.json`, pilot rows, registered arm rows, a freeze tag, AWS training, GPU use, external review, and publication remain absent/unauthorized unless their own explicit governance and owner approvals later exist. Reversal before any measurement is removal of the union or replacement by another explicitly governed task-blind vocabulary; after any freeze or measurement, reversal requires a dated deviation entry.
- Alternatives rejected: keeping `WORK` only (clean v0.7 scans carrying the registered repaired trade parse-miss); reading benchmark version or task metadata to select a vocabulary (violates arm input boundaries); replacing historical `WORK` in place (changes frozen historical payload semantics); accepting nearest or order-dependent ambiguity inside a collision zone (a hidden guess); and treating the perfect-extraction ceiling or parser round trips as arm outcomes.

## R42. Pre-measurement A3 Tesseract segmentation correction (harness-only)

- Date: 2026-12-10.
- Status: pre-measurement harness correction. No H2H benchmark outcome, OCR benchmark outcome, pilot, freeze, training run, arm execution, model output, or result artifact exists or is created by this correction. It corrects only how the scan image is segmented for OCR.
- Decision: arm A3's Tesseract invocation is fixed to page-segmentation mode 4 (`TESSERACT_PSM = "4"`), a single column of text of variable sizes, because that is the printed G702/G703 form's actual layout. The earlier mode 6 uniform-block invocation is not used.
- Evidence for the correction: continuous-integration failures on Ubuntu 26.04/Tesseract 5.5.0 and macOS showed clean-render parse misses for scans that local Tesseract 4.1.1 parsed. A premeasurement harness diagnosis reproduced the version difference in an Ubuntu 26.04 container: under mode 6, Tesseract 5.5.0 read the fixed-width printed percent `1.050` as `1.0050` in the failing rows; under modes 3 and 4 it read `1.050`. Mode 4 was selected because it names the single-column layout explicitly. In the same harness diagnosis, all 30 clean difficulty-below-0.3 test scans round-tripped exactly under mode 4 with both Tesseract 4.1.1 on this VM and Tesseract 5.5.0 in the Ubuntu 26.04 container. This is parser-harness evidence only; it is not an OCR benchmark score, not arm performance, and not evidence about noisy or augmented scans.
- Invariants preserved: the parser still reads no gold, task metadata, benchmark version, expected verdict, or answer context; public-vocabulary snapping and ambiguity failure are unchanged; numeric repair still never invents digits; a missing Tesseract binary or malformed row remains a parse miss/fail-closed condition. Frozen evidence and historical generated benchmark bytes are unchanged.
- Regression requirement: the clean-render round-trip test remains mandatory rather than skipped, and the exact segmentation mode is pinned by test. Any future OCR-engine or segmentation change requires its own dated pre-measurement entry with cross-version clean-render evidence.
- Scope limits: `artifacts/h2h/freeze.json`, `docs/H2H.json`, pilot rows, registered arm rows, a freeze tag, AWS training, GPU use, external review, and publication remain absent/unauthorized unless their own explicit governance and owner approvals later exist. Reversal before any measurement is replacement by another explicitly governed segmentation invocation with equal or stronger cross-version harness evidence; after any freeze or measurement, reversal requires a dated deviation entry.
- Alternatives rejected: truncating the hallucinated trailing zero (rejected because text-only repair would discard a digit without geometric proof and violate the no-invented-digits boundary); skipping clean-render tests on host-version differences (rejected because a green suite without the arm's engine would fabricate harness coverage); using benchmark-version or task metadata to choose OCR settings (rejected because the arm may not read that metadata); and treating this diagnostic round trip as a measurement outcome (always rejected).

## R43. Pre-measurement A3 coordinate-aware OCR reconstruction (harness-only)

- Date: 2026-12-10.
- Status: pre-measurement harness correction. No H2H benchmark outcome, OCR benchmark outcome, pilot, freeze, training run, arm execution, model output, or result artifact exists or is created by this correction. It corrects only how Tesseract TSV word geometry is reconstructed into printed numeric tokens.
- Decision: arm A3's parser stops whitespace-tokenizing the numeric zone. Tesseract TSV word boxes are carried into the parser at 1x scale; consecutive numeric fragments within a printed line are concatenated in x order when their horizontal gap is at most `FRAGMENT_MERGE_TAU = 5.0` original-image pixels, and a gap strictly inside the margin band (5.0, 6.0) is an ambiguity that fails closed to a parse miss. The tau is derived, not fitted: the generator's percent column is always exactly five characters in a width-6 field followed by a separator space, so real column gaps are structurally at least two space advances (6px) of the public print font, while measured phantom intra-token splits (Tesseract segmenting one printed money token at comma/digit boundaries) reach at most 4.7px across 30 clean scans under Tesseract 4.1.1/5.5.0. Geometry decides grouping only; every digit in the output is a digit Tesseract read, and no digit is invented, truncated, or reordered. The percent-anchored merge handling for genuine dropped-space column merges in `_fit_row` is unchanged.
- Multi-pass disagreement control: each scan is OCR'd at upscale 3x and 4x at the pinned `TESSERACT_PSM = "4"` and parsed independently; the scan is accepted only when both passes produce identical values for every field, and any disagreement or single-pass miss is a parse miss. This converts silent host-dependent wrong values into explicit misses and makes residual engine dependence visible in the miss count.
- Invocation observability: Tesseract argv construction is factored into one pure function; the test suite monkeypatches `subprocess.run`, captures the real argv, and asserts `--psm` is the pinned constant and `tsv` is the output format, closing the constant-only pin bypass R42 left open. `parse_provenance()` emits the exact `tesseract_version()` string, PSM, upscale factors, and host platform alongside every parse path for the freeze to record.
- Invariants preserved: the parser reads no gold, task metadata, benchmark version, expected verdict, or answer context; public-vocabulary snapping and ambiguity failure are unchanged; a missing Tesseract binary or malformed row remains a parse miss/fail-closed condition; scoring tolerances and the mandatory never-skipped clean-render round trip are untouched; frozen evidence and historical generated benchmark bytes are unchanged. The stopped v0.6 scan-packet family remains terminal frozen evidence.
- Regression requirements: synthetic TSV fragmentation fixtures reproducing the measured phantom-split patterns (comma splits, mid-digit splits, overlapping boxes) must parse correctly; margin-band gaps must miss; the argv-capture test must pass; a disagreement-injection test (one pass mutated) must miss. The exact parse-miss behavior is unchanged in shape: a parse miss is `None`, never a guess or partial row.
- Scope limits: `artifacts/h2h/freeze.json`, `docs/H2H.json`, pilot rows, registered arm rows, a freeze tag, AWS training, GPU use, external review, and publication remain absent/unauthorized unless their own explicit governance and owner approvals later exist. If the phantom-split and column-gap populations overlap on a future host, the lane must stop rather than tune tau to CI. Reversal before any measurement is replacement by another explicitly governed reconstruction with equal or stronger cross-version harness evidence; after any freeze or measurement, reversal requires a dated deviation entry.
- Alternatives rejected: fixed pixel-grid column cropping (the print font is proportional; measured column positions vary row to row); further PSM/flag iteration (the instability is word-level segmentation, invariant to page segmentation mode); accepting host-dependent misses as-is (leaves the parse surface a function of the CI runner build); weakening round-trip gates or tolerances (rejected outright); character-level OCR (overcomplex and itself host-dependent).

## R44. R43 multi-pass configuration correction before implementation completion (harness-only)

- Date: 2026-12-10.
- Status: pre-measurement harness correction amending R43's open configuration choice before any measurement. No H2H benchmark outcome, OCR benchmark outcome, pilot, freeze, training run, arm execution, model output, or result artifact exists or is created. R43's text is append-only and is not rewritten; this entry supersedes only its upscale-pair choice.
- Decision: the two independent OCR configurations are page-segmentation modes 4 and 3 at fixed upscale 3x (`OCR_CONFIGS = ((3, "4"), (3, "3"))`), replacing R43's upscale 3x/4x pair at fixed mode 4. The first pass remains the R42-pinned mode 4; mode 3 is the second independent configuration exactly as the round-86 audit's D3 offered ("or PSM 4 + PSM 3, the choice pinned in the premeasurement entry"). Segmentation-mode diversity is stronger independence than raster-scale diversity for the measured failure class, which is word-level segmentation noise.
- Evidence for the correction: during implementation, before any commit of the redesigned parser, premeasurement harness diagnosis on locally rendered clean scans showed Tesseract 4.1.1 at upscale 4x/PSM 4 misreading the printed percent `0.435` as `0.485` on scan `pay-777-499380107` while upscale 3x read it correctly - a rasterization-dependent digit confusion that the disagreement control correctly converted into a parse miss. Because the mandatory never-skipped clean-render round trip requires both configurations accurate on clean scans, and because R42's harness diagnosis already validated both modes 3 and 4 reading fixed-width percents correctly under Tesseract 4.1.1 and 5.5.0, the mode-diverse pair at fixed upscale is the coherent premeasurement choice. Modes 4 and 3 both read every field of that scan correctly at upscale 3x in the same diagnosis. This is harness evidence only, not an OCR benchmark score or arm performance.
- Invariants preserved: everything else in R43 stands - geometric fragment grouping with tau 5.0 and the fail-closed margin band, no invented or truncated digits, exact-agreement acceptance across both passes, argv observability, provenance emission, no gold or task metadata, untouched scoring tolerances and round-trip gates. Mode 6 remains prohibited by R42's rationale; the pinned primary mode remains 4 and the argv-capture test asserts it.
- Scope limits and reversal: as R43. If either configuration degrades the clean round trip on a future host, the lane stops and reports the miss rather than tuning to CI.

## R45. R43 margin-band ambiguity scope correction from cross-version harness evidence (harness-only)

- Date: 2026-12-10.
- Status: pre-measurement harness correction amending R43's ambiguity scope before any measurement. No H2H benchmark outcome, OCR benchmark outcome, pilot, freeze, training run, arm execution, model output, or result artifact exists or is created. R43/R44 text is append-only and not rewritten.
- Decision: the margin-band ambiguity rule (gaps strictly inside (5.0, 6.0) original-image pixels fail closed) applies only where a column boundary can exist - multi-column G703 rows. Numbered single-value summary lines (the G702 lines and the contract-sum line, structurally identified by a leading `N.` line-number word) carry exactly one money value after the label colon, so no column boundary can exist inside their numeric tail and a numeric-numeric gap there can only be a segmentation artifact. The digit extraction for those lines already concatenates every digit in the tail regardless of grouping, so grouping is semantically irrelevant there. The row rule is unchanged: in a G703 row a margin-band gap is ambiguous and misses.
- Evidence for the correction: cross-version harness diagnosis in an ephemeral ubuntu:26.04 docker container (Tesseract 5.5.0, read-only repository mount) over the implementation's own premeasurement scans showed every margin-band gap (5.33px, 5.67px) occurring exclusively in numbered single-value summary lines (`6. Less prior payments` tails such as `395,65`+`1.42` and `339,`+`463.21`), while every numeric-numeric gap inside G703 rows on the same scans was either a small phantom split or a real column boundary of at least 6.33px - no overlap in the row population. Treating the summary-line hits as ambiguous was a false positive that dropped lines whose digit content is grouping-invariant. This is harness evidence only, not an OCR benchmark score or arm performance. The round-86 audit's stop condition (row-population overlap) did not fire: the overlap exists only in a line class where no column boundary can exist.
- Invariants preserved: geometric grouping still never invents, truncates, or reorders digits; row-level ambiguity still fails closed; exact-agreement multi-pass acceptance, argv observability, no gold or task metadata, untouched scoring tolerances and round-trip gates all stand.
- Scope limits and reversal: as R43/R44. If a margin-band gap is ever observed inside a G703 row population that overlaps phantom-split geometry, the lane stops rather than tuning tau.

## R46. Canonical OCR instrument boundary after R44 host-stop (pre-measurement harness-only)

- Date: 2026-12-10.
- Status: pre-measurement harness boundary. No H2H benchmark outcome, OCR benchmark outcome, pilot, freeze, training run, arm execution, model output, scan-arm measurement, or result artifact exists or is created by this entry. It is written before implementing the boundary. R43-R45 text is append-only and unchanged; the host-tolerant portability interpretation of that lane is stopped by R44's own rule after the macOS/Tesseract 5.5.5 clean-roundtrip miss.
- Decision: live render+OCR+parse evidence has exactly one canonical evidence environment: linux/amd64, an OCI runtime built from `ubuntu@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd`, pinned runtime/renderer dependency resolution, pinned Ubuntu Tesseract package versions, recorded executable/library/traineddata hashes where technically readable, exact OCR argv/configuration, and a positive instrument fingerprint. A runtime that is absent, outside linux/amd64, or fingerprint-mismatched is not an evidence environment. It must fail closed or make no evidence claim; it must not silently substitute whatever host Tesseract happens to be present.
- The mandatory 30-clean-scan live render+OCR+parse roundtrip remains full strength inside the canonical environment: same task draw, exact two-pass agreement, same fields and tolerances, no sampling, skip, tolerance relaxation, retry, artifact-dependent pass conversion, or hiding of parse misses. This entry moves the environment boundary; it does not weaken scoring or parser semantics.
- Parser regression is separated from engine liveness. Immutable provenance-carrying TSV fixtures record input PNG hash, generating host/platform/architecture, engine/runtime/argv provenance, raw or canonical TSV bytes, and the governed parser outcome. Cross-platform parser tests use those fixtures and never assert that a future live engine emits the same TSV. New foreign-host observations are additive provenance-carrying fixtures, not edits to existing fixtures.
- Support matrix: canonical pinned linux/amd64 OCI runtime is the only supported live-OCR evidence lane. Noncanonical native Linux OCR is diagnostic-only. Native macOS/Homebrew OCR is unsupported for live-OCR evidence unless separately hermetically pinned; parser fixture/unit tests may still run there. Absence of the canonical runtime means fail closed/no evidence claim. Documentation and CI must state this matrix and must not claim equivalent native cross-host coverage.
- Failure-only OCR diagnostics are permitted outside the repository, bounded in count/size and allowlisted to failing-scan PNG/TSV/engine/runtime metadata plus a hash manifest. Diagnostic artifacts are post hoc boundary evidence only: tests must not read them for assertions, retries, skips, gold input, or conversion of failure to pass.
- Coordinate reconstruction may remain inside this pinned instrument because R45 scoped its ambiguity rule from measured harness geometry; it is not further tuned here. Tau, PSM configuration, grouping thresholds, and parser heuristics are unchanged.
- Validation required: focused regression tests for fingerprint mismatch/refusal, impossibility of silent host substitution, fixture provenance/tamper rejection, truthful support-matrix documentation, unchanged canonical roundtrip strength, no artifact-dependent pass logic, and diagnostic bounds. If canonical container validation is feasible on the implementation host, it must be run exactly and reported as harness validation only.
- Scope limits: `artifacts/h2h/freeze.json`, `docs/H2H.json`, pilot rows, registered arm rows, a freeze tag, AWS training, GPU use, external review, and publication remain absent/unauthorized unless their own explicit governance and owner approvals later exist. Reversal before any measurement requires another dated premeasurement entry; after any freeze or measurement, reversal requires a dated deviation entry.
- Alternatives rejected: further tau/PSM/repair iteration against CI (barred by R44); treating recorded TSV fixtures alone as live-engine evidence; requiring unpinned macOS/Homebrew equality; silent skips; weakening exact roundtrip or scoring tolerances; changing the printed benchmark surface to satisfy OCR; and artifact-dependent pass logic.

## R47. Supplemental verbatim priced-stakes input and formula profile (non-measurement)

- Date: 2026-12-11.
- Status: non-measurement. No registered Holm family changes. No benchmark task, gold label, scoring rule, seed, predictor output, frozen evidence byte, measured number, or earlier result is changed. This entry supplements R37 and R39; their append-only text is not rewritten.
- Decision: the complete input table and per-type formula table prescribed by issue #21 are fixed here verbatim for traceability. They describe deterministic re-scoring of existing benchmark rows, not a new experiment, external validation, or measured real-world savings.

### Inputs

| Input | Value | Status | Source |
|---|---|---|---|
| Reviewer wage, primary | $55.28 per hour | sourced | US Bureau of Labor Statistics, Occupational Outlook Handbook, "Construction Managers", median pay, May 2025. https://www.bls.gov/ooh/management/construction-managers.htm, accessed 2026-12-09 |
| Reviewer wage, sensitivity | $40.23 per hour | sourced | BLS OOH, "Accountants and Auditors", median pay, May 2025. https://www.bls.gov/ooh/business-and-financial/accountants-and-auditors.htm, accessed 2026-12-09 |
| Minutes to clear one false exception | 15 (sensitivity 5 and 30) | **assumed** | No public per-exception figure was found. Context only: one vendor claims a manual review of a 40-line draw takes 4 to 6 hours (Build, "Construction Draw Review with AI", https://build.inc/insights/ai-construction-draw-review-payment-applications, accessed 2026-12-09). That is a vendor marketing claim, so it is not used as an input |
| Misstated amount per exception | from task fields | derived | `misstatement_usd` below. Its sizes come from `forge/src/plumb_forge/generate.py:49-57` and are synthetic |
| Cost of holding a clean form | not priced | named | The contractor waits for payment. No sourced rate exists in the repo, so it is reported as a rate of holds, not in dollars |

### Formulas

For a predictor P on a file of n tasks:

- `missed_usd_per_form = (1/n) Σ_t Σ_{e ∈ missed(t)} m(e)`, where `missed(t) = missed_exceptions(t.expected, P(t))`. A parse miss misses every expected exception.
- `unwaived_usd_per_form` is the same sum restricted to `WAIVER_MISSING`. It is reported in its own column because it measures lien exposure, not money paid twice. It is excluded from `missed_usd_per_form`.
- `false_exceptions_per_form` is the mean of the score rows' `fp` field (scorer 3, `CONTRACTS.md:59-65`).
- `review_hours_per_form = false_exceptions_per_form × minutes / 60`, and `review_usd_per_form = review_hours_per_form × wage`.
- `held_clean_rate` is the share of PASS-gold tasks predicted FLAG. `passed_flag_rate` is the share of FLAG-gold tasks predicted PASS.
- Interval: percentile bootstrap over tasks, 10,000 resamples, numpy seed 11. This is the house setting (`docs/DECISIONS.md:1221-1224`).

`m(e)`, per type, mirrors the comparisons at `forge/src/plumb_forge/verify.py:146-223`:

| Type | m(e) in dollars |
|---|---|
| `MATH_ERROR` this-period | abs(this_period − (cumulative − prior)) |
| `MATH_ERROR` balance | abs(balance − (contract_amount − cumulative)) |
| `OVERPAYMENT` | cumulative − contract_amount |
| `PERCENT_OVERSTATED` | 0; it is priced in hours only, because no money field moves |
| `TOTAL_MISMATCH` (1) | abs(Σ contract_amount − contract_sum) |
| `TOTAL_MISMATCH` (2) | abs(Σ cumulative − completed_stored) |
| `RETAINAGE_ERROR` | abs(less_retainage − retainage_due(completed_stored, retainage_pct, task_rounding(task))) |
| `PRIOR_PAYMENT_ERROR` | abs(current_due − (completed_stored − less_retainage − prior_payments)) |
| `CO_EXCEEDED` | applied_amount − approved_amount |
| `DOUBLE_COUNT` | cumulative of the duplicated line (the amount billed twice) |
| `WAIVER_MISSING` | current_due − waiver_amount (exposure column only) |

- Assumed-input rule: an input marked `assumed` is printed as assumed wherever it is used. In particular, the 15-minute false-exception clearance time remains assumed with 5- and 30-minute sensitivities, while the wage-input provenance and access-path limitation remain as recorded in R39 and `docs/PRICED.json`.
- Boundary: dollar amounts are synthetic generator injection sizes. They are not measured error sizes on real pay applications, not savings, not a payment-certification outcome, and not evidence of model performance beyond the already committed deterministic rows. Path A rows and the 7B line remain not priceable where committed rows do not carry the necessary exception identities; no missing identity or row may be imputed.
- Alternatives rejected: pricing Path A from imputed exception identities; summing waiver exposure into paid loss; treating vendor marketing context as a sourced per-exception clearance time; and silently treating the synthetic totals as real-world savings.

## R48. PLUMB-V07-CONFIRM autonomous prefreeze harness (harness-only)

- Date: 2026-12-11.
- Status: pre-measurement harness and governance only. No v0.7 evaluation seed artifact, generated evaluation row, training output, pilot reading, raw completion, paired analysis, measurement card, or result exists or is created by this entry. The stopped v0.6 scan-packet family remains terminal frozen evidence and is not rerun, revived, or rewritten. CONTRACTS.md, benchmark golds, existing frozen evidence, and prior decision text are unchanged.

Decision:

1. `eval/plumb_eval/v07.py` and `eval/scripts/v07.py` implement the autonomous prefreeze/post-freeze boundary: deterministic seed derivation, a complete owner-fillable draft freeze payload, pilot-artifact validation, seed/data authentication, contamination gating, row schema validation, manifest verification, floor/ceiling scaffolding, registered contrast machinery, and fail-closed `freeze`, `seeds`, `data`, `floors`, `report`, `report --check`, and `manifest` commands. The CLI derives seeds only from an annotated tag visible on origin. It does not create seeds, data, rows, or reports while freeze provenance or registered inputs are absent.
2. The draft payload fixes the power arithmetic, primary and secondary arm families, floors, binding-floor rule, ceilings, text/tabular recipe surface, Ornith-source pin fields, pre-registered readings, stopping rule, and an empty deviations list. `resource_caps.instance_hours_cap` remains blank because it is an owner decision; pilot numeric fields remain blank because P0 has not run. The base-model repository/revision/license and Ornith repository/revision/file digest recorded in the draft are pins observed from public Hub metadata, not measurements.
3. `curriculum/scripts/hf_train_text.py` and `curriculum/scripts/hf_eval_text.py` are real lazy-import CUDA implementations of the frozen text recipe surface: canonical prompt bytes, transformers+peft bf16, LoRA rank 16/alpha 32/dropout 0.05 on the last 16 layers, lr 1e-5, 8 epochs, max sequence 2048, greedy 300-token evaluation, strict parse failure as null prediction, verbatim raw-completion sidecar, and v0.7 row output. They were not executed here; repository tests exercise only importable/config/masking behavior and never download weights.
4. `eval/scripts/trained_baseline.py train` now makes `--train {fixed,random}` mutually exclusive with `--train-file`; train-file mode requires an explicit output directory and emits authenticated v0.7 row files only when supplied or sibling evaluation files exist. It was not trained here.
5. Prefreeze tests require absence of v0.7 evidentiary objects while the tag boundary is absent, reject misaligned or fabricated row payloads, reject missing/stale manifest digests, authenticate generated-file digests in temporary fixtures, and enforce tag ancestry once legitimate post-freeze evidence exists.

Explicit blockers unchanged and owner-controlled: the next free protocol-freeze decision number and its entry, an actual P0 pilot on authorized AWS train-split data, the owner instance-hours cap, final verification/pinning of external model and Ornith revisions, committing the freeze payload, creating and pushing annotated tag `v07-freeze`, deriving production seeds, generating production data, AWS training/inference, copying raw-completion archives back, and only then report/status/figure work. No push, tag, upload, AWS action, training, inference, or measurement is authorized by this entry.

Reversal or amendment: only a new dated decision entry before affected outcomes are inspected. A change after the eventual freeze is a deviation entry, never an edit to the freeze entry.

## R49. v0.7 prefreeze harness authentication correction (harness-only)

- Date: 2026-12-11.
- Status: pre-measurement harness correction only. No v0.7 evaluation seed artifact, generated evaluation row, training output, pilot reading, raw completion, paired analysis, measurement card, or result exists or is created by this entry. R48's append-only substance is unchanged; only its Date/Status bullets were formatted so the generated index can parse metadata. The stopped v0.6 scan-packet family remains terminal frozen evidence and is not rerun, revived, or rewritten.
- Decision: correct the rejected R48 harness boundary before any freeze or run:

1. Downstream `data`, `floors`, and `report` input loading must authenticate the seeds artifact against the freeze's exact seed-rule hash and tag, verify the local and origin annotated tag object SHA exactly as well as the peeled commit, compare the supplied freeze bytes with the freeze blob at the tag target, and re-derive all evaluation/train seed triples from that commit. Handwritten or nonmatching seeds are hard errors.
2. Manifest verification compares exact evidence key sets in both directions and exact digest/byte metadata; missing files, extra nonexistent entries, and absent raw archives are errors. Every admitted row must name raw output evidence, and the named member must exist exactly once in a raw tar.xz archive, hash exactly, and contain one raw output per authenticated evaluation task in exact task order.
3. v0.7 `--train-file` mode requires the post-freeze seeds/data digest artifact, the canonical train-tab file, and exactly canonical eval-0 through eval-4 inputs whose byte/count/signature/image digests match that artifact. Emitted tabular row and `_training.json` metadata carry the train-file and seeds digests, and downstream row validation checks them. The text evaluation entry point likewise requires exact authenticated evaluation inputs before inference.
4. Pilot artifacts require provenance fields and enforce parse rate in [0, 1], non-negative across-seed SD, and non-negative throughput; freeze payload readings enforce the same ranges.
5. Committed adversarial tests cover handwritten seeds, exact tag-object substitution, rows without archived raw evidence, tampered raw bytes, dynamic/one-way manifest bypasses, impossible pilot values, wrong train/eval inputs, strict row training/evaluation digests, and a small synthetic in-memory `analyze` smoke fixture. These are validation fixtures only, not measurements.

Explicit blockers remain unchanged and owner-controlled: the protocol-freeze decision entry, an actual P0 pilot on authorized AWS train-split data, the owner instance-hours cap, final external pin confirmation, committing the freeze payload, creating and pushing annotated tag `v07-freeze`, deriving production seeds, generating production data, AWS training/inference, copying raw-completion archives back, and only then report/status/figure work. No push, tag, upload, AWS action, training, inference, or measurement is authorized by this entry.

- Reversal or amendment: only a new dated decision entry before affected outcomes are inspected. A change after the eventual freeze is a deviation entry, never an edit to the freeze entry.

## R50. v0.6 frozen-code refactor, immutable evidence verification, and adapter pins (non-measurement)

- Date: 2026-12-11.
- Status: non-measurement engineering/refactoring only. No benchmark task, gold label, scoring rule, seed, predictor output, training run, inference run, model output, human label, external review, or measured result is created or changed. The stopped v0.6 scan-packet family is not rerun or revived; the only v0.6 executions were harness smoke/evidence verification paths that perform no model inference. Existing measurement artifacts are not regenerated to alter any number.
- Decision:

1. The public annotated tag `v06-frozen-code` was used, not created: it is an annotated tag peeling to `d1efee194de0905f3ec16c8186da355bec737ace`, exactly the `code_commit` in `artifacts/v06/freeze.json`, and tests pin its type, peeled commit, ancestry, and subcommand surface. The monolithic historical `forge/scripts/v06_pipeline.py` glue is split into `plumb_forge.v06_pipeline_core`, `v06_pipeline_generate`, `v06_pipeline_audit`, `v06_pipeline_comparator`, `v06_pipeline_model`, `v06_pipeline_frame`, `v06_pipeline_verdict`, and the installed CLI module `plumb_forge.v06_cli`; the script path is now a thin compatibility shim. Thirty-two of thirty-three migrated function source blocks are byte-identical to the pre-refactor base function source; the single intentional difference is that `freeze` refuses to overwrite an existing freeze file. The CLI remains argparse rather than Click because the frozen interface includes argparse's zero-or-more `--seeds` option form, which Click cannot represent as an option without an interface-visible change; this is a deliberate narrowing of the issue's implementation detail to preserve behavior.
2. Makefile v0.6 targets invoke `uv run python -m plumb_forge.v06_cli`; `v06-report` no longer bypasses uv through a hard-coded virtualenv interpreter. `forge/scripts/v06_evidence.py` materializes `git archive v06-frozen-code` before importing `plumb_forge`, so evidence verification uses immutable frozen source rather than mutable worktree v0.6 code. The verifier runs with `--no-log` inside reproduction because its default log contains timestamps and runtime fields and therefore is not a byte-freshness artifact. `v06-evidence-verify` is now part of `CHECKS`: the committed archive and model-frame metadata are fresh-clone inputs, while PNGs are deterministic outputs regenerated and hash-checked without inference or network.
3. Frozen v0.6 Holm/bootstrap compatibility names are bindings to `plumb_forge.stats` rather than duplicate algorithm bodies. The shared module preserves the historical RNG-consumption order. Tests pin exact Holm values, deterministic two-level/bootstrap draws, exact hierarchical-bootstrap output for a fixed fixture, the single-home AST rule, and the capped mypy override boundary. The new split-glue modules suppress only `var-annotated` in mypy rather than entering the capped ignore-errors list; all other error codes remain active there.
4. `docs/artifacts/adapters/MANIFEST.json` records only public immutable Hub metadata actually read through revision-addressed Hugging Face API responses for the three published Path A adapters. The Round 3 7B adapter has no public Hub repository named in the repository or visible in the public author/model metadata query, so the manifest records that exact blocker rather than inventing a repo, revision, or digest. `path-a-rescore` remains fail-closed because pin metadata is not owner-approved Apple-silicon MLX execution; no rescore outcome exists.
5. Reproduction and dependency hygiene already present at the base are retained: pinned ruff/mypy dev extras in all four packages, torch/llama extras, portable absolute `LM_DIR`, lint in validation, Ubuntu/macOS CI including the Darwin `UNHIDE` path, and `make reproduce` as the one-command path. Static tests now also pin the locked versions of ruff, mypy, torch, and llama-cpp-python. No lockfile dependency version was changed in this refactor.

Validation evidence at the time of this entry:

- Pre-refactor checkpoint: 175 pre-existing tracked files under `docs/`, `artifacts/`, and `README.md` were SHA-256 hashed; immediately before this explicit decision/documentation addition, zero were missing and zero differed. New or intentionally edited files are the engineering/config/test/documentation files named in the implementation report, not measurement outcomes.
- `make lint`: exit 0. Ruff reported all checks passed in forge, model, eval, and curriculum; mypy reported success for 32, 8, 24, and 13 source files respectively.
- `make validate`: exit 0. Test counts were forge 188 passed, model 99 passed, eval 242 passed with four expected harness warnings, and curriculum 114 passed plus one skip.
- Focused post-refactor tests after the final stats/tag test edits: `forge/tests/test_stats.py`, `test_single_home.py`, and `test_v06_cli.py` passed 18 tests; curriculum adapter-manifest/rescore fixture tests passed four tests; `eval/tests/test_reproduce.py` passed five tests.
- Exact artifact freshness checks each exited 0 for `docs/FLOORS.json`, `docs/PATH_A_PAIRED.json`, `docs/SHORTCUT_GAP.json`, `docs/TRAINED_BASELINE.json`, `docs/LM_ZERO_SHOT.json`, `docs/V04.json`, `docs/LM_CONTROLS.json`, `docs/LEAK_SEEDS.json`, `docs/PRICED.json`, `docs/DECISIONS_INDEX.md`, `docs/RED-TEAM.md`, and the README status block. These are byte-freshness results, not new measurements.
- `v06-evidence-verify --no-log` exited 0 against the immutable tag-materialized source: 20,000 archived tasks loaded, 2,000 deterministic PNGs checked, and zero exact-PNG, raw-pixel, or missing-task mismatches. This is evidence verification only and no benchmark model inference was performed.
- `python -m plumb_forge.v06_cli dry-run --outdir <temporary> --n 1` exited 0 after the split. `uv lock --check` exited 0 in all four packages.

Residual limits: macOS reproduction is wired in CI but was not executed on this Linux implementation host, so no independent macOS outcome is claimed here. Full `make reproduce` after the final commit is reported in the implementation report if feasible; per-command artifact evidence above is not represented as a substitute for green CI. `path-a-rescore` cannot honestly close until owner-approved Apple/MLX execution exists. Issue closure additionally depends on actual green CI, not merely local validation.

Reversal: revert the shim/module split and verifier tag-materialization change in a new commit; the annotated `v06-frozen-code` tag independently preserves the pre-refactor frozen tree. No reversal may rewrite this entry or the frozen evidence artifacts.

## R51. Correction of the rejected v0.6 engineering split, statistics home, and reproduction scope (non-measurement)

- Date: 2026-12-11.
- Status: non-measurement correction only. R50 and the independent rejection remain append-only history and are not concealed. No benchmark task, gold label, scoring rule, seed, predictor output, training run, inference run, model output, human label, external review, measured result, frozen artifact, or stored completion is created or changed. The stopped v0.6 scan-packet family is not rerun or revived; the only v0.6 executions are harness smoke/evidence verification paths that perform no model inference.
- Decision:

1. The split v0.6 module must work in the repository's actual `UV_NO_EDITABLE=1` non-editable installed-package mode. `v06_pipeline_core` no longer assumes that its own file lives in the source checkout: an explicit `PLUMB_REPO_ROOT` is honored, the source-checkout layout is used when present, and otherwise the repository root is found upward from the invoking working directory or the import fails closed with instructions. `UV_NO_EDITABLE` is not weakened. Regression tests execute the real `make v06-dry-run` module path and the historical `forge/scripts/v06_pipeline.py` shim under `UV_NO_EDITABLE=1`; the production dry-run default remains six tasks, with `V06_DRY_N` only binding that existing smoke count for tests.
2. The broad v0.6 ruff wildcards are removed. Exact frozen terminal-evidence modules keep exact-file exemptions; the new compatibility shim and CLI have no exemption. The split modules use explicit imports rather than star-import namespace construction. Because their copied function source blocks remain byte-pinned by test, only the exact style findings inside those immutable copied bodies (`E702`, `B007`, `B905`, and `UP017` where present) are narrowly exempted; imports, module structure, and all other rules are enforced.
3. Maintained bootstrap, permutation-null, percentile-interval, exact-binomial-interval, and multiplicity implementations have their home in `plumb_forge.stats`. The implementations remain deliberately distinct because the committed artifacts consumed distinct historical RNG streams: Python-random curriculum/Path A rows, numpy-vectorized LM rows, chunked paired shortcut gaps, trained-baseline seed/task loops, v0.7 two-level numpy resampling, priced mean/conditional-ratio resampling, answer-permutation nulls, shuffled-label threshold nulls, and frozen v0.6 hierarchical resampling. Wrapper names may bind protocol constants, but they do not reimplement the streams. The only exceptions are explicit frozen evidence compatibility surfaces: immutable or byte-pinned v0.6 legacy code retains `randomized_shuffle_p` and the copied `_permute_predictions_within_seed` form-dependence permutation bodies, which are not new duplicated engineering implementations and are not cosmetically rewritten. The shared percentile helpers use scalar quantile calls and exact 2.5/97.5 construction for a 95% interval because a mathematically equivalent vectorized or algebraically rearranged call can differ in the final floating-point bit and therefore in artifact bytes. Invalid empty/nonfinite/out-of-range p-values, degenerate resample counts, degenerate two-level arrays, and invalid interval inputs fail closed; valid registered inputs are unchanged.
4. Native macOS reproduction is explicitly out of scope rather than wired as if it were evidence. The immutable frozen-tag v0.6 renderer hard-codes Linux font paths (`/usr/share/fonts/truetype/dejavu/DejaVuSansMono*.ttf`) and has no fallback; editing those frozen bytes is forbidden, and no governed portable compatibility layer has been demonstrated on macOS. The CI artifact-freshness lane is therefore narrowed to Ubuntu, the README states that no macOS reproduction result is claimed, and wiring is not represented as a passing macOS lane. This is separate from the already narrower OCR support matrix.
5. The freeze-fingerprint caveat is repository governance, not only an out-of-tree report: `artifacts/v06/freeze.json` records `code_tree_sha256` `889c6d5b4e7e0e30bcdae5bce034322eaa3fe31a732889e1c05f4af8cad34bec`, while replaying the documented tracked-file working-tree hash over the `v06-frozen-code` commit produces `9aba14fb1e4d085d99bca5325c20402b1830325e2d68f2dc682a4f0194b7aa21`. The evidence verifier therefore proves use of the immutable annotated tag and commit, but the tag is not claimed to reconstruct every byte of the historical freeze-time working-tree fingerprint. No frozen artifact is edited to hide or repair that distinction.
6. The prior commit's rejection is not rewritten. This correction is additive on top of it. Issue #20 does not close from this entry alone: actual CI evidence, maintainer review, and the still-absent owner-approved Apple/MLX Path A rescore and public immutable 7B adapter pin remain outside the evidence created here.

- Validation required before reliance: lint/type checks, focused CLI/statistics/reproduction tests, artifact byte-freshness checks, immutable-tag v0.6 evidence verification, and the implementation report for correction1. A passing Linux local run is not macOS evidence and not issue closure.
- Reversal: revert the non-editable root resolution, lint narrowing, statistics centralization, and CI scope narrowing in a new commit. No reversal may rewrite this entry, R50, the rejection history, frozen artifacts, or evidence bytes.

## R52. Per-field extraction miss diagnostics in `field_accuracy` (machinery-only)

- Date: 2026-12-12.
- Status: instrumentation machinery only. No benchmark task, gold label, scoring rule, tolerance, line-matching rule, seed, predictor output, training run, inference run, OCR execution, adapter artifact, human label, external review, measured result, frozen artifact, or stored completion is created, rescored, or changed. The stopped v0.6 scan-packet family is not touched. No historical row is rewritten; the diagnostics keys exist only in rows written after this change. This entry implements the cheapest diagnostic step of issue #7 and does not close issue #7: the n=300/n=1000 extract re-evaluation that would use the instrumentation requires authorized inference and adapter evidence that do not exist in this lane.
- Decision:

1. `model/src/plumb_model/extract.py::field_accuracy` gains a `misses` key: a deterministically ordered list of machine-readable miss records identifying exactly which fields missed. Record keys are fixed (`category`, `scope`, `line_index`, `copy_index`, `description`, `field`, `fields`, `gold`, `observed`) with nulls for inapplicable keys. Categories are `value_mismatch`, `description_mismatch`, `missing_line`, `extra_line`, `summary_miss`, and the purely informational `line_count_mismatch` record. Line records carry the positional `line_index` plus the copy-stable identity used by `field_prf` (the k-th occurrence of the description on the gold side, or on the observed side for extra lines) so future rows can be linked across orderings. Whole-line records list the missed field names under `fields` instead of emitting one record per field; strings are truncated to a bounded cap and no raw model payload is stored.
2. Scoring semantics are unchanged exactly: the positional line matching, the 0.005 tolerance (inclusive boundary), the field iteration order, `n_fields`, `n_hit`, `accuracy`, and `line_count_match` are byte-identical computations, and the miss list is derived from the same comparisons rather than any new scoring rule. Oracle verdicts, `field_prf`, `summarize`, and `score_predictions` are untouched. The invariant `n_fields - n_hit` equals the per-field miss count implied by the records (whole-line records contribute their `fields` length; `line_count_mismatch` contributes nothing) is pinned by test.
3. `summarize_extract` gains aggregate diagnostic counters (`field_misses_total`, `field_misses_by_category`, `field_misses_by_field`, `line_count_mismatches`) over rows that carry misses. These are counts for localizing residual extraction failures in future rows, not performance claims, and rows without diagnostics (parse misses, historical rows) contribute nothing rather than being reinterpreted.
4. This is future-row instrumentation, not a precision improvement: no precision/recall/accuracy number anywhere in the repository changes, and none may be quoted from this machinery until an authorized re-evaluation produces committed rows. No re-score of missing off-box adapter artifacts is faked or implied.

- Reversal or amendment: only a new dated decision entry. No reversal may rewrite this entry, frozen evidence, or historical rows.

## R53. Correction of R52 diagnostic aggregate units and scope wording (machinery-only)

- Date: 2026-12-12.
- Status: instrumentation machinery correction only. No benchmark task, gold label, scoring rule, tolerance, line-matching rule, seed, predictor output, training run, inference run, OCR execution, adapter artifact, human label, external review, measured result, frozen artifact, or stored completion is created, rescored, or changed. The stopped v0.6 scan-packet family is not touched. R52 remains append-only history; this entry amends the future-row diagnostic schema before reliance and does not close issue #7.
- Decision:

1. R52's aggregate names `field_misses_total`, `field_misses_by_category`, and `field_misses_by_field` are superseded before reliance because they mixed event-count and scored-field-count units. `summarize_extract` must instead expose explicitly separated units: `field_miss_events_total` and `field_miss_events_by_category` count diagnostic miss events (one per non-informational record, so a whole-line miss is one event); `missed_scored_fields_total`, `missed_scored_fields_by_category`, and `missed_scored_fields_by_field` count scored fields (a whole-line miss contributes the six entries in its `fields` list); `line_count_mismatches` remains a separate count of informational form-scope records. The exact reconciliation invariants are: event total equals the sum of event category counts; scored-field total equals both the sum of scored-field category counts and the sum of scored-field field counts; informational line-count records contribute only to `line_count_mismatches`. Rows without diagnostics still contribute nothing.
2. The boundedness claim is narrowed exactly: individual diagnostic strings are clipped, but there is no global diagnostic record or byte cap. The number of records scales linearly with compared line count, preserving complete exact diagnostics in scoring order. Any future global cap or overflow policy requires its own dated decision before implementation.
3. `copy_index` is an occurrence-order tiebreak ordinal, not physically stable identity. It names the k-th occurrence of a repeated description within one side's printed order under the `field_prf` matching convention. Positional `field_accuracy` cascading means an inserted or missing line can shift later positional comparisons; diagnostics mirror that scoring cascade and must be read with `line_count_mismatch` and set-based `field_prf` rather than as root-cause proof.
4. Nonfinite extraction behavior is stated exactly and left consistent with existing parser/scoring governance: pydantic parsing may accept `NaN`/`Infinity`/`-Infinity` numeric values; `_close` treats them as misses; diagnostic records carry those nonfinite float values unchanged. Python's default non-strict JSON writer may emit `NaN`/`Infinity` tokens, while strict JSON serialization rejects them. No strict-JSON compatibility, rejection, normalization, or oracle-semantics change is claimed by this correction.
5. Scoring semantics remain unchanged exactly. This correction touches diagnostic schema/aggregation, wording, documentation, and regression tests only; it does not alter hit-rate scoring, oracle verdicts, extraction parsing, `field_prf`, historical artifacts, or any measured outcome.

- Validation required before reliance: focused extract and benchmark-eval regression tests covering whole-line/unit reconciliation, single-field events, informational line-count exclusion, occurrence-order wording, nonfinite behavior, and scoring-equivalence probes, followed by full `make validate`.
- Reversal or amendment: only a new dated decision entry. No reversal may rewrite this entry, R52, frozen evidence, or historical rows.

## R54. Novelty-saturation metric candidates and offline evaluation order (machinery-only)

- Date: 2026-12-12.
- Status: local computational measurement machinery only, preregistered before any candidate metric is evaluated on a buffer in this lane. No training, retraining, N=18 train/eval cell, model inference, OCR execution, AWS/GPU use, endpoint call, model outcome, human label, external review, benchmark outcome, frozen artifact, or stored completion is created, rescored, or changed. This entry does not close issue #1.
- Decision:

1. The novelty floor remains exactly 0.3 or stricter for every candidate. No candidate may drop the floor to 0.0 or 0.1, and no result may be represented as improved model quality or a successful powered training result.
2. The diagnostic reference is the historical metric `legacy_max_type_content`: exact signature implies novelty 0; otherwise novelty is `1 - max(type_sim, content_all_shingle_jaccard)`. The candidate family fixed in advance is exactly: `content_all` (exact/content shingles only), `type_weighted_content` (`type_sim * content_all` as similarity), `numeric_shingles` (exact/numeric-bearing content shingles only), and `numeric_money_guard` (`numeric_shingles` with a hard duplicate similarity of 1 when the committed tolerant money-multiset matcher identifies copied money content). Exact duplicates are novelty 0 in every candidate. Type identity, type-key equality, and lattice position are not independent duplicate evidence in the last two candidates; stochastic instantiated content must carry the duplicate evidence.
3. The evaluation order is fixed as: (a) construct or load the reproducible input buffers and decompose legacy rejections into exact/type/content/overlap counts by template and exception-type key; (b) run duplicate and near-duplicate positive controls (exact copy, one-cent copy, mutation/paraphrase/near-copy, renamed/reordered composite copy, zero-padded copy, noise-padded copy) and independent-stochastic-content negative controls; (c) test all candidates in the order listed above, including failures; (d) compare ordering determinism, floor preservation, nonfinite/type-confusion fail-closed behavior, legacy attribution, and pass/reject decomposition on the buffers; and only then (e) optionally perform a dry-run count validation of a regrow path with no training or evaluation cell. No candidate is tuned after inspecting buffer outcomes and silently kept; every candidate outcome is reported, including a negative result if none satisfy the controls.
4. The original live-proposer 184-task naive buffer is not committed in the canonical repository and is not present on this host. It must not be fabricated. The analysis may use committed published task objects with proposal parameters recovered by exact render match where unique, plus deterministic mock-proposer generated naive/clean reference buffers whose generation seeds and program digests are committed. Those reference objects are measurement fixtures only and are explicitly not the missing historical live-proposer buffer. If the exact historical buffer is later supplied, the same program can measure it without changing this entry.
5. `mix_feasible` attribution must be counted separately from novelty rejection in any reproducible grow trace. A claim that mix was or was not the cap must come from exact reject/accept counters, not from the prose in the blog.
6. Generated analysis artifacts must carry schema, input digests, program digests, candidate names, floor, controls, counts, and residual nonclaims. Documentation may say only that this is metric analysis machinery; it must not claim a successful powered curriculum, improved training quality, or issue closure.

- Validation required before reliance: focused curriculum metric/analysis tests, exact artifact regeneration check, and full `make validate`. Reversal or amendment: only a new dated decision entry before reliance; no reversal may rewrite this entry or any resulting measurement artifact.

## R55. Bounded novelty-saturation correction semantics (machinery-only)

- Date: 2026-12-12.
- Status: correction machinery only. No training, retraining, N=18 train/eval cell, model inference, OCR execution, AWS/GPU use, endpoint call, model outcome, human label, external review, benchmark outcome, frozen artifact, or stored completion is created, rescored, or changed. R54 remains append-only history; this entry registers narrow corrections before implementation bytes. It does not close issue #1.
- Decision:

1. CLI novelty-floor validation must reject every nonfinite float, including NaN and both infinities, before any comparison; finite values below 0.3 remain rejected and finite values at least 0.3 retain exactly their prior comparison semantics. The regression requirement is explicit: deterministic mock seed 18 against the deterministic mock seed-1 buffer has legacy novelty 0.1825, must reject at floor 0.3, and must never be accepted through a NaN floor.
2. The artifact program's execution order must implement R54 rather than relying on JSON serialization order: construct/load the input buffers and decompose/evaluate buffer candidate outcomes first; only then evaluate controls; only then perform optional dry-run count validation. Serialization order may differ where useful for readability, but execution order is the governed fact and must be reported exactly.
3. Malformed mutable task-payload numeric values fail closed as novelty 0. This is an explicit duplicate/rejection semantic, not silent task mutation and not a structured rejection side channel: public and internal novelty comparison boundaries return exactly 0 when any numeric field in the compared proposal or task payapp/context payload is NaN or infinite, when decimal operations would otherwise raise, or when similarity evidence is invalid. Legitimate finite values preserve exact behavior. Stored task objects and serialized rows are never mutated to implement this rule.
4. Novelty summary fields must distinguish all input rows from accepted rows. Existing `novelty_min`/`novelty_median`/`novelty_max` in the generated artifact are retained for historical interpretation as all-input-row summaries, alongside explicit `all_row_*` and `accepted_row_*` fields. `upper_median` means the upper middle element after sorting, index `len(values) // 2` in zero-based order; conventional median means the mean of the two middle values for an even count. Artifact/report prose must name which statistic is used and must not call an all-row statistic an accepted-row statistic.
5. This correction is limited to fail-closed validation, execution ordering, statistics terminology, regression tests, and legitimate artifact regeneration. It creates no powered regrowth, model-quality, upstream-network, or issue-closure evidence.

- Validation required before reliance: focused adversarial regression tests, `make novelty-saturation-check decisions-index-check`, and exact-final `make validate`. Reversal or amendment: only a new dated decision entry; no reversal may rewrite this entry, R54, prior entries, frozen evidence, or historical outcomes.

## R56. Documentation closeout corrections for claim scope and operational provenance (non-measurement)

- Date: 2026-12-12.
- Status: non-measurement documentation/test correction only. This entry is written before the implementation it governs. No benchmark task, gold label, scoring rule, seed, predictor output, training run, inference run, OCR execution, model output, human label, external review, measured result, frozen artifact, stored completion, dependency version, or cloud operation is created, rescored, or changed. The stopped v0.6 scan-packet family is not rerun or revived. This entry does not close issue #7, #20, #22, #23, or #24.
- Decision:

1. Path A is post hoc evidence and the generated README status block must say so at the row introduction, beside the existing one-training-seed and unequal-size caveats. This changes wording only; every Path A number and artifact byte remains unchanged.
2. Round 2's 1.000 field-accuracy rows in the historical handoff must be labelled as narrowed to the clean extract view rather than left as apparently general scan evidence. The handoff remains historical; no Round 2 outcome is altered.
3. The claim ledger must describe present verification surfaces exactly: v0.6 structured task/meta evidence is committed in the deterministic archive while model-frame PNGs are deterministic regenerated outputs byte/hash-checked by `v06-evidence-verify` inside `make reproduce`; the absent Round 3 check target is a future trigger, not an existing command. Generated red-team prose is regenerated from the ledger rather than hand-edited.
4. Front-door and operating documentation must match the landed repository: `llms.txt` links the related-work and stakes documents, `AGENTS.md` presents `make reproduce` as a current command, copied cloud placeholders are removed rather than retained as operational-looking text, and optional torch/llama-cpp dependency wording no longer says those pinned extras are absent from the repository.
5. Tests may pin these documentation requirements. No test may be weakened, no generated status block may be hand-edited, and no number may be invented or removed to hide a limitation.

- Validation required before reliance: focused documentation/status tests, regeneration checks for the README status block, red-team surface, and decisions index, followed by exact-final `make validate`; `make reproduce` is additionally required when locally feasible and remains a replay/static freshness gate rather than a measurement.
- Reversal or amendment: only a new dated decision entry. No reversal may rewrite this entry, prior entries, frozen evidence, or historical outcomes.

## R57. Claim-ledger and plan-status reconciliation for priced stakes and prefreeze harnesses (non-measurement)

- Date: 2026-12-12.
- Status: non-measurement documentation/test correction only. This entry is written before the implementation it governs and supplements R56 without rewriting it. No benchmark task, gold label, scoring rule, seed, predictor output, training run, inference run, OCR execution, model output, human label, external review, measured result, frozen artifact, stored completion, dependency version, or cloud operation is created, rescored, or changed. No v0.7 or H2H arm is run, frozen, registered, or claimed. This entry does not close issue #7, #20, #21, #22, #23, or #24.
- Decision:

1. Because the priced-stakes lane has landed in the generated README status block and issue #24 requires landed sub-issues to carry claim-ledger entries, `docs/CLAIMS.json` must carry a priced-stakes claim. Its status is NARROWED rather than a real-world savings or capability claim: dollar magnitudes are synthetic generator injection sizes, waiver dollars are lien exposure rather than paid loss, the false-exception clearance time is assumed, wage inputs carry their exact provenance/access limitation, and rows lacking exception identities remain not priceable rather than imputed. The red-team document is regenerated, never hand-edited.
2. `docs/PLAN-STATUS.md` must not call the H2H or v0.7 lanes registered evidence at this commit. R40/R48 record prefreeze harness machinery only: no `artifacts/h2h/freeze.json`, no `docs/H2H.json`, no H2H arm rows, no v0.7 freeze, and no `docs/V07_PAIRED.json` exist. Plan-status wording must call them future registered lanes or prefreeze machinery, never a substitute result or present registration.
3. Tests may pin these reconciliation requirements. No number is changed, no missing artifact is fabricated, no frozen evidence is rewritten, and no negative status is removed.

- Validation required before reliance: focused claims/plan/documentation tests, regeneration checks for the red-team surface and decisions index, followed by exact-final `make validate`; `make reproduce` is additionally required when locally feasible and remains a replay/static freshness gate rather than a measurement.
- Reversal or amendment: only a new dated decision entry. No reversal may rewrite this entry, R56, prior entries, frozen evidence, or historical outcomes.
