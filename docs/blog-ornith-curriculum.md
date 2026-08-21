---
Title: Ornith-1.5 Wrote Its Own Training Data. Distribution Match Won.
Description: A just-released self-improving model proposes its own training tasks. I built an oracle-gated, contamination-controlled audit of the curriculum it generates for a verifiable niche — AIA G702/G703 pay-app review. The answer complicates the self-improvement story: the harder tasks it proposes lose to distribution-matched data on their own, and win only as a supplement.
Draft: true
PublishDate:
  start: 2026-08-21
Slug: ornith-curriculum-audit-distribution-wins
Tags:
- ML
- Agent Systems
---

Ornith-1.5 is the current claim that models can teach themselves. Its release table shows the result of that claim on the models themselves: Terminal-Bench 2.1 at 86.1, DeepSWE at 56.0, a 9B that beats dense models four times its size. The models are strong. That was never the question I wanted answered. Ornith-1.5 also proposes the tasks it trains on — it generates its own curriculum, its own scaffolds, its own rollouts, and optimizes all three with GRPO. The interesting claim is not that a 9B can score well on a benchmark. It is that a self-improvement loop, left to generate its own training data, produces data that is worth training on. Nobody in the release measures that. The leaderboard scores the model; it never scores the curriculum. So I built the instrument that does, pointed it at a verifiable niche, and let a just-released self-improving model propose the training set. Then I measured whether the proposals beat the boring alternative.

## The instrument

The instrument is the one I've been building all year. A benchmark whose numbers can be trusted, because its ground truth is recomputed by a deterministic oracle that never reads the labels it is being scored against; a severity-weighted scoring function, because catching a $5 million misapplied payment must outweigh catching forty cents; a zero-contamination contract enforced by SHA-256 signatures, because a benchmark is only as good as the guarantee that the model never saw the answer; and full determinism, so the only variance in the results is the sampling marginal. That's the ReconForge methodology, and the LossBench thread underneath it: the objective is expected loss, not accuracy, and whenever all severities cost the same, expected-loss ranking collapses into accuracy ranking — the flat-cost special case that every leaderboard measures without saying so.

The niche is AIA G702/G703 construction pay applications: the monthly request for payment, with its schedule of values, retainage, prior payments, change orders, and waivers. It is a closed world of recomputable arithmetic. Every line must tie, and the oracle recomputes every tie. That makes the oracle a wall, not a judge — and it is the load-bearing rule of everything below: **no task enters training without passing the oracle gate.** A proposed task that the oracle rejects is discarded. Not edited, not finessed. Discarded.

## The loop

Two tiers. On top, the proposer: Ornith-1.5, asked to design training tasks for the niche. It emits a parameter vector — the exception set to hide, the difficulty, the schedule shape, the retainage state — and my seeded generator renders that vector into a concrete, always-valid pay application. Ornith's own reward for proposing is the product of three terms, and each maps one-to-one onto the instrument:

- **V, validity** — does the proposed task pass the oracle gate? Hard gate: V = 0 makes the whole reward zero.
- **D, frontier difficulty** — sample rollouts of the current policy on the proposed task; reward tasks whose success rate lands near a frontier target (p\*=0.2). Neither trivial nor impossible.
- **N, novelty** — how dissimilar is the proposed task from everything already in the buffer, measured at the parameter level and at the content level with MinHash.

Accepted proposals feed the task buffer, which becomes the training set for the second tier: the policy that actually reviews pay applications. For this study that policy is a text model small enough to fine-tune on a laptop; the production version is the multimodal 27B that reads the rendered scan. The study isolates one variable: the curriculum. Same policy, same oracle, same held-out benchmark. Only the training distribution varies.

```mermaid
flowchart LR
  P[Ornith-1.5 proposer] -->|propose: injections, difficulty, shape, state| R[render + oracle gate]
  R -->|V=0| X[discard]
  R -->|V=1| S[score D: rollouts, N: novelty]
  S -->|R_task = V x D x N| B[(task buffer)]
  B -->|accepted tasks| T[train policy]
  T -->|rollouts| S
  T -->|score on held-out benchmark| E[severity-weighted result]
```

## What the proposer actually proposed

I ran the real model. Ornith-1.5-9B in bf16 on a cloud GPU, and the same model as a Q4_K_M GGUF on a 16GB laptop — the bf16 MLX variant needs ~18GB and doesn't fit, the GGUF does. The proposer was given the oracle, a specification of the domain, and the reward above, and asked to fill a curriculum.

It produced valid, verifiable tasks. Every proposal parsed and passed the oracle gate — not a single malformed or unverifiable task in the runs. It proposed tasks that were harder than anything a uniform baseline or a stand-in proposer produced: two-injection combinations that no baseline attempted — an overpayment layered on a change-order overrun, a double-counted line combined with a missing waiver — with scaffolds whose checks matched the injected types and rationales that read like a grader explaining the trap. On difficulty it converged on the middle of the range, 0.55–0.68, exactly the band where a policy is learning, not guessing.

One nuance matters before we take this as a win for the proposer. The reward's D term measures difficulty against the *current policy's* rollouts — and the current policy was a placeholder. Under that placeholder, the "frontier" happened to sit at difficulty 0.8, which a generic stand-in proposer happened to hit; Ornith's genuinely harder combinatorial tasks landed just short of it. So "harder than the baseline" and "on its own target frontier" are different claims, and the second one depends on who is estimating the frontier. It is the single fact that keeps P0 from being a fake Ornith win.

## The head-to-head

The accepted curriculum was exported into a contamination-clean training set: 58 Ornith-proposed tasks — 48 grown locally through the Q4 model, 10 from the bf16 run — with zero exact signature leaks and zero MinHash near-duplicates against the held-out seed-777 benchmark. Alongside it, the two control curricula: the hand-seeded set (223 tasks) and the blend (281).

The composition of the two curricula is where the story starts. The Ornith set is distribution-shifted against the benchmark it will be measured on:

- difficulty 0.66 on average vs 0.49 for the benchmark
- no easy tasks at all; 35 of 58 are two-injection combinations (60%), vs 24% in the benchmark
- no PASS tasks — the proposer never asked the model to say "this is fine"
- heavily concentrated in two retainage states

The hand-seeded set matches the benchmark distribution by construction. So the head-to-head is a genuine tension, not a foregone conclusion: the more informative, harder, self-proposed curriculum, versus the boring, distribution-matched one, versus the blend.

The training: a Qwen3-1.7B-4bit policy, LoRA on 8 epochs for each curriculum, ~3.3GB peak on the M5. The eval: the same 1000-task held-out benchmark, same oracle, same severity-weighted scoring.

| curriculum | parse | sw-recall | HIGH-recall | precision | exact |
|---|---|---|---|---|---|
| base (untrained) | 0.127 | 0.020 | 0.034 | 0.118 | 0.000 |
| handseeded | 1.000 | 0.318 | 0.336 | 0.308 | 0.178 |
| ornith | 0.997 | 0.241 | 0.287 | 0.111 | 0.084 |
| **blended** | **1.000** | **0.334** | **0.365** | **0.374** | **0.228** |

Read it as-is, and then I ran the confound check before trusting it. The obvious objection is that the rows are not at equal N: 58 Ornith tasks against 223 hand-seeded and 281 blended, so "blended wins" might be "blended has more data." I ran the equal-N comparison — all three curricula cut to 58 tasks, identical 49/9 split, identical 8-epoch budget — and then a stratified variant, because a random 58-task draw is a noisy thing.

| equal-N (58 tasks, 49 train) | parse | sw-recall | HIGH-recall | precision | exact |
|---|---|---|---|---|---|
| hand-seeded (random 58) | 0.998 | 0.106 | 0.036 | 0.126 | 0.023 |
| ornith (58) | 0.999 | 0.124 | 0.083 | 0.111 | 0.038 |
| blended (random 58) | 0.997 | 0.062 | 0.013 | 0.100 | 0.020 |
| hand-seeded (stratified 58) | 0.999 | 0.053 | 0.081 | 0.132 | 0.011 |
| **blended (stratified 58)** | 0.968 | **0.169** | 0.094 | 0.142 | 0.095 |

The honest reading of the small-N run is that 58 tasks cannot train this task well. Every row collapses to 0.05–0.17 severity-weighted recall against 0.24–0.33 at full size, and within that band the ordering is noise: a random 58-task blend scores below a random 58-task hand-seeded set, and a stratified hand-seeded set — forced to keep 20 PASS tasks and all nine exception types, so it sees fewer of each — scores below a random one. That is what an underpowered sample looks like. The one result that is not noise is the stratified blend: a coverage-preserving mix of matched tasks and Ornith's combinatorial ones is the best small-N curriculum (0.169 severity-weighted recall, 0.095 exact-match), which points the same direction as the full-size table. The confound check does not overturn the full-size result; the powered equal-N — an Ornith curriculum grown to match the hand-seeded size — is the definitive run that still needs doing.

## Three findings I'm keeping

**Ornith-only underperforms.** The self-proposed, harder, distribution-shifted curriculum generalizes worse on the held-out benchmark than the distribution-matched hand-seeded set — worse severity-weighted recall, worse precision, worse exact-match. The equal-N check does not rescue it: at 58 tasks every curriculum is underpowered, and the best small-N row is the stratified blend, not Ornith alone. This is the second domain where I've watched this happen. ReconForge's B2 was the first: rebalance the training mix toward the classes you care about, and recall on the classes you cut collapses for almost nothing on the class you boosted. The training distribution has to match the deployment distribution. Ornith's loop, optimizing for frontier difficulty, manufactures a shifted distribution by design — 0% easy, 60% two-injection, no PASS tasks — and the shift is exactly what costs it on the benchmark it never saw.

**Blended wins every metric — but the interesting number is precision.** The blend — the distribution-matched base plus the Ornith frontier tasks as a supplement — beats both parents on every row. And the biggest swing is precision: 0.308 for hand-seeded, 0.111 for Ornith-only, 0.374 for the blend. The small-N run agrees: a stratified 58-task blend is the best small-N curriculum too. The swing has a mechanism. Ornith-only never saw a PASS task, so it learned to flag everything, and its two-injection combinations taught it a style of over-flagging; its precision collapsed. The hand-seeded base taught the model when to say "this is fine." Adding the Ornith tasks on top of that restored the discrimination the harder tasks were supposed to teach — without destroying the restraint the matched base had already installed. The self-generated tasks are a supplement, not a replacement. That is the constructive half of the result.

**The D term is distribution-blind.** Ornith's reward for proposing is a product of validity, frontier difficulty, and novelty. There is no term for the deployment distribution. "Harder" is not the same as "worth training on" — it is not even the same as "on the frontier the deployment actually occupies." The loop pushed difficulty up and pushed the composition away from the benchmark, and both moves cost it. The fix is not to abandon self-improvement; it is to give the loop a deployment anchor — blend the proposed tasks with matched data, or retarget D at the deployment distribution so "frontier" means "where the production errors actually live," not "hard." That is the mechanism payoff, and it is the part I would want any self-improvement reward to steal.

## What broke when I tried to improve the proposer

The natural next move is to train the proposer itself — run the same GRPO loop the Ornith blog describes, on the proposer, so it learns to propose even better tasks. I built that machinery: the reward wrapper, group-relative advantages with the DAPO decoupled clip, a per-completion LoRA trainer, unit-tested end to end. Then the architecture got in the way.

The qwen3_5 family — Ornith-1.5-9B and the whole current Qwen line, which share the hybrid linear-attention architecture — crashes in the with-grad training forward. Inference is clean. Generation, parsing, reward, everything works. The moment you ask for gradients, `Qwen3_5GatedDeltaNet` reshapes a zero-element tensor and dies. I checked the usual suspects so the claim stays honest: not a quantization problem (bf16 crashes too), not a cache problem (on and off), not a masking problem (explicit position ids and attention masks), and a real small qwen3_5 model trains fine — so the batch-0 I hit on the 9B was a harness- or scale-level artifact, not a clean architecture bug, and I am not going to claim it is. The related bugs that are real — the stale rope-deltas batch mismatch, the flash-attention-with-3D-position-ids crash, the packing leak, the bf16 A_log edge — are already filed and fixed upstream. The surviving sentence is the one that matters for this post: a just-released model family can be a strong proposer and still not be a trainable loop in today's harness. "Just released" cuts both ways. You get the capability; you don't get the training stack yet.

## Honest limits

The object-level policy is a 1.7B text model, not the 27B multimodal production model — the text model reads the pay application as structured text, not as a rendered scan, so the OCR dimension is out of scope for this run. The curriculum is 58 tasks, a small sample, and the percentages that describe it (60% two-injection) carry that smallness; the raw counts are in the post. The full-size comparison is not at equal N; the equal-N run is completed but underpowered — 58 tasks cannot train this task, so the small-N rows are noisy and I treat them as such. The powered equal-N, an Ornith curriculum grown to match the hand-seeded size, is the open follow-up. All data is synthetic. The numbers are self-measured on a self-built benchmark — which is the point: the measurement is the product, and the instrument is published with the numbers. And the 100% oracle pass rate deserves a skeptical reading: in a closed-world arithmetic domain, validity is a low bar that may say more about the task than about the proposer.

## What this is for

The point is not that Ornith-1.5 proposed tasks. It is that self-improvement is now measurable. A leaderboard tells you how strong a model is; it does not tell you whether the data a model proposes for itself is worth training on, and until this instrument, nothing separated those two questions. The first honest answer is not the one the self-improvement framing advertises. Harder self-proposed tasks lose on their own; they win only as a supplement to a distribution-matched base; and the reward that drives the loop has no term for the distribution it will be deployed on. The flat-cost theorem has a curriculum analogue: a curriculum that ignores where the deployment errors actually live is worse than the boring, matched data it was trying to improve on. The D term is the thing to fix. That is the contribution — an axis of evaluation that did not exist for this class of claim, and a mechanism it immediately exposed.
