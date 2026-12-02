---
Title: Ornith-1.5 Wrote Its Own Training Data. Distribution Match Won
Description: A just-released self-improving model proposes its own training tasks. I built an oracle-gated, contamination-controlled audit of the curriculum it generates for a verifiable niche — AIA G702/G703 pay-app review. The answer complicates the self-improvement story: the harder tasks it proposes lose to distribution-matched data on their own; added as a supplement they raise precision and lower PASS/FLAG verdict accuracy.
Draft: false
PublishDate:
  start: 2026-08-21
Slug: ornith-curriculum-audit-distribution-wins
Tags:
- ML
- Agent Systems
---

> **Correction, 2026-12-01.** The first version of this post read the full-size table as the blend coming out ahead of the hand-seeded and Ornith-only arms on every metric. That reading does not hold and is corrected in place below. Paired over the same 1,000 tasks (`docs/PATH_A_PAIRED.json`, `make path-a`), blend minus hand-seeded is +0.016 [-0.015, 0.047] on severity-weighted recall (not separated), +0.066 [0.035, 0.097] on precision, and -0.051 [-0.072, -0.029] on PASS/FLAG verdict accuracy. Verdict accuracy is 0.771 / 0.768 / 0.720 (hand-seeded / Ornith-only / blend) against 0.770 for answering FLAG on every task: no arm separates above that floor and the blend is below it. What does separate in the blend's favour over hand-seeded is precision. The `exact` columns were scored against benchmark v0.1 gold strings, which printed money with six significant digits and rejected the true cent-exact value for 650 of 780 monetary gold figures (`docs/artifacts/FLOORS.v0.1.json`); prediction text was not kept, so they cannot be re-scored under v0.2 and are not comparable with it. Each arm is one training run, and the arms differ in training-set size (223 / 58 / 281). The decision record is `docs/DECISIONS.md`, entries R3, R4 and R7.

[Ornith-1.5](https://ornith.ai/ornith_1_5.html) is the current claim that models can teach themselves. Its release table shows what that claim does to the models: [Terminal-Bench 2.1](https://www.tbench.ai/benchmarks/terminal-bench-2-1) at 86.1, [DeepSWE](https://arxiv.org/abs/2607.07946) at 56.0, a 9B that beats dense models four times its size. The models are strong. That was never the question I wanted answered. Ornith-1.5 also proposes the tasks it trains on. It generates its own curriculum, its own scaffolds, its own rollouts, and optimizes all three with [GRPO](https://arxiv.org/abs/2402.03300). The claim I care about is that a self-improvement loop, left to generate its own training data, produces data worth training on. Nobody in the release measures that. The leaderboard scores the model; it never scores the curriculum. So I built the instrument that does, pointed it at a verifiable niche, and let a just-released self-improving model propose the training set. Then I measured whether the proposals beat the boring alternative.

## The instrument

The instrument is the one I've been [building all year](/blog/building-benchmarks-like-arc-measuring-whether-it-works). A benchmark whose numbers can be trusted, because its ground truth is recomputed by a deterministic oracle that never reads the labels it is being scored against; a severity-weighted scoring function, because catching a $5 million misapplied payment must outweigh catching forty cents; a zero-contamination contract enforced by SHA-256 signatures, because a benchmark is only as good as the guarantee that the model never saw the answer; and full determinism, so the only variance in the results is the sampling marginal. That's the [ReconForge methodology](/blog/reconforge-1-7b-beats-deepseek-on-the-money-metric), and the [LossBench thread](/blog/why-lossbench-significant) underneath it: the objective is expected loss, not accuracy, and whenever all severities cost the same, expected-loss ranking collapses into accuracy ranking, the flat-cost special case that every leaderboard measures without saying so.

The niche is [AIA G702/G703](https://aiacontracts.com/documents/g702-1992) construction pay applications: the monthly request for payment, with its schedule of values, retainage, prior payments, change orders, and waivers. It is a closed world of recomputable arithmetic. Every line must tie, and the oracle recomputes every tie. The oracle is a wall rather than a judge, and that is the load-bearing rule of everything below. No task enters training without passing the oracle gate. A proposed task the oracle rejects is discarded rather than repaired.

## The loop

The loop has two tiers. On top sits the proposer: Ornith-1.5, asked to design training tasks for the niche. It emits a parameter vector (the exception set to hide, the difficulty, the schedule shape, the retainage state) and my seeded generator renders that vector into a concrete, always-valid pay application. Ornith's own reward for proposing is the product of three terms, and each maps one-to-one onto the instrument:

- **V, validity**: does the proposed task pass the oracle gate? Hard gate: V = 0 makes the whole reward zero.
- **D, frontier difficulty**: sample rollouts of the current policy on the proposed task; reward tasks whose success rate lands near a frontier target (p\*=0.2). Neither trivial nor impossible.
- **N, novelty**: how dissimilar is the proposed task from everything already in the buffer, measured at the parameter level and at the content level with [MinHash](https://en.wikipedia.org/wiki/MinHash).

Accepted proposals feed the task buffer, which becomes the training set for the second tier: the policy that reviews pay applications. For this study that policy is a text model small enough to fine-tune on a laptop; the production version is the multimodal 27B that reads the rendered scan. The study isolates one variable: the curriculum. Same policy, same oracle, same held-out benchmark. Only the training distribution varies.

```mermaid
flowchart TD
  P["Ornith-1.5 proposer<br/>emits a parameter vector"]
  R["Seeded generator<br/>renders it, oracle checks it"]
  X["Discard"]
  S["Score the proposal<br/>D = frontier difficulty<br/>N = novelty"]
  B[("Task buffer")]
  T["Train the policy<br/>Qwen3-1.7B LoRA"]
  E["Held-out benchmark<br/>severity-weighted score"]
  P --> R
  R -->|"V = 0"| X
  R -->|"V = 1"| S
  S -->|"V x D x N"| B
  B --> T
  T -->|"rollouts"| S
  T --> E
```

## What the proposer proposed

I ran the real model: [Ornith-1.5-9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B) in bf16 on a cloud GPU, and the same model as a [Q4_K_M GGUF](https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF) on a 16GB laptop. The bf16 MLX variant needs ~18GB and doesn't fit; the GGUF does. The proposer was given the oracle, a specification of the domain, and the reward above, and asked to fill a curriculum.

It produced valid, verifiable tasks. In these two P0 runs every proposal parsed and passed the oracle gate, with no malformed or unverifiable task in either. That result belongs to the bf16 and MLX-Q4 stacks; the Ollama-served grows later in this post broke the parser, and the serving stack is what changed, not the model. Ornith proposed tasks harder than anything a uniform baseline or a stand-in proposer produced: two-injection combinations no baseline attempted, an overpayment layered on a change-order overrun, a double-counted line combined with a missing waiver, with scaffolds whose checks matched the injected types and rationales that read like a grader explaining the trap. On difficulty it converged on the middle of the range, 0.55–0.68, the band where a policy is learning rather than guessing.

The reward's D term measures difficulty against the *current policy's* rollouts, and the current policy was a placeholder. Under that placeholder the frontier sat at difficulty 0.8, which a generic stand-in proposer happened to hit; Ornith's harder combinatorial tasks landed just short of it. "Harder than the baseline" and "on its own target frontier" are different claims, and the second one depends on who is estimating the frontier. Without that caveat, P0 reads as an Ornith win it hasn't earned.

## The head-to-head

The accepted curriculum was exported into a contamination-clean training set: [58 Ornith-proposed tasks](https://huggingface.co/datasets/caiotheodoro/plumb/viewer/train_ornith) (48 grown locally through the Q4 model, 10 from the bf16 run), with zero exact signature leaks and zero MinHash near-duplicates against the held-out seed-777 benchmark. Alongside it, the two control curricula: the [hand-seeded set](https://huggingface.co/datasets/caiotheodoro/plumb/viewer/train_handseeded) (223 tasks) and the [blend](https://huggingface.co/datasets/caiotheodoro/plumb/viewer/train_blended) (281).

The Ornith set is distribution-shifted against the benchmark it will be measured on:

- difficulty 0.66 on average vs 0.49 for the benchmark
- no easy tasks at all; 35 of 58 are two-injection combinations (60%), vs 24% in the benchmark
- no PASS tasks; the proposer never asked the model to say "this is fine"
- heavily concentrated in two retainage states

The hand-seeded set matches the benchmark distribution by construction. So the head-to-head has real tension in it: the harder, more informative self-proposed curriculum against the boring matched one, and the blend of both.

The training: a [Qwen3-1.7B-4bit](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit) policy, [LoRA](https://github.com/ml-explore/mlx-lm) on 8 epochs for each curriculum, ~3.3GB peak on the M5. The eval: the same [1000-task held-out benchmark](https://huggingface.co/datasets/caiotheodoro/plumb/viewer/benchmark), same oracle, same severity-weighted scoring.

| curriculum | parse | sw-recall | HIGH-recall | precision | exact |
|---|---|---|---|---|---|
| base (untrained) | 0.127 | 0.020 | 0.034 | 0.118 | 0.000 |
| handseeded | 1.000 | 0.318 | 0.336 | 0.308 | 0.178 |
| ornith | 0.997 | 0.241 | 0.287 | 0.111 | 0.084 |
| **blended** | **1.000** | **0.334** | **0.365** | **0.374** | **0.228** |

95% bootstrap CIs (10,000 resamples, seed 11, over the same 1000 tasks): Ornith sw-recall 0.241 [0.214, 0.268] sits below hand-seeded 0.318 [0.290, 0.347] with no overlap. Blend 0.334 [0.306, 0.363] *overlaps* hand-seeded on recall. Precision is the metric that separates the blend from the matched base: 0.374 [0.342, 0.406] vs 0.308 [0.279, 0.337]. The blend has the highest point estimate in every column of this table, but the table has no verdict-accuracy column, and there the blend is last: 0.771 / 0.768 / 0.720 for hand-seeded / Ornith-only / blend, against 0.770 for answering FLAG on every task. The differences that survive are precision in the blend's favour, verdict accuracy against it, and Ornith-only losing. The `exact` column is a benchmark v0.1 quantity (see the correction at the top).

Before trusting that table I ran the confound check. The obvious objection is that the rows are not at equal N: 58 Ornith tasks against 223 hand-seeded and 281 blended, so "blended wins" might be "blended has more data." I ran the equal-N comparison, all three curricula cut to 58 tasks with an identical 49/9 split and an identical 8-epoch budget, and then a stratified variant, because a random 58-task draw is a noisy thing.

| equal-N (58 tasks, 49 train) | parse | sw-recall | HIGH-recall | precision | exact |
|---|---|---|---|---|---|
| hand-seeded (random 58) | 0.998 | 0.106 | 0.036 | 0.126 | 0.023 |
| ornith (58) | 0.999 | 0.124 | 0.083 | 0.111 | 0.038 |
| blended (random 58) | 0.997 | 0.062 | 0.013 | 0.100 | 0.020 |
| hand-seeded (stratified 58) | 0.999 | 0.053 | 0.081 | 0.132 | 0.011 |
| **blended (stratified 58)** | 0.968 | **0.169** | 0.094 | 0.142 | 0.095 |

The honest reading of the small-N run is that 58 tasks cannot train this task well. Every row collapses to 0.05–0.17 severity-weighted recall against 0.24–0.33 at full size, and within that band the ordering is noise: a random 58-task blend scores below a random 58-task hand-seeded set, and a stratified hand-seeded set, forced to keep 20 PASS tasks and all nine exception types so it sees fewer of each, scores below a random one. That is what an underpowered sample looks like. The one result that is not noise is the stratified blend: a coverage-preserving mix of matched tasks and Ornith's combinatorial ones is the best small-N curriculum (0.169 severity-weighted recall, 0.095 exact-match), which points the same direction as the full-size table. The confound check does not overturn the full-size result.

## What I tried next

The full-size table left an obvious next question: can the loop be steered so the self-proposed set matches the train prior, and still beat naive Ornith at equal N? I ran that as a sequence of grows. Three of those runs are not the method. The one that is a method, the clean protocol, lost.

**More naive Ornith, no novelty floor.** I grew the accepted buffer from 58 to 184. Severity-weighted recall went 0.241 → 0.163 [0.139, 0.186]. Late accepts had novelty 0.01–0.07. The extra rows were near-duplicates. Of those 184, only 24 still clear a novelty floor of 0.3. Growing a self-proposed buffer without a floor added copies, not information.

**A multiplicative match term on an accept-any-positive product.** I fitted a fourth term M against the held-out seed-777 mix and told the proposer to match it. That is eval leakage; those rows stay exploratory. Even on its own terms M did not steer: accept was `r > 0`, so a positive D×N let any mix through, and `count_match` scored the common class (single-injection) *lower* for being far from uniform. Composition stayed 0% PASS / 66% two-injection, identical to naive. The leak is enough to discard the run. The control that filters is a hard mix constraint against the *train* prior, not a fourth multiply.

**The proposer would not emit parseable JSON.** [Ollama](https://ollama.com)'s 9B-q4 wrote `"seed": 84402e075f20` (unquoted hex) and oversized ints. `json.loads` failed, `parse_proposal` returned None, and a 180-try mix grow accepted one task. I repaired unquoted and coerced seeds in the parser. The grow that started before the repair is not a result.

**Mix deadlocked after one single.** Train prior is 32% PASS / 64% single / 4% double. After one accepted single, running mix is 100% single, so every further single was over-quota. The 9B kept proposing mid-difficulty singles. I stopped enforcing quotas until the buffer had six tasks (you cannot estimate a 3-class mix from n=1), and on a mix reject I sampled a proposal from an under-represented cell (deficit-fill). Feedback in the prompt was not enough; the controller had to emit PASS itself. Of 22 mix accepts, 16 were fills, not LLM proposals.

**The clean protocol, equal N=18.** Train prior (never seed-777), mix constraint, novelty floor 0.3, D from a 1.7B residual-error profile on a train sample of 80. Novelty floor 0.3 capped grow at 18–24 diverse tasks. Equal N locked to 18 (15 train / 3 valid). Contamination audit vs seed-777: exact 0, near 0. 95% bootstrap CIs, 10k, seed 11:

| equal-N clean (18 tasks, 15 train) | parse | sw-recall | precision | exact |
|---|---|---|---|---|
| hand-seeded | 0.880 | 0.060 [0.044, 0.076] | 0.110 [0.082, 0.139] | 0.000 |
| naive Ornith | 0.980 | **0.135 [0.114, 0.156]** | 0.079 [0.067, 0.091] | 0.025 |
| mix-constrained | 0.843 | 0.075 [0.059, 0.093] | 0.082 [0.065, 0.100] | 0.011 |
| error-targeted | 0.990 | 0.031 [0.022, 0.042] | 0.116 [0.083, 0.152] | 0.002 |
| mock-anchored | 0.987 | 0.125 [0.104, 0.147] | 0.108 [0.089, 0.128] | 0.033 |
| blend | 0.980 | 0.055 [0.040, 0.071] | 0.101 [0.074, 0.129] | 0.001 |

Mix 0.075 [0.059, 0.093] sits below naive 0.135 [0.114, 0.156] with no overlap. Mock-anchored 0.125 [0.104, 0.147] overlaps naive. Error-targeted 0.031 [0.022, 0.042] sits below hand-seeded 0.060 [0.044, 0.076]. Error is below blend. Every arm here lands in the 0.03–0.14 band, and none of them touch the full-size bars (hand-seeded 0.318, blend 0.334). N=18 is what a 0.3 novelty floor yields on this generator. It is not a pause before 58.

The leaked M-term grows, the 184-without-floor run, and the N=18 adapters are not weights I am releasing. Of the methods tried, the full-size blend is the only one with a separated gain over the matched base, and that gain is precision alone.

## Three findings I'm keeping

**Ornith-only underperforms.** The self-proposed, harder, distribution-shifted curriculum generalizes worse on the held-out benchmark than the distribution-matched hand-seeded set: worse severity-weighted recall, worse precision, worse exact-match. The equal-N check does not rescue it. At 58 tasks every curriculum is underpowered, and the best small-N row is the stratified blend, not Ornith alone. This is the second domain where I've watched this happen. ReconForge's B2 was the first: rebalance the training mix toward the classes you care about, and recall on the classes you cut collapses for almost nothing on the class you boosted. The training distribution has to match the deployment distribution. Ornith's loop, optimizing for frontier difficulty, manufactures a shifted distribution by design (0% easy, 60% two-injection, no PASS tasks), and that shift is what costs it on the benchmark it never saw.

**The blend gains precision and loses verdict accuracy; recall does not separate.** The blend, the distribution-matched base plus the Ornith frontier tasks as a supplement, has the highest point estimate on recall, precision and exact match, and the lowest on PASS/FLAG verdict accuracy (0.720, against 0.771 for hand-seeded and 0.770 for always answering FLAG). Per-arm intervals: blend vs hand-seeded overlaps on severity-weighted recall (0.334 [0.306, 0.363] vs 0.318 [0.290, 0.347]) and clears on precision (0.374 [0.342, 0.406] vs 0.308 [0.279, 0.337]). Paired over the same tasks, blend minus hand-seeded is +0.016 [-0.015, 0.047] on severity-weighted recall, +0.066 [0.035, 0.097] on precision and -0.051 [-0.072, -0.029] on verdict accuracy. The blend flags fewer of the 230 PASS tasks than hand-seeded (180 against 213) but emits nothing on more of the 770 tasks that carry an exception (100 against 16), and the second effect is larger. With one training run per arm and 58 more training tasks in the blend, even the precision gain is one draw of a size-confounded comparison. The precision swing has a candidate mechanism, which this study does not test. Ornith-only never saw a PASS task, so it learned to flag everything, and its two-injection combinations taught it a style of over-flagging; its precision collapsed (0.111 [0.098, 0.124], no overlap with either parent). The hand-seeded base taught the model when to say "this is fine." Adding the Ornith tasks on top of that is where the precision gain appears. The self-generated tasks do not work as a replacement; as a supplement they buy precision at a cost in verdict accuracy.

**The D term is distribution-blind.** Ornith's reward for proposing is a product of validity, frontier difficulty, and novelty. There is no term for the deployment distribution. "Harder" is not the same as "worth training on," and not even the same as "on the frontier the deployment occupies." The loop pushed difficulty up and pushed the composition away from the benchmark, and both moves cost it. The fix is to give the loop a deployment anchor rather than abandon self-improvement: blend the proposed tasks with matched data, or retarget D at the deployment distribution so "frontier" means where the production errors live. That is the part I would want any self-improvement reward to steal.

## What broke when I tried to improve the proposer

The natural next move is to train the proposer itself, running the same GRPO loop the [Ornith blog](https://ornith.ai/ornith_1_5.html) describes on the proposer so it learns to propose better tasks. I built that machinery: the reward wrapper, group-relative advantages with the [DAPO](https://arxiv.org/abs/2503.14476) decoupled clip, a per-completion LoRA trainer, unit-tested end to end. Then the architecture got in the way.

The qwen3_5 family (Ornith-1.5-9B and the whole current Qwen line, which share the hybrid linear-attention architecture) crashes in the with-grad training forward. Inference is clean. Generation, parsing, reward, everything works. The moment you ask for gradients, [`Qwen3_5GatedDeltaNet`](https://huggingface.co/docs/transformers/model_doc/qwen3_5) reshapes a zero-element tensor and dies. I checked the usual suspects so the claim stays honest: not a quantization problem (bf16 crashes too), not a cache problem (on and off), not a masking problem (explicit position ids and attention masks), and a real small qwen3_5 model trains fine, so the batch-0 crash I hit on the 9B was a harness- or scale-level artifact rather than a clean architecture bug, and I am not going to claim otherwise. The related bugs that are real (the [stale rope-deltas batch mismatch](https://github.com/unslothai/unsloth/issues/5678), the flash-attention-with-3D-position-ids crash, the packing leak, the bf16 A_log edge) are already filed and fixed upstream. A just-released model family can be a strong proposer and still not be a trainable loop in today's harness. You get the capability before you get the training stack.

## Honest limits

The object-level policy is a 1.7B text model, not the 27B multimodal production model. It reads the pay application as structured text, not as a rendered scan, so OCR is out of scope. The Ornith curriculum is 58 tasks; 60% two-injection is 35 tasks. The full-size comparison is not at equal N. Equal-N at 58 is underpowered. Growing naive Ornith to 184 without a novelty floor hurt (0.241 → 0.163). The clean protocol at N=18 did not beat naive Ornith. pow-* and the leaked-anchor grows fitted the prior on seed-777; they are not a methods result, and those adapters are not on the Hub. [All data is synthetic](/blog/on-synthetic-data). Reported metrics carry 95% bootstrap CIs (10,000 resamples, seed 11). The 100% oracle pass rate is a low bar in a closed-world arithmetic domain; it may say more about the task than about the proposer.

## What this is for

A leaderboard tells you how strong a model is. It does not tell you whether the data a model proposes for itself is worth training on. This instrument separates those two questions, and on this niche the answer was that harder self-proposed tasks lose on their own, and as a supplement to a distribution-matched base they raise precision, leave recall unseparated and lower verdict accuracy below the always-FLAG floor. The reward driving the loop has no term for the distribution it will be deployed on. The D term is the thing to fix.

Code is at [github.com/caiotheodoro/plumb](https://github.com/caiotheodoro/plumb). The instrument and the three full-size adapters are on the Hub: [`caiotheodoro/plumb`](https://huggingface.co/datasets/caiotheodoro/plumb), [`plumb-handseeded`](https://huggingface.co/caiotheodoro/plumb-handseeded), [`plumb-ornith`](https://huggingface.co/caiotheodoro/plumb-ornith), [`plumb-blended`](https://huggingface.co/caiotheodoro/plumb-blended). Collection: [`caiotheodoro/plumb`](https://huggingface.co/collections/caiotheodoro/plumb-6a89f2ea18c97d11b0238529). The dataset's [`evals` config](https://huggingface.co/datasets/caiotheodoro/plumb/viewer/evals) holds every published row and its CI, so each table above is reproducible without rerunning anything. N=18 mix/error weights are not there.
