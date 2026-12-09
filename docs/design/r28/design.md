# Smallest credible next evidence lane for Plumb

**Status:** design only. Nothing in this document has been run, frozen, registered, generated, or measured. It is written to avoid a weak positive-looking study. The broad claims remain impossible to decide with free/local evidence alone; the proposed lane is the smallest one that can produce a non-circular benchmark-validity result and a real open-model row without hiding the floors.

## 0. Ground truth from the current evidence

The design is constrained by these facts already in the tree and scoring record:

- The round-7 adjudication says there is no positive substantive result: no LM cell beats a train-chosen constant or clears the cue floor, and the complete LM row is near-constant (`round7-score.md`, lines 53-56). Its first three highest-leverage actions are exactly a registered capable-model row at `>=3` seeds/draws, a rule-resistant track plus oracle validation, and leak repair over at least five generator seeds (`round7-score.md`, lines 66-68).
- The frozen regex+`Decimal` rule program scores sw-recall 0.999, precision 0.988/0.987, verdict accuracy 0.997, and located recall 0.999 on v0.2/v0.3 (`README.md:152`). On an adversarial fresh seed it reached 1.000 recall and at least 0.993 precision (`round7/scoring/plumb/adversarial.md:47-57`). Therefore v0.2-v0.5 text rows measure whether a model can imitate a short parser, not document review in general.
- The strongest complete open-model row, Qwen2.5-3B-Instruct Q4_K_M at n=1000, is below the train-selected constant on recall: v0.2 difference -0.258 [-0.292,-0.225], v0.3 -0.240 [-0.276,-0.204]; its v0.2 shuffled answer control does not reject (`README.md:154-165`, `DECISIONS.md:2125-2146`). It also exhibits thread-count nondeterminism (`README.md:150`).
- Phi-4-mini's pilot dependence on the form is only a pilot signal: n=49 on v0.3, sw-recall 0.350 but still below the cue floor; on v0.4 dependence disappears (`DECISIONS.md:2187` and following, summarized in `README.md:167-175`). It justifies a full registered cell only after the instrument is fixed, not a claim now.
- v0.4 is **not bounded** and v0.5 is only **reduced, not bounded** under the frozen ten-seed audit: largest presence-cue interval end 0.1073 against a bound of 0.10; residual held-out means on v0.5 are still 0.068 and 0.052 (`DECISIONS.md:2148-2185`). No floors, trained baseline, or model row exist for v0.5.
- The oracle passes NaN money and inconsistent `percent_complete`, and misses unbacked prior payments (`round7-score.md:37,55`; adversarial probe lines 68-88). These are not cosmetic defects; they are central pay-application failure modes.


## 0A. Binding amendments after adversarial critique

This section is part of the design and overrides any conflicting later text. It was added before any v0.6 model inference, benchmark completion, or audit measurement.

1. **Multi-field leakage probe is mandatory.** The §10 audit includes both the frozen single-field scan and a frozen multi-field interaction probe: depth<=3 decision trees/boosted stumps over the declared nuisance covariates, trained with the same leave-one-seed-out discipline. The multi-field probe has its own boundedness criterion: simultaneous upper bound <=0.10 for mean held-out signed TPR-FPR per class, with the same seed-level uncertainty reporting. A `BOUNDED` leak verdict requires both probes to pass; either probe failing is `LEAK_NOT_BOUNDED`.
2. **`template_ocr_decimal` is mandatory and sequenced first.** It is not optional. It must be implemented, frozen, and measured on design/audit tasks before any benchmark model call. If it meets the frozen programmatic-ceiling criterion, the correct terminal artifact is `PROGRAMMATICALLY_SOLVED` and the expensive model row is not run merely to decorate that negative result. `SCAN_TRACK_VALID_AND_MODEL_SUPPORTS` is unreachable without it.
3. **Quantitative legibility gate.** Every accepted page must pass a deterministic rendered-vs-source decode/legibility check at a frozen threshold before generation acceptance. The gate is part of generation, not a post hoc excuse. The primary gate is character-level template/OCR agreement >=0.995 per page and no in-bounds/overlap violations; pages failing are rejected and regenerated within the frozen retry budget. Difficulty is therefore not illegibility. A frozen reconciliation-manipulation control (`context_only` and `single_page_oracle_features` where feasible) is reported to separate perception from cross-document reconciliation difficulty.
4. **Power and seed inference.** Ten generator seeds support only coarse seed-level inference. The hierarchical bootstrap and leave-one-seed-out are primary uncertainty statements; the independent-task McNemar power table is conditional frame arithmetic only. The observed-discordance power recalculation is binding, and the frame cannot be enlarged after outputs are seen. Output concentration/parse failure routes to `INSTRUMENT_VALID_MODEL_NEGATIVE` or format failure, never a positive interpretation.
5. **Stability audit sized honestly.** The repeat audit is 40 prompts (the first 40 answered benchmark prompts, or all if fewer), not 10. It is powered only to detect gross per-item instability; detection of a 10% flip rate has probability at least 1-(0.9)^40 ~= 0.985 under independence. If fewer than 40 are available, the audit is descriptive and the verdict carries `STABILITY_UNDERPOWERED`.
6. **Token/context feasibility before freeze.** The freeze artifact must contain a paper token-budget calculation and an actual transport-only smoke measurement on training-split images before protocol freeze. No benchmark output is read in that smoke. If prompt+images+reserved output cannot fit the frozen context or the projected cost exceeds caps, the lane ends as `RESOURCE_INFEASIBLE` before benchmark inference.
7. **Correlated oracle misreading controls.** In addition to dual implementation agreement, the freeze includes hand-written adversarial oracle cases derived independently from the contract text, plus the mutation suite. The oracle-validation artifact must state that correlated contract misreading remains possible even if all gates pass.
8. **Freeze schema is exact.** `power_assumptions`, `pre_registered_readings`, nuisance tolerances, direct-evidence exemptions, legibility thresholds, stability size, mmproj filename/sha256/bytes, model file hash/bytes, llama.cpp source commit, binary hash field, prompt hash, stop-rule hash, seeds, mutation ordering, resource caps, and fallback rules must be populated at freeze time. An empty-reading freeze is invalid.
9. **Balancing fallback.** If rejection sampling cannot satisfy frozen nuisance tolerances within the frozen retry budget, generation does not silently continue. The fallback is inverse-probability/reweighting in the audit plus an explicit `BALANCING_FAILED` artifact and `LEAK_NOT_BOUNDED` interpretation unless reweighted boundedness passes; if reweighting is impossible for a class, the lane may still produce oracle/comparator artifacts but no positive model skill claim.
10. **Percent inconsistency rounding.** `PERCENT_INCONSISTENT` compares the printed percent exactly as rendered (0-1, three decimals) with the cent-exact ratio `cumulative/contract_amount`, using absolute tolerance 0.0005 after normal printed rounding; no retainage rounding is involved. Boundary equality is not an exception.
11. **Mutation ordering.** Eligibility and selection use the frozen task-id ordering for each seed; the first five eligible forms in that order are selected before outcomes are examined.
12. **Sequencing.** Freeze the oracle contract first; dual implementations must agree on a small probe frame before full-frame generation. If oracle validation changes semantics afterward, generated frames are invalidated and regenerated before inference.
13. **Duplicate integrity.** Manifests include exact page-image sha256 collision counts and structural near-duplicate counts across seeds. Exact duplicate packets invalidate affected seeds; near duplicates are reported as a limitation.
14. **Font/format familiarity.** Qwen2.5-VL may have seen public G702/G703-style forms. Reading the format is not evidence of skill learned in this study; the only claim is performance on this frozen synthetic packet.
15. **Zero-information outcome.** If `template_ocr_decimal` is absent or the model fails, the lane adds little beyond round 7. Because the comparator is mandatory, absence is implementation failure and must be printed as such rather than converted into a model claim.
16. **Whitened audit seeds.** The arithmetic progression `(6100+i,6300+i,6500+i,6700+i)` is replaced before freeze by SHA256-whitened stream seeds recorded in `plumb_forge.v06_spec.AUDIT_QUADRUPLES`. This also ensures implementation smoke mistakes made before freeze cannot be reused as the registered audit frame. The model frame remains audit quadruples 1-10.

## 1. Negative feasibility, stated first

A decisive version of the broad Plumb thesis is **not feasible** in the free/local setting.

1. **No real-world validation is possible without external labels.** Free synthetic generation can validate a deterministic oracle against itself, but cannot establish accuracy on real pay applications. That requires real or practitioner-written documents plus independent labels or adjudication. No local model, OCR engine, or synthetic mutation suite is a substitute.
2. **No synthetic deterministic benchmark can prove that “rules cannot solve it.”** The oracle itself is a deterministic program. A sufficiently engineered OCR/template/arithmetic program can always be written for a synthetic generator. The only honest question is whether a model beats the **frozen cheap programs and controls** actually included in the study. It cannot prove the nonexistence of a better rule program.
3. **Zero statistical leakage is impossible without deleting the signal.** If an injected class is defined by `applied > approved`, the joint distribution of those evidentiary fields necessarily differs by class. What can be repaired and bounded is **nuisance leakage** — application size, cents digits, position, counts, waiver-size correlations and similar non-evidentiary cues — not the comparison that constitutes the check.
4. **A 3B open local VLM is not a frontier comparator.** It is a real public model and is the strongest credible zero-cost local vision arm identified here, but a pass would not imply frontier-model performance, and a fail would not imply frontier inability.
5. **Exact distribution-free inference across generator seeds is impossible at practical seed counts.** Exact permutation/McNemar calculations can be exact conditional on the observed seeds/tasks or under stated exchangeability/symmetry assumptions. Generalization across the generator-seed distribution needs a seed-cluster bootstrap or an explicit model. This design labels those intervals approximate rather than pretending otherwise.
6. **Exact binary hashes for compiled local software cannot be stated before the binary is built.** The source commit is fixed below. The freeze artifact must record the resulting `llama-server` binary sha256, compiler, flags and system libraries. Inventing those values now would be false precision.

## 2. Recommended lane: `PLUMB-V06-SCAN`

One lane, three gates. Do not run a full-size Phi text row on v0.3/v0.4 first: even a clean positive there would remain vulnerable to the regex ceiling and the failed leak audit.

### Gate 0 — implement and freeze

Implement benchmark **v0.6**, a scan/multidocument child of v0.5, then freeze the protocol before any audit seed or benchmark completion exists.

### Gate 1 — oracle and leak validity

Validate v0.6 with an independently written oracle and a 20-generator-seed nuisance-leak audit. Failure is itself the result; no positive model claim may be made from an invalid or unbounded instrument.

### Gate 2 — one capable open local VLM row

Measure one pinned public VLM on scan inputs from 10 of those generator seeds, 40 tasks per seed, n=400, with all constant/shuffle controls frozen in advance. Report the full metric vector. A positive claim requires the strict gates in section 7; anything weaker is descriptive or negative evidence.

## 3. v0.6 track: scan-multidoc, not normalized text

### 3.1 Input

Each task is a small document packet rendered as page images:

1. G702 summary page;
2. G703 schedule-of-values page;
3. approved change-order / entitlement evidence page;
4. prior-payment certificate or prior approved application page;
5. lien-waiver evidence page when applicable.

The model input is the images plus the same frozen instruction/taxonomy prompt for every task. The prompt does **not** include the normalized structured fields that `text-v1` prints. The existing `rule_program_text_v1` receives exactly the same text instructions and no image pixels. Because the non-image text must be identical apart from the task id, the exact manipulation-check failure is either (a) the program extracting any non-taxonomy numeric field from the prompt or (b) non-identical parsed predictions across tasks within a seed after masking the task id. A constant guess is not leakage; task-dependent extraction is. If triggered, structured content is leaking into the prompt and the track is invalid.

Freeze the rendering at 768x1024 RGB PNG per page, minimum 15 px body glyph height, no downscaling after generation, and at most five images per request. The request's measured prompt+image token count must fit the 8192-token context with at least 512 tokens reserved for output and system overhead; if the training-split smoke violates this, stop before benchmark calls as `RESOURCE_INFEASIBLE` rather than silently resizing after results exist.

Rendering uses randomized but deterministic line placement, attachment ordering, fonts, small translations/rotations, and mild scan noise. Do not use illegibility as the difficulty mechanism: if text cannot be read by a careful human, the task is invalid, not hard. Difficulty must come from cross-document extraction and reconciliation.

### 3.2 Oracle semantics

Keep scorer 2, decimal half-up retainage rounding, severity weights and one-to-one matching. The v0.6 taxonomy has nine ids: eight unchanged ids plus `PERCENT_INCONSISTENT` (LOW, weight 0.3) **replacing** `PERCENT_OVERSTATED`. Historical v0.2-v0.5 artifacts are not rewritten; v0.6 rows are not poolable with them as identical-taxonomy rows. Amend the oracle contract in one versioned change:

- reject non-finite, missing, negative-where-forbidden, or unit-inconsistent structured numeric fields as invalid rather than passing them;
- `PERCENT_INCONSISTENT` fires on material inconsistency between printed percent complete and cumulative/contract, in either direction, with a fixed tolerance stated in the contract;
- `PRIOR_PAYMENT_ERROR` is extended to prior payments unsupported by the prior-payment evidence page, rather than only arithmetic inconsistency inside the current form;
- waiver and change-order checks must use the evidence pages, not only context fields copied into the normalized object.

The exact tolerance and schema must be frozen before data generation. If these semantics cannot be made deterministic, do not proceed.

### 3.3 Nuisance-leak repair

v0.6 inherits v0.3 random positions, the v0.5 narrow cue bands, and the v0.5 exception-prevalence/injection process, then adds explicit nuisance balancing. Do not rebalance PASS/FLAG to a convenient 50/50: `flag_all` must retain the high natural-prevalence verdict floor. Report prevalence and prevalence-reweighted secondary metrics by seed.

- sample exception assignment independently of application size decile, line count, number of change orders, state/template, waiver presence, prior-payment ratio bucket, cents digit-pair bucket, and line-position bucket;
- use rejection sampling or inverse-probability reweighting during generation to match the marginal joint distribution of those predeclared nuisance covariates across positive and negative forms for each class, within tolerances frozen before audit seeds are generated;
- exempt direct evidentiary comparisons from balancing and say so in the artifact. They are signal, not leakage;
- retain the pairing/digest metadata needed to detect position and cue shortcuts.

The repair may be tuned only on two design seed quadruples, then frozen:

```text
D1 = (seed 9101, position 9303, cue 9404, layout 9505)
D2 = (seed 9102, position 9304, cue 9405, layout 9506)
```

Every design-seed inspection that changes the generator must be logged. None of D1/D2 may appear in the audit or model frame.

## 4. Frozen seeds, samples and power

### 4.1 Audit frame

Twenty audit seed quadruples, fixed now:

```text
A_i = (6100+i, 6300+i, 6500+i, 6700+i), i = 1,...,20
```

For each `A_i`, generate 1,000 benchmark-partition tasks. Total audit frame: 20,000 tasks. The unit of replication is the generator seed.

### 4.2 Model frame

Use `A_1,...,A_10` for the model row. Within each seed, order task ids by `sha256("plumb-v06:" + task_id)` and take the first 40. Total planned model calls: `10 x 40 = 400`, one greedy completion per task. No additional call is allowed to replace a parse failure.

This uses **generator seeds**, not stochastic decode seeds, as the >=3-seed replication. That choice is deliberate: the primary decode is greedy, so a decode seed is nearly meaningless; generator seeds measure the noise dimension that matters here. A small deterministic-output stability audit is specified in section 8 but is not part of the primary endpoint.

### 4.3 Power, honestly bounded

The main binary endpoint is paired verdict correctness of the model versus a frozen constant control. Exact conditional McNemar power at one-sided alpha 0.025, under an independent-task design model, is:

| total tasks | model correct / control wrong `p10` | control correct / model wrong `p01` | difference | exact power |
|---:|---:|---:|---:|---:|
| 300 | 0.20 | 0.10 | +0.10 | 0.874 |
| 400 | 0.20 | 0.10 | +0.10 | **0.951** |
| 400 | 0.25 | 0.10 | +0.15 | 0.999 |
| 400 | 0.15 | 0.05 | +0.10 | 0.995 |
| 400 | 0.30 | 0.15 | +0.15 | 0.994 |

These numbers are exact for the stated independent-task/binomial design cell, **not** for clustered generator seeds. Actual power will be lower or unknown if seed-level intraclass correlation is material. The study is therefore powered only for a large, practically important verdict-accuracy separation of about 0.10 under favorable discordance; it is not powered to rescue a 0.02-0.05 effect into a positive claim. That is intentional.

For continuous severity-weighted recall differences, n=400 gives a conservative independent-difference standard error of at most `sqrt(2*0.25/400)=0.035`; pairing normally reduces it, clustering can increase it. The primary uncertainty statement is the seed-and-task hierarchical bootstrap below, not this normal approximation.

After generation but before unblinding model outputs, compute control/task discordance and re-run the exact power enumeration with the frozen frame counts. If power for the predeclared `p10=0.20,p01=0.10` design cell is below 0.8, the verdict is `UNDERPOWERED`; do not reinterpret a nominal p-value as support.

## 5. Model, endpoint and decoding

### 5.1 Primary public model

`ggml-org/Qwen2.5-VL-3B-Instruct-GGUF`

- repository revision/commit: `5037fcf163dd95d1e41d1974465f0898ed108ca2`
- license: Apache-2.0
- model file: `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf`
- model file sha256: `d02fe9b69ad8cadbbd228e387667af66612c44bed29ffc8eb1e7caf9ac486c12`
- model file bytes: `1,929,901,056`
- vision projector: `mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf`
- projector sha256: `980c9b2f78c04e6cff93d277ada09e768394f112d75db3b4e9dea8a69f9fb904`
- projector bytes: `844,757,728`
- total public weight download: `2,774,658,784` bytes before runtime/cache overhead

This is the only scored model arm. Do not add SmolVLM or Phi after seeing its results.

### 5.2 Runtime and endpoint

Run locally, no paid API and no network inference endpoint:

```text
llama-server endpoint: http://127.0.0.1:18080/v1/chat/completions
llama.cpp source: ggml-org/llama.cpp tag v1.1.1
tag object: 731c011799cf4944c5655e333ff055c5b6a29902
commit:     1579b02545274244eb159d204218d8dfab37baf0
```

One server process, one sequence at a time, 4 CPU threads. Decoding:

```json
{
  "temperature": 0.0,
  "top_k": 1,
  "top_p": 1.0,
  "repeat_penalty": 1.0,
  "seed": 0,
  "max_tokens": 384,
  "context_tokens": 8192
}
```

Record the sha256 of the built `llama-server` binary, compiler/version, cmake flags, OS/libc, CPU model, thread count, image-resize settings, exact request template, response token counts, wall and CPU seconds in every run record. The generator process imports no scorer or gold oracle.

No OpenAI, DeepSeek, Modal, AWS, or other paid endpoint is part of this lane. If a future funded lane adds one, it must reuse the frozen frame and controls rather than replacing them after the fact.

## 6. Frozen floors and controls

Compute every control on exactly the same 400 tasks. Controls never see hidden gold during generation of their answers.

1. `always_pass`.
2. `flag_all` — emits every taxonomy id on every task.
3. `flag_high` — emits all HIGH ids on every task.
4. `constant_train_best` — the best constant set of at most three taxonomy ids selected only on a v0.6 training/design split: seed 4242, position seed 304, cue seed 404, layout seed 707, n=1000, partition `train`. Selection criterion: verdict accuracy first, then fewer emitted ids, then lexicographic id list. The selected set, train file digest and selection code hash are frozen before model calls.
5. `constant_modal` — the model's own modal exact answer algorithmically applied to every form; uses no gold. The algorithm is frozen even though the constant can only be materialized after completions.
6. `shuffled` — model answers permuted across forms within seed, 10,000 permutations, permutation seed 11; one-sided p `(1 + #{null >= observed}) / (1 + 10000)` for severity-weighted recall and verdict accuracy.
7. `context_only` — uses contract/context metadata but no page images.
8. `rule_program_text_v1` — the existing regex+`Decimal` program, unmodified, given only the scan-track text instructions. This is a leak/manipulation control, not a serious vision competitor.
9. `template_ocr_decimal` — a deterministic OCR/template extraction plus the same Decimal verifier, if implemented. It must be frozen before benchmark use, with source and binary/model hashes recorded. It is a required arm if implementable within the lane budget; if it is not implemented, the report must state that programmatic solvability beyond the old regex program remains untested.
10. `oracle_gold` — ceiling/harness check only.

A positive model result may not be claimed merely because recall is high: `flag_all` has perfect recall by construction and remains in the table.

## 7. Analysis, multiplicity and verdicts

### 7.1 Endpoints

Primary family, Holm-adjusted across four directional tests at one-sided alpha 0.025:

1. **Verdict accuracy, model minus `constant_train_best`**: paired exact one-sided McNemar test.
2. **Verdict accuracy, model minus `flag_all`**: paired exact one-sided McNemar test.
3. **Severity-weighted recall, model minus `constant_train_best`**: paired sign-flip/permutation test within seed; reported with hierarchical bootstrap interval.
4. **Form dependence**: observed severity-weighted recall versus the frozen shuffled-answer null, exact randomization p-value as finite-Monte-Carlo corrected above.

Secondary, descriptive unless separately corrected: HIGH recall, precision, false positives/task, located recall/precision, verdict-field accuracy, parse rate, output concentration, per-class recall, seed-level dispersion, and shortcut/position analyses.

### 7.2 Uncertainty

- Cluster bootstrap: resample the 10 generator seeds, then tasks within seeds, 10,000 resamples, seed 11. Recompute control selection **inside** resamples only if the control-selection rule itself is part of the estimand; otherwise hold the frozen train constant fixed. Report both if they differ.
- Exact Clopper-Pearson intervals for parse rate and binary oracle-agreement/mutation rates.
- McNemar exact p-values for binary paired accuracy endpoints; these are exact conditional on the frame, not exact across generator seeds.
- Leave-one-seed-out model metrics. If one seed carries the result, say so.
- Holm adjustment within the four-test primary family. Every other comparison is descriptive unless it was in the freeze.

### 7.3 Verdicts

- `SCAN_TRACK_VALID_AND_MODEL_SUPPORTS`: all of these hold: independent oracle agreement gate passes; nuisance-leak verdict is `BOUNDED`; `template_ocr_decimal` is implemented and does not dominate the model; model parse completeness meets the frame requirement; all four primary endpoints reject after Holm; model precision and FP/task are not worse than both `constant_train_best` and `flag_all`; located recall is materially above zero with a lower cluster-bootstrap bound above 0; no seed exclusion or post-hoc repair is needed.
- `INSTRUMENT_VALID_MODEL_NEGATIVE`: oracle and leak gates pass, but at least one primary endpoint fails or the model is below a constant/shuffle/cheap floor. This is still useful evidence.
- `PROGRAMMATIC_FLOOR_UNTESTED`: `template_ocr_decimal` is not implemented within the lane budget. Print all rows, but the highest permitted interpretation is “beats the listed non-OCR controls”; it is not `SCAN_TRACK_VALID_AND_MODEL_SUPPORTS`.
- `TRACK_LEAKS`: the old regex program or an unintended text side channel scores above a no-op control, or prompt contamination is found.
- `PROGRAMMATICALLY_SOLVED`: `template_ocr_decimal` reaches the frozen ceiling criterion (sw-recall >=0.99 and precision >=0.99) or Pareto-dominates the model. This does not invalidate the measurement, but it prohibits claiming that the task requires model-like document understanding.
- `ORACLE_INVALID`: independent-oracle disagreement, schema acceptance of NaN/missing money, or failure of a mandatory mutation control.
- `LEAK_NOT_BOUNDED`: nuisance leakage exceeds the frozen bound or multiplicity-controlled intervals cannot exclude it. Model rows may be printed, but no positive benchmark-skill claim is allowed.
- `RESOURCE_INFEASIBLE`: projected inference cost from the training-split smoke exceeds the cap before benchmark calls begin.
- `INCOMPLETE` / `UNDERPOWERED`: stopping rules below trigger. No positive claim.

## 8. Stop rules and stability audit

1. Freeze before audit seeds or benchmark calls. Any later change is a dated deviation and makes affected analyses post hoc.
2. Training-split smoke: at most 8 prompts, only to verify endpoint operation, image acceptance, parse shape, memory, and throughput. Do not read benchmark outputs or tune the prompt on smoke failures that reveal capability; only transport/schema defects may be fixed before freeze.
3. If projected primary inference exceeds **30 CPU-hours**, **72 wall-clock hours**, **12 GB RAM**, or **8 CPU threads**, stop before benchmark calls with `RESOURCE_INFEASIBLE`.
4. Primary prompts run in frozen seed/task order. No new call starts after 72 wall-hours. The analysed frame is the longest common answered prefix within every seed, truncated so every seed contributes the same n. If common n/seed is 40, the frame is complete. If it is 30-39 because of the clock, analyse it only as `REDUCED_PREDECLARED` and recompute power before unblinding; if power is below 0.8 the verdict is `UNDERPOWERED`. If common n/seed is below 30 in any seed, report counts with no reading. Do not drop a slow seed after the fact.
5. Transport failure: three retries inside one run record; persistent failure is an error row and scores as a parse miss. Rows are never deleted.
6. Server crash: restart the identical binary/flags once and resume at the next unanswered prompt. A second crash stops the lane as `INCOMPLETE`.
7. Stability audit: after primary completion, repeat the first 10 answered prompts once with identical inputs/settings. Report exact raw-output agreement and score agreement. These repeats are not pooled into the primary score. If they disagree, the primary result is labelled thread/runtime-sensitive, as the existing Qwen row already is.
8. No prompt, model, quantization, task, seed, parse-rule, threshold, or scorer edits after the first benchmark completion is read.

## 9. Independent oracle validation, free/local only

Before model inference:

1. **Independent implementation.** A second implementation of the v0.6 oracle is written from the frozen contract by an implementer/agent instructed not to copy `plumb_forge.verify`. It may use exact `Decimal`/`Fraction` arithmetic but may not import the production verifier. Its source hash is recorded.
2. **Full-frame agreement.** Run both implementations over all 20,000 audit tasks. Require exact agreement of PASS/FLAG and exception type/severity/line multiset on 20,000/20,000. Any disagreement stops as `ORACLE_INVALID` until resolved before model outputs. With zero disagreements, report the exact Clopper-Pearson upper bound rather than claiming perfection.
3. **Mandatory mutation suite.** For each mutation type, select the first 5 mutation-eligible forms from each of the 20 seeds in the frozen task order: exactly 100 base cases per mutation type. Cases of different types may share a base form and are not independent replicates; the 100/100 criterion is a deterministic acceptance gate, not a prevalence estimate. Mutation types: line arithmetic +1 cent; balance +1 cent; completed-stored +1 cent; retainage +1 cent; percent inconsistency low; percent inconsistency high; unbacked prior-payment increase; unbacked prior-payment decrease; NaN money; missing money; waiver mismatch; wrong change-order entitlement; duplicated change order; no-op control. Total 1,400 cases. If any seed lacks 5 eligible forms for a required mutation, the audit frame fails acceptance; do not substitute after looking at outcomes. In-scope deterministic mutations must be detected at 100/100; NaN/missing money must be schema-invalid 100/100; each no-op must produce no new flag 100/100. Borderline mutations outside this list are descriptive and never counted as failures after the fact.
4. **Input validation.** Assert that the oracle used for scoring consumes the same evidence semantics represented in the images and does not silently read a hidden normalized field unavailable in principle from the packet.
5. **Rendering/legibility check.** A deterministic layout checker confirms all evidence regions are inside page bounds and non-overlapping. A small local OCR/template consistency check may be reported, but OCR errors do not prove human illegibility. Human visual validation is outside the free lane.

This is independent validation only in the limited mechanical sense. It is circular about the synthetic world itself and cannot validate whether the semantics match real construction accounting practice.

## 10. Leak audit and multiplicity control

For each of the 20 audit seeds and each of the nine classes:

- freeze a nuisance-field list before generation. Exclude direct evidentiary pairs; include at least application size, current due, waiver amount, counts of change orders/waivers/lines, prior-payment ratio, cents digit pairs, template/state, line-position features, and the v0.4/v0.5 presence-cue fields that remain applicable;
- leave one seed out, choose the best single-field threshold rule `field > c` or `field <= c` on the other 19 seeds, and score signed TPR-FPR on the held-out seed;
- report the 20 values per class, mean, standard deviation, min/max, and a seed-level interval;
- report in-sample and pair-fitted values only as biased diagnostics, never as the headline.

Multiplicity and uncertainty:

- Holm-adjust exact sign-flip permutation p-values across the nine class-level nuisance-leak tests when testing positive mean leakage; enumerate all `2^20 = 1,048,576` sign assignments. This is exact only under the stated sign-symmetry/exchangeability assumption, not distribution-free.
- For the boundedness decision, use simultaneous upper confidence bounds across the nine classes: Bonferroni-adjusted one-sided Student-t upper bounds over the 20 seeds, familywise confidence 95%. These intervals are approximate because no exact distribution-free interval exists here; report the exact sign-flip analysis beside them as a sensitivity analysis. Holm-adjusted p-values do **not** by themselves prove boundedness.
- The frozen bound is upper simultaneous bound <=0.10 for every nuisance class statistic and <=0.10 absolute for every predeclared presence cue.
- Verdicts: `BOUNDED` or `NOT_BOUNDED`. Direct evidentiary fields are excluded from the nuisance audit only when named in the freeze; they are not residuals and do not create a middle verdict.

Expected sensitivity based on the existing v0.5 audit: with 20 seeds, a residual standard deviation of about 0.04-0.06 gives a standard error of roughly 0.009-0.013 before multiplicity. Thus a true residual mean near 0.02-0.03 has a credible chance of passing a 0.10 simultaneous upper-bound rule; a mean near the observed v0.5 residual 0.05-0.07 is borderline or fails. The audit is not powered to certify tiny effects below zero exactly; it is a bound, not a proof of absence.

## 11. Artifact schemas

All artifacts carry `schema`, `protocol_version`, `benchmark_version`, `created_at_utc`, `code_commit`, `code_tree_sha256`, and `deviations`. Required schemas:

### `plumb.v06_freeze/1`

```json
{
  "schema": "plumb.v06_freeze/1",
  "protocol_version": "v06-scan-r1",
  "repo_commit": "...",
  "models": [{"id": "ggml-org/Qwen2.5-VL-3B-Instruct-GGUF", "revision": "5037fcf...", "files": [{"name": "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf", "sha256": "d02fe9...", "bytes": 1929901056}]}],
  "runtime": {"source_commit": "1579b02545274244eb159d204218d8dfab37baf0", "endpoint": "http://127.0.0.1:18080/v1/chat/completions", "binary_sha256": "recorded_after_build"},
  "seeds": {"design": [], "audit": [], "model_eval": [], "shuffle": 11, "bootstrap": 11},
  "sample_plan": {"audit_n_per_seed": 1000, "model_seeds": 10, "model_n_per_seed": 40},
  "prompt_sha256": "...",
  "stop_rules_sha256": "...",
  "power_assumptions": {},
  "pre_registered_readings": {}
}
```

### `plumb.task_manifest/1`

One per seed: generator seeds, partition, n, ordered task ids or digest, input page-image sha256 per task, signature digest, image digest, nuisance balancing report, direct-evidence exemption list, and oracle-label digest.

### `plumb.run_record/2`

Extends the current `plumb.run_record/1`: task id, generation seed, draw/call index, image hashes, prompt hash, message-template hash, raw completion, no repaired completion, model file sha256/bytes/revision, endpoint, server binary hash, decoding, runtime, threads, tokens, start/finish timestamps, wall/cpu seconds, transport errors and retry count. No score fields.

### `plumb.score_rows/1`

One row per task/control/model with parsed answer, gold exception multiset, one-to-one match mask, located match mask, false positives, correctness bits, and all metric inputs sufficient for an outside scorer to recompute the table without rerunning inference.

### `plumb.controls_v06/1`

Frozen constants and their selection input digest; modal constant materialization algorithm; shuffle permutation seed/count; exact/permutation p-values; control predictions or row-level references.

### `plumb.leak_audit_v06/1`

Seed quadruples, nuisance fields, fitted rule per held-out seed, TPR/FPR, leave-one-seed-out values, simultaneous intervals, sign-flip/permutation details, Holm adjustment, bound verdict and direct-evidence exemptions.

### `plumb.oracle_validation_v06/1`

Independent implementation hash, comparison frame digest, agreement counts, exact intervals, mutation definitions/results, schema-invalid tests, and rendering/layout checks.

### `plumb.v06_verdict/1`

Final verdict, endpoint table, power recalculation, multiplicity table, seed-level dispersion, negative controls, deviations, cost/compute ledger, hashes of all inputs/outputs, and the exact claims allowed/forbidden by the result.

## 12. Cost and compute ledger

Observed cost of this design document: inspection and writing only; 0 model calls, 0 GPU seconds, 0 USD, no measurements run.

Projected lane cost, using prior repo figures only:

- generation/audit: current tables cost about 107 CPU-seconds per 1,000 forms (`DECISIONS.md`, R16 effort note); multidocument rendering is budgeted at up to 4x, so 20,000 forms are budgeted at about 2,140-8,560 CPU-seconds (0.6-2.4 CPU-hours);
- oracle validation and scoring: under 1 CPU-hour;
- model inference: prior Qwen2.5-3B **text** rows averaged roughly 100-200 CPU-seconds/call under contention, and 1,367 calls cost 170,654 CPU-seconds. Vision tokens may increase or decrease cost depending resolution. Planning envelope: 120-240 CPU-seconds/call x 400 = **13.3-26.7 CPU-hours**. If the train-split smoke projects above 30 CPU-hours, the lane is exactly `RESOURCE_INFEASIBLE`;
- memory/disk: weights/projector download 2.78 GB; runtime memory hard cap 12 GB; artifacts/images expected under 20 GB but must be measured and recorded;
- wall time: hard cap 72 hours on the shared VM; GPU 0; paid API cost USD 0; human labels 0.

Do not saturate the shared VM. One server process at 4 threads is the default. Parallel generation jobs may use at most 4 additional threads and must be nice-level 10 or lower priority.

## 13. Failure interpretations that must be printed verbatim in substance

- If the model is below `constant_train_best`, `constant_modal`, or its own shuffled answers, the result is **no evidence that the model read the document packet**, regardless of raw recall.
- If verdict accuracy improves but severity-weighted or located recall does not, the result is verdict guessing or selective type emission, not review competence.
- If recall improves but precision/FP-task is worse than the binding floor, the result is not useful review evidence.
- If parse rate is low, the row measures instruction/format failure first; do not convert it into a capability claim in either direction.
- If `template_ocr_decimal` or another frozen deterministic floor dominates the model, the benchmark is programmatically solved by the measured floor. That is a negative result for model necessity, not evidence that no program could ever solve it.
- If leak repair fails, residual generator cues remain a plausible explanation of every model and control result; no positive skill claim is valid.
- If results vary materially by seed or repeated deterministic outputs disagree, the row is unstable and any pooled interval must be discounted accordingly.
- Even a clean pass is only: **this pinned Qwen2.5-VL-3B Q4_K_M, on this synthetic scan-multidoc v0.6 frame, beat these frozen controls under these seeds.** It is not evidence of real-world pay-application accuracy, frontier-model inferiority/superiority, or the impossibility of a better deterministic parser.

## 14. Why this is the smallest credible lane, and what was rejected

- **Rejected: full-size Phi-4-mini text-v1 on v0.3/v0.4.** It follows directly from the R15 pilot, but a positive would still be a text-track result beside a regex+Decimal ceiling and a failed leak audit. It is cheap evidence of the wrong question.
- **Rejected: simply adding floors to v0.5.** Necessary bookkeeping, but v0.5 is already reduced-not-bounded and remains solved by parsing the normalized payload.
- **Rejected: a tiny n=60 confirmation run.** The prior pilot already showed how misleading that is: wide intervals, unequal cell sizes, and no benchmark-row status. n=400 is the smallest size here with exact conditional McNemar power above 0.9 in the stated +0.10 design cell.
- **Rejected: claiming external validity from synthetic mutations.** Mutations validate oracle mechanics, not construction practice.

If the implementation budget cannot cover v0.6 plus independent oracle validation plus the leak audit, the correct next artifact is a narrower instrument-repair paper/report, not a model row. A model row on the current text benchmark would look more positive than the evidence warrants even if every control were frozen.
