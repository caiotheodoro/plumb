# PLUMB-V07-CONFIRM protocol preparation — non-final design note

**Status:** preparatory machinery only. This is not a decision entry, not a freeze, and not
evidence. It exists so the eventual freeze entry can quote exact, tested machinery
rather than prose that is later reinterpreted.

## What is implemented now

- `eval/plumb_eval/v07.py` implements deterministic seed derivation, the
  power arithmetic, Ornith-spec re-draws from caller-supplied spec objects,
  and freeze-payload validation.
- `eval/scripts/v07.py` exposes `freeze`, `seeds`, `data`, and `report`
  interfaces. In this wave every real measurement mode refuses closed.
- `eval/tests/test_v07.py` pins deterministic seeds, reserved-seed avoidance,
  the published power arithmetic, Ornith fixture preservation, reproducible
  extra draws, and refusal modes.

## Draft protocol content for the eventual freeze entry

Question: on fresh held-out twin files, does a trained checker beat the best
model-free row on PASS/FLAG verdict accuracy?

Primary family (Holm, one-sided alpha 0.025): `tab-nopos` (10 seeds),
`text-hs-223` (at least 5 seeds), and `text-blend-281` (at least 5 seeds).
Each primary arm is compared with the binding floor, never with another arm.

Floors: the eight existing model-free rows plus `train_constant` and `stump`,
both fitted only on the v0.7 train partition. The binding floor is the highest
pooled verdict accuracy over the five evaluation files, tie-broken by
severity-weighted recall. It is computed by code and cannot be chosen after
inspection.

Ceilings, reported but never tested as arms: `rule_program` and `oracle`.

Unit and interval: task-level paired verdict correctness. The interval is the
two-level percentile bootstrap over model seeds and tasks within generator
seed strata, 10,000 resamples, numpy seed 11. The one-sided bootstrap p is the
share of differences less than or equal to zero. The decision rule requires
both Holm-adjusted p < 0.025 and a 95% lower bound above zero.

Power arithmetic in the preparation tests reproduces SE0 0.015051,
sigma_d^2 0.2206, sigma_d 0.4697, text k=5 power 0.947, tabular k=10 power
0.968, and MDE 0.0275 at n=5000/k=5. If pilot across-seed SD exceeds 0.0077,
text k becomes ceil(5 * (sigma_pilot / 0.0077)^2), capped at 10; n is never
reduced.

Stopping rule: every registered run is attempted once. A model seed counts
only if training finished and it answered all 5,000 evaluation tasks. Seeds
are never dropped for their score. If the owner-filled instance-hour cap is
reached, the analysed set is the complete seeds and the shortfall is a dated
deviation.

Negative-result sentence (template, not a result): “Registered study v0.7:
no trained arm beats the best model-free row on the PASS/FLAG decision; the
closest is {arm} at {d} [{lo}, {hi}] (Holm p {p}). A program that parses the
same text and does the arithmetic scores {y}.”

Contamination gate: every train/evaluation pair must read zero exact and zero
near-duplicate rows before any trained row is reported.

## Explicit blockers before any real freeze or run

1. Issue `#6` is not present in the guidance available here. Generator v0.7
   trade-name/version semantics must not be inferred.
2. The pilot requires AWS/GPU authorization, owner-controlled budget and
   instance-hour cap, external base-model weights, and Ornith Hub data.
3. `resource_caps.instance_hours_cap` is an owner decision and remains blank.
4. The final freeze requires the next free decision number plus `artifacts/v07/freeze.json` committed,
   an annotated `v07-freeze` tag created and pushed before seeds/data/runs.
   Tag creation/push is outside this agent's authority.
5. Real seed derivation artifacts, generation, training, inference, scoring,
   `docs/V07_PAIRED.json`, README headline replacement, and figure updates are
   post-freeze measurement execution and are blocked.

## CUDA recipe skeleton status

The recipe skeletons are present as non-executed drafts:
`curriculum/scripts/hf_train_text.py` and `curriculum/scripts/hf_eval_text.py`.
They pin configuration fields in code and fail closed until explicit repo,
revision, data paths, seed and output paths are supplied by an authorized run.
They do not download weights and were not executed.
