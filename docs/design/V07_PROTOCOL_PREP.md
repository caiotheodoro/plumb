# PLUMB-V07-CONFIRM protocol preparation — harness-only design note

**Status:** preparatory machinery only. This is not the protocol-freeze decision,
not a freeze, and not evidence. R48 records the harness boundary. No v0.7 seed
artifact, generated evaluation row, pilot reading, training output, raw
completion, paired analysis, or result exists in this branch.

## Implemented machinery

- `eval/plumb_eval/v07.py` implements deterministic seed derivation, reserved
  seed avoidance, power arithmetic, Ornith-spec re-draws from caller-supplied
  spec objects, the owner-fillable freeze payload draft, pilot validation,
  generated-data authentication, row validation, exact raw-evidence/archive
  linkage, exact-set manifest verification, floor construction, and the
  registered report computation.
- `eval/scripts/v07.py` exposes `draft`, `freeze`, `seeds`, `data`, `floors`,
  `report`, `report --check`, and `manifest`. Before owner/AWS/tag inputs exist
  these commands fail closed. `seeds` requires an annotated tag visible on
  origin; downstream input loading re-verifies the exact local/origin tag
  object, peeled commit, freeze blob bytes, seed-rule hash, and re-derived
  seed triples rather than trusting the seeds JSON.
- `curriculum/scripts/hf_train_text.py` and `curriculum/scripts/hf_eval_text.py`
  are lazy-import CUDA implementations of the frozen text recipe surface. They
  are real AWS entry points, not skeleton measurements, and were not executed
  here. Their heavy dependencies are isolated behind curriculum's optional
  `cuda` extra so validation hosts install no CUDA stack.
- `eval/scripts/trained_baseline.py train` supports mutually exclusive
  `--train-file`/`--out-dir` v0.7 row production without altering the legacy
  R8 cells. Train-file mode requires the post-freeze seeds/data artifact and
  canonical train/evaluation files whose digests match it; emitted row and
  training metadata carry those digests. Text evaluation likewise requires
  the exact authenticated evaluation inputs before inference.
- `Makefile` has explicit `v07-*` targets. They are intentionally outside the
  default artifact freshness `CHECKS` while no post-freeze evidence exists.

## Draft protocol content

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
deviation. If fewer than three seeds of a text arm finish, that arm is
incomplete and leaves a family only through a dated deviation.

Contamination gate: every train/evaluation pair must read zero exact and zero
near-duplicate rows before any trained row is reported.

Evidence boundary: the report path admits no row without generation-side raw
output evidence. The raw member must exist exactly once in a raw tar.xz
archive, hash exactly as named in the row, and contain one raw output per
authenticated evaluation task in order. Manifest verification is exact-set in
both directions; deletion or fabrication of an evidence key is an error.
Pilot validation enforces numeric ranges and provenance fields, but those
fields are only malformed-input validation: they do not by themselves prove
AWS execution.

## Explicit blockers before any real freeze or run

1. The issue #22 placeholder "R36" is already impossible because R36 is spent
   on contamination correction. The actual freeze entry must use the next free
   number when written; this branch does not write it.
2. P0 requires owner authorization, AWS/GPU execution, an owner-controlled
   instance-hour cap, external base-model weights, and pinned Ornith data.
   `resource_caps.instance_hours_cap` is blank in the draft.
3. The base-model and Ornith pins in the draft were observed from public Hub
   metadata during harness preparation and must be deliberately confirmed by
   the owner/protocol author before freeze.
4. The freeze requires the protocol decision entry plus `artifacts/v07/freeze.json`
   committed, then annotated tag `v07-freeze` created and pushed before seeds,
   data, training, inference, rows, or reports. Tag creation/push is outside
   this agent's authority.
5. README/figure/status replacement is post-result work and is not present.
