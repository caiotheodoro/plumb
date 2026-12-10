# Plumb — Benchmark & Scoring Contracts (FIXED)

Changes require a DECISIONS.md entry with evidence. Generator, verifier,
scorer, contamination monitor, and eval all conform.

## 1. Task definition

One task = a pay application (G702 summary + G703 schedule of values) plus
contract context (contract SOV, prior approved cumulative per line, approved
change orders, retainage %, waiver coverage), presented as rendered document
images + structured ground truth for oracle tracing.

Model emits exception report JSON:

```json
{
  "verdict": "PASS" | "FLAG",
  "exceptions": [
    {
      "type": "EXCEPTION_TYPE",
      "severity": "HIGH" | "MEDIUM" | "LOW",
      "line": "Concrete - Foundation",
      "observed": "this-period 1,250; cumulative 9,750; prior 8,250",
      "corrected": "this-period 1,500",
      "citation": "G703 line 4",
      "correction": "restate this-period as 1,500"
    }
  ]
}
```

## 2. Exception taxonomy + severity weights

| Class | id | Severity | Weight |
|---|---|---|---|
| Line arithmetic error (this-period or balance) | `MATH_ERROR` | HIGH | 1.0 |
| Over-certified line (cumulative > contract amount) | `OVERPAYMENT` | HIGH | 1.0 |
| Change-order amount exceeds approved entitlement | `CO_EXCEEDED` | HIGH | 1.0 |
| G702 summary total doesn't tie to G703 | `TOTAL_MISMATCH` | HIGH | 1.0 |
| Retainage computed incorrectly | `RETAINAGE_ERROR` | MEDIUM | 0.6 |
| Current payment due miscomputed | `PRIOR_PAYMENT_ERROR` | MEDIUM | 0.6 |
| Lien waiver missing for requested amount | `WAIVER_MISSING` | MEDIUM | 0.6 |
| Change order double-counted in SOV | `DOUBLE_COUNT` | MEDIUM | 0.6 |
| Percent-complete over-stated vs contract | `PERCENT_OVERSTATED` | LOW | 0.3 |

Severity-weighted recall `R_w = Σ w·caught / Σ w` over exception-bearing
tasks; caught iff type matches (HIGH classes also match severity). Precision =
(emitted − false positives) / emitted. Unparseable = parse miss.

**Scorer 2** (2026-12-03, `docs/DECISIONS.md` R13; introduced as
`score.SCORER_VERSION = 2`):
a predicted exception is a true positive only when it is matched one-to-one
with an expected exception of the same type (HIGH: same severity); every
other predicted instance is a false positive. Scorer 1 counted an instance
as a true positive when *some* expected exception had its type, so repeating
a correct type raised precision. Recall is unchanged. One committed row
moves, `oracle_rounded` (R13 has both columns).

**Scorer 3** (2026-12-08, `docs/DECISIONS.md` R31; `score.SCORER_VERSION`):
scorer 2's matching rule is unchanged, but aggregate precision over zero
emitted predictions is undefined and serializes as JSON null, never as the
vacuously perfect 1.0. Committed pre-correction artifacts remain historical
scorer-2 evidence; where their bytes encode the vacuous value, the
artifact-reproduction scripts use an explicit legacy compatibility flag
rather than rewriting those bytes.

These registered metrics do not read `line`, `observed`, `corrected`,
`citation` or the `verdict` string: a model that names the right type on the
wrong line is paid in full. Reported beside them since 2026-12-02
(`docs/DECISIONS.md` R10, additive, the definitions above unchanged):
**located recall / precision** (`plumb_forge.score.score_located`: same type,
same severity, same `line` up to case and spacing, one prediction per
expected exception), **verdict-field accuracy** (the emitted string against
gold) and **verdict consistency** (the string agrees with whether exceptions
were emitted). `corrected` and `citation` are still unscored outside the
v0.1-string exact-match metric.

**Retainage rounding is a property of the benchmark version**
(`plumb_forge.version.ROUNDING`, R13). v0.2 and v0.3: Python `round` on the
binary-float product, which on a product ending in exactly half a cent can
land a cent under the printed figures; every such benchmark task is listed
in `docs/LM_ZERO_SHOT.json` (`rule_program_full_benchmark`). Their gold is
not changed, because every published v0.2 / v0.3 number was scored against
it. v0.4 on: the exact decimal product of the two printed figures, rounded
half-up (`verify.retainage_due(..., "decimal")`). This includes v0.7.
Score a task with `verify.verify_task`, which picks the rule from the
task's version. Benchmark v0.7 differs from v0.5 only in one trade-line
vocabulary string (`Speculaing` replaced by `Specialties` at the same list
position); the main, position and cue streams, decimal rounding rule, task
ids and gold exception types are unchanged.

## 3. Oracle (verifier-as-oracle)

`plumb_forge.verify` recomputes every line from the structured fields:

- `this_period == cumulative − prior_cumulative(line)` (MATH_ERROR)
- `balance == contract_amount − cumulative` (MATH_ERROR)
- `cumulative <= contract_amount` (OVERPAYMENT)
- `sum(line.contract_amount) == G702 contract sum` (TOTAL_MISMATCH)
- `sum(cumulative) == completed_stored` (TOTAL_MISMATCH)
- `less_retainage == round(completed_stored × retainage_pct)` (RETAINAGE_ERROR;
  the rounding rule is the version's, §2)
- `current_due == completed_stored − less_retainage − prior_payments`
  (PRIOR_PAYMENT_ERROR)
- per change order: `applied_amount <= approved_amount` (CO_EXCEEDED)
- per waiver: coverage ≥ requested amount (WAIVER_MISSING)

Generator builds a valid app then injects N exceptions; self-check gate
requires oracle == injected set; regenerate on mismatch.

## 4. Data & splits

- **Train/val** stratified by (difficulty decile × exception class), seed 7;
  signature-disjoint; build refuses on overlap > 0.
- **Benchmark**: ~1,000 held-out tasks, seed 777, zero overlap.
- **Difficulty** 0–1: decoy lines, OCR noise, near-miss values (off-by-one
  cents, borderline % complete).

## 5. Contamination monitor

Task signature = SHA-256 over sorted (field, value) pairs of both the pay-app
and the contract-context ground truth. Leak probe fires 1.0 on leaked sets,
0.0 on clean.

Revised 2026-12-01 (DECISIONS.md, "contamination monitor that can fail"):
signatures are **recomputed** from task content on both sides, never read
from the stored field. A **near-duplicate** is an eval task that shares a
structural key with a train task (exception types, state, line count, line
descriptions, difficulty decile) or meets one of the money-alignment rules
below.

For equal raw shapes (line and change-order counts), every fixed summary
money field must agree within $100 and the per-line
`(contract_amount, this_period, cumulative, balance)` tuples and
per-change-order `(approved_amount, applied_amount)` tuples must align as
exact one-to-one tolerant multisets: tuple order is irrelevant, each tuple
is used at most once, and the matcher tests the existence of a complete
bipartite alignment rather than pairing sorted positions. "Within $100" is
inclusive and is evaluated on the exact decimal values represented in the
structured task data; any indexing or prefiltering implementation must
preserve that edge predicate exactly at the boundary. Revised 2026-12-09
(DECISIONS.md R35/R36): R34's sorted-vector fingerprint was
permutation-invariant but could pair the wrong tuples when within-tolerance
perturbations changed tuple sort order; the vector remains only a
fingerprint, never the decision procedure. A floating-point bisect bound
was likewise rejected because it could round inward and drop an edge that
the inclusive decimal predicate accepts.

Padding and embedded-copy controls are additive. First, exact zero-only
schedule rows `(0, 0, 0, 0)` and exact zero-only change orders `(0, 0)` are
ignored when raw shapes differ, but only if the fixed summary fields still
agree within $100 and the complete non-zero line and change-order multisets
align as above. A legitimate zero row therefore cannot create a match by
itself, and it also cannot pad/hide a copied non-zero payload. Second, when
raw shapes differ and the complete non-zero line-money multiset of either
payload is contained in the other's under the same one-to-one tolerant
alignment (multiset equality when the payloads are the same size), the pair
is an embedded-copy near-duplicate even if summary totals were
recomputed. Third, when raw shapes are equal, the same embedded-copy rule
applies only under the narrower zero-row-replacement witness: one side has
strictly fewer non-zero schedule rows, its complete non-zero line-money
multiset is contained in the other's, and the row-count difference is
exactly accounted for by exact zero-only schedule rows present on the
smaller-payload side but absent on the other. This covers replacement of a
legitimate zero row by non-zero structural noise at unchanged raw shape.
These rules cover copied structural noise; partial overlap short of a
complete payload is outside the rule.

`benchmark` refuses to write when the train file is absent (unless
`--allow-missing-train`, which prints `UNCHECKED`) or when exact overlap or
near-duplicates are non-zero. `leakprobe` must read 0 / 0 on the clean pair
and catch every planted one-cent copy and a stale-signature verbatim copy.
Template overlap (types, state, line count) is reported, not gated: the
split is signature-disjoint, not template-disjoint.

## 6. Benchmark rules

Same system prompt for every model; non-thinking verdict output; frontier
scored with identical inputs + scoring code; unparseable = miss; concurrent
eval with JSONL checkpointing.

Gold version. Every scoring path scores against gold recomputed by the
oracle (`plumb_forge.verify.regold`), never a stored `expected` copied
through: `plumb_eval.harness.load_tasks`, `plumb_model.benchmark_eval` and
`plumb_curriculum.textdata.build_eval_records`. Every eval record, scored
row and eval artifact carries `benchmark_version`
(`plumb_forge.version`). Resuming a results file or artifact whose rows
carry another version, or none, is an error.

## 7. Judge calibration (residual prose only)

Pairwise, position-swapped, temp 0, majority ≥3, bootstrap CIs, kappa ≥ 0.85
vs golden-100. Never for core verdicts.
## 8. v0.6 scan-multidoc amendment (R28)

v0.6 is additive; v0.2-v0.5 artifacts and rounding rules are unchanged. The
v0.6 task is a five-page packet (G702, G703, change-order evidence,
prior-payment evidence, lien-waiver evidence) rendered as 768x1024 PNG pages.
The normalized model input never accompanies the model prompt.

The v0.6 taxonomy replaces `PERCENT_OVERSTATED` with
`PERCENT_INCONSISTENT` (LOW, weight 0.3). The printed three-decimal percent
is compared with the cent-exact `cumulative/contract_amount` ratio in either
direction; absolute tolerance is 0.0005 and equality is not an exception.
Money comparisons retain the half-cent tolerance. Retainage is exact decimal
half-up. Non-finite, missing, or negative-where-forbidden numeric input is
schema-invalid. Signed corrections are valid evidence for `this_period`,
`balance`, and `current_due`; contract, cumulative, percent, prior, retainage,
waiver, and change-order amounts remain non-negative. `PRIOR_PAYMENT_ERROR` includes both current-due arithmetic
and claimed prior payments unsupported by the prior-payment evidence total.
The full machine-readable freeze is `artifacts/v06/freeze.json` and the
implementation contract constants are `forge/src/plumb_forge/v06_spec.py`.

### v0.6 artifact schemas

`plumb.v06_freeze/1` fields: schema/protocol/benchmark versions, created UTC,
code commit/tree hash, deviations, pinned model file names/bytes/sha256,
mmproj, llama.cpp source commit/binary hash/compiler/flags, decoding, seed
quadruples and derivation, sample plan/selection hash rule, prompt text/hash,
resource caps and stop-rule hash, paper and measured token/context feasibility,
power assumptions/readings, nuisance fields/tolerances/direct-evidence
exemptions, balancing fallback, mutation ordering, stability size, rendering
constants/font hashes/legibility threshold, oracle rounding/tolerance contract,
and platform.

`plumb.task_manifest/1` fields: seed quadruple, partition, n, frozen ordered
task ids and their digest, normalized task digest, oracle-label digest, exact
raw-page-image digest, nuisance-balancing report, direct-evidence exemption
list, and exact image-hash collision count. The model-frame manifest uses the
same schema with role `model_frame`, frame JSONL path/hash, seed list, and
selection rule.

`plumb.oracle_validation_v06/1` fields: frame size/seeds, production and
independent oracle agreement counts/digests, schema-invalid cases, mutation
suite rows and per-mutation summary in frozen hash order, layout/legibility
checks, hand-written adversarial cases, correlated-misreading limitation, and
pass/fail gate.

`plumb.leak_audit_v06/1` fields: tasks/seeds, nuisance covariates and direct
exemptions, per-class single-field and depth-3 multi-field leave-one-seed-out
signed TPR-FPR values/rules, approximate simultaneous upper bounds, exact
sign-flip sensitivity counts and Holm adjustment, inverse-propensity reweighted
fallback, bound, verdict (`BOUNDED` or `NOT_BOUNDED`), and approximation
limitations.

`plumb.controls_v06/1` fields: arm name, implementation/source hashes,
selection rule, n, metric summary, row-level scores or references, wall/CPU
cost, and for `template_ocr_decimal` the programmatic-ceiling decision. The
exact-frame pre-inference comparator uses role
`exact_model_frame_preinference_comparator` and also carries the single-page
G702 reconciliation ablation.

`plumb.run_record/2` fields: task/seed/draw index, image/prompt/template
hashes, model/projector hashes/bytes, endpoint/server binary hash, decoding,
runtime, transport errors/retry count, raw completion exactly as returned,
usage/finish reason, wall/client CPU/server CPU, server memory, and start/end
UTC. No gold labels or repaired text are stored in a run record.

`plumb.v06_verdict/1` fields: terminal verdict, gate evidence, model/control
summaries when a model row exists, endpoints/multiplicity/power recalculation,
frame-comparator evidence, zero-information status when no model row is run,
cost/compute ledger, input/output hashes, deviations, and exact claims
allowed/forbidden. Negative rows are never deleted.

`plumb.v06_transport_smoke/1` fields: train-split-only status, no-benchmark
attestation, transport rows, observed token/context use, memory, wall and CPU
measurements or estimates labelled as such, projections for 400 calls, caps,
and pass/fail resource interpretation.
