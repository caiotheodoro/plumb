# Red team

Each entry attacks one headline claim. The machine-readable ledger is `docs/CLAIMS.json`; this prose is generated from it and the hand-written attack text stored there.

## flag-all-baseline — VERIFIED

**Attack.** High recall can be bought by flagging everything; precision, FP/task and verdict accuracy must be printed beside it.

**Date.** 2026-12-09 ledger review.

**Evidence.** `docs/FLOORS.json` `/floors/flag_all`.

**Resolution.** All four columns are printed and CI-checked.

**Disposition.** VERIFIED.

## oracle — VERIFIED

**Attack.** Oracle bugs could make gold circular; v0.6 logged oracle sign defects.

**Date.** 2026-12-09 ledger review.

**Evidence.** `docs/FLOORS.json` `/gold_figure_audit`.

**Resolution.** Gold is recomputed by CONTRACTS; v0.6 oracle defects are terminal-study limitations, not silent fixes.

**Disposition.** VERIFIED.

## path-a-floor — NARROWED

**Attack.** Post hoc, one training seed per arm, unequal train sizes.

**Date.** 2026-12-09 ledger review.

**Evidence.** `docs/PATH_A_PAIRED.json` `/vs_always_flag_verdict_accuracy`.

**Resolution.** The block prints post-hoc/one-seed framing; a future registered v0.7 replacement remains a trigger, not present evidence.

**Disposition.** NARROWED.

## tabular-above-floor — NARROWED

**Attack.** Descriptive only, residual shortcut/cue leakage is not bounded, no reading rule.

**Date.** 2026-12-09 ledger review.

**Evidence.** `docs/TRAINED_BASELINE.json` `/cells`.

**Resolution.** Printed as a baseline audit, not as a headline capability claim.

**Disposition.** NARROWED.

## rule-ceiling — VERIFIED

**Attack.** Program was written after the payload was seen, so it is not an independently discovered model competitor.

**Date.** 2026-12-09 ledger review.

**Evidence.** `docs/LM_ZERO_SHOT.json` `/rule_program_full_benchmark`.

**Resolution.** Printed as a ceiling on text rows, not a model result.

**Disposition.** VERIFIED.

## 7b-extract — NOT_VERIFIED

**Attack.** Underlying eval rows are gitignored/absent, n=50 has no bootstrap intervals, and scoring used v0.1 gold strings.

**Date.** 2026-12-09 ledger review.

**Evidence.** `docs/ROUND3_RESULTS.json` `/official_scan`.

**Resolution.** Flips to VERIFIED only when the underlying Round 3 rows are committed and a future make round3-check lane verifies them; neither the rows nor that target exists at this commit.

**Disposition.** NOT_VERIFIED.

## round3c — NOT_VERIFIED

**Attack.** No committed file, entry, or commit carries the quoted n=300 precision interval.

**Date.** 2026-12-09 ledger review.

**Evidence.** No committed artifact.

**Resolution.** Recover or rerun the frozen evidence before use.

**Disposition.** NOT_VERIFIED.

## round2-1.000 — NARROWED

**Attack.** 1.000 holds only on the clean extract view, not the scan/render path.

**Date.** 2026-12-09 ledger review.

**Evidence.** `docs/ROUND2_RESULTS.json` `/rows/6/field_accuracy`.

**Resolution.** HANDOFF and ledger carry the narrowed scope.

**Disposition.** NARROWED.

## gpt4o-ref — RETRACTED

**Attack.** Scored on the pre-fix render; every image-scored result before the render fix is invalid.

**Date.** 2026-12-09 ledger review.

**Evidence.** No committed artifact.

**Resolution.** Row remains visible and is labelled RETRACTED.

**Disposition.** RETRACTED.

## deepseek-100 — NOT_VERIFIED

**Attack.** No predictions file is committed.

**Date.** 2026-12-09 ledger review.

**Evidence.** No committed artifact.

**Resolution.** Row remains visible and is labelled NOT_VERIFIED until predictions/evidence are committed.

**Disposition.** NOT_VERIFIED.

## v06-terminal — VERIFIED

**Attack.** CPU projection rests on one completed request; scan evidence must verify byte-for-byte on a fresh clone.

**Date.** 2026-12-09 ledger review.

**Evidence.** `docs/V06_MEASUREMENT_CARD.json` `/terminal_outcome`.

**Resolution.** Terminal verdict is negative/infeasible, not a capability claim. Structured task/meta evidence is committed in a deterministic archive; frame PNGs are deterministic regenerated outputs byte/hash-checked by v06-evidence-verify inside make reproduce.

**Disposition.** VERIFIED.

## leak-v05 — VERIFIED

**Attack.** The bound was owner-set and v0.5 is reduced rather than bounded.

**Date.** 2026-12-09 ledger review.

**Evidence.** `docs/LEAK_SEEDS.json` `/reading`.

**Resolution.** The wording is exactly reduced, not bounded.

**Disposition.** VERIFIED.

## priced-stakes — NARROWED

**Attack.** Dollar columns could be mistaken for measured real-world savings or loss rates; waiver exposure could be summed into paid loss; assumed time and access-limited wage provenance could be hidden; rows without exception identities could be imputed.

**Date.** 2026-12-12 ledger reconciliation.

**Evidence.** `docs/PRICED.json` `/rows`.

**Resolution.** The README and artifact label the stakes as synthetic injection sizes, separate waiver exposure, label assumed and sourced inputs with their access path, keep sensitivity inputs beside the primary profile, and list non-priceable rows without imputation; make priced-check reproduces the artifact.

**Disposition.** NARROWED.

## r28-design — VERIFIED

**Attack.** The design was formerly cited only through an outside path.

**Date.** 2026-12-09 ledger review.

**Evidence.** `docs/design/r28/design.md`.

**Resolution.** Read in full and copied with sha256 recorded; critique copied too.

**Disposition.** VERIFIED.
