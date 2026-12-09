# H2H registration preparation — non-final design note

**Status:** fixture-level machinery only. This is not a freeze, pilot, result,
or registration commit. No evaluation scan was read by any arm.

## Implemented now

- `model/src/plumb_model/extract.py`: decimal/float rounding is explicit in
  `oracle_from_extraction`; `field_prf` computes duplicate-position-aware
  field precision/recall/F1.
- `model/src/plumb_model/benchmark_eval.py`: v0.4+ tasks pass
  `task_rounding(t)` and future extract rows carry `field_prf` beside
  `field_accuracy`.
- `model/src/plumb_model/train_config.py` / `train.py`: explicit seed and
  data seed are threaded into trainer kwargs; `--seed` resolves the base model
  to an immutable full Hub commit SHA (or an explicit `--base-revision` commit)
  and fails closed when no immutable revision can be resolved. Recipe metadata
  is written as `plumb_train.json` only with that non-null pin.
- `eval/plumb_eval/ocr_parse.py`: gold-blind Tesseract TSV fixed-layout
  parser. It accepts PNG bytes plus context, never gold or task internals;
  description snapping uses only public `WORK` vocabulary. Its acceptance test
  is exactly 30 difficulty-below-0.3 clean renders with no success-count
  reduction; missing Tesseract fails the test explicitly, and the eval CI job
  installs `tesseract-ocr` before pytest.
- `eval/plumb_eval/h2h.py` and `eval/scripts/h2h.py`: compact-row schema,
  freeze-payload validation, perfect-extraction ceiling helper, fixture
  validation interface, and fail-closed refusal modes.

## Draft registration shape

Hypotheses, directional and one-sided: H1 VA(A2)-VA(A1)>0;
H2 VA(A2)-VA(binding floor)>0; H3 VA(A2)-VA(A3)>0. Holm over exactly these
three at alpha 0.025. A hypothesis holds only when adjusted p < 0.025 and the
95% lower interval end exceeds zero.

Arms: A1 zero-shot Qwen2.5-VL-7B-Instruct; A2 plumb extract recipe trained
with seeds 0,1,2; A2-pub descriptive single run in no family; A3 Tesseract 5
TSV plus `ocr_parse`. Ceiling: perfect extraction through the oracle, a
pipeline test rather than a result.

Compact row schema: `task_id`, `parsed`, `oracle_exceptions` entries
`[type,severity,line]`, and `field_prf`. Raw outputs must be archived by sha256
outside the compact rows. No single-run margin is printed for A2-pub.

Power formula: Var(d-hat)=sigma_d^2/n + sigma_s^2/k. Pilot P0 must measure
sigma_d on train-partition forms before freeze using A1, A2-pub and A3. The
smallest whole number of v0.7 files from 1 to 5 achieving MDE <= 0.03 is n;
otherwise n=5 and achieved MDE is printed.

Negative-result sentence template is registered in issue #23 and is not
restated as a result here.

## Exact blockers

1. v0.7 evaluation files and floors depend on issue #22 and do not exist.
2. The adapter, recipe and train file depend on issue #7 recovery. Seed-777,
   v0.2 and v0.4 forms are burned for confirmation of this recipe and were not
   used here.
3. Pilot/training/inference need AWS GPU authorization and external Qwen or
   adapter assets. None were accessed.
4. Final freeze requires a commit plus pushed annotated `h2h-freeze` tag
   before rows. Tag creation/push is outside this agent's authority.
5. Verified related work requires approved read-only opening of primary
   sources and licences. The draft therefore remains `verification_pending`.
6. The stopped v0.6 municipal/packet comparator family was not touched.
